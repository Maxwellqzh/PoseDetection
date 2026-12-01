from pathlib import Path
from dataclasses import dataclass
from math import isfinite

import yaml


@dataclass(frozen=True)
class Quantization:
    weight_bits: int = 4
    activation_bits: int = 4
    input_bits: int = 8
    simcc_weight_bits: int = 4
    simcc_activation_bits: int = 4

    def __post_init__(self):
        for name, bits in vars(self).items():
            if type(bits) is not int or bits < 2:
                raise ValueError(f"quantization.{name} must be an integer >= 2")

    def run_name(self, model):
        name = model
        if (self.weight_bits, self.activation_bits, self.input_bits) != (4, 4, 8):
            name += f"_w{self.weight_bits}a{self.activation_bits}_in{self.input_bits}"
        if model in ("lightpose_simcc", "cspnext_simcc") and (self.simcc_weight_bits, self.simcc_activation_bits) != (4, 4):
            name += f"_head_w{self.simcc_weight_bits}a{self.simcc_activation_bits}"
        return name


def load_config():
    path = Path(__file__).resolve().with_name("config.yaml")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config.setdefault("model", "lightpose_compact")  # Legacy single-model configs
    q = Quantization(**config.get("quantization", {}))
    config["quantization"] = q
    run = q.run_name(config["model"])
    size = config.get("input_size", [160, 128])
    if not isinstance(size, (tuple, list)) or len(size) != 2 or any(
            type(v) is not int or v <= 0 or v % 32 for v in size):
        raise ValueError("input_size must contain height and width as positive multiples of 32")
    config["input_size"] = tuple(size)
    if tuple(size) != (160, 128):
        run += f"_{size[0]}x{size[1]}"
    config.setdefault("fuse_stride16", False)
    stride = config.setdefault("backbone_output_stride", 32)
    if stride not in (16, 32):
        raise ValueError("backbone_output_stride must be 16 or 32")
    if stride == 16:
        if config["model"] != "lightpose_simcc" or config["fuse_stride16"]:
            raise ValueError("stride 16 requires single-scale lightpose_simcc")
        run += "_os16"
    head = config.setdefault("simcc_head", "legacy")
    if head not in ("legacy", "paper"):
        raise ValueError("simcc_head must be legacy or paper")
    sigma = config["train"].get("simcc_sigma", 0)
    if type(sigma) not in (int, float) or not isfinite(sigma) or sigma < 0:
        raise ValueError("train.simcc_sigma must be a finite nonnegative number")
    if config["model"] in ("lightpose_simcc", "cspnext_simcc"):
        if head == "paper":
            if sigma or config["fuse_stride16"]:
                raise ValueError("paper uses a single scale and uniform label smoothing; set fuse_stride16=false and simcc_sigma=0")
            run += "_paper_k2"
        if config["fuse_stride16"]:
            run += "_fuse16"
        if sigma:
            run += f"_gauss{sigma:g}"
    stage = config["train"].setdefault("stage", "qat")
    if stage not in ("float", "qat_finetune", "qat"):
        raise ValueError("train.stage must be float, qat_finetune or qat")
    float_run = config["model"] + "_fp32" + run[len(q.run_name(config["model"])):]
    config["float_checkpoint"] = path.parent / config["checkpoint"].replace("{model}", float_run)
    if stage == "float":
        run = float_run
    elif stage == "qat_finetune":
        run += "_from_fp32"
        config["train"]["epochs"] = config["train"].get("finetune_epochs", 20)
        config["train"]["learning_rate"] = config["train"].get("finetune_learning_rate", 0.0001)
    config["validation"]["output"] = config["validation"]["output"].replace("{model}", run)
    patience = config["train"].get("early_stopping_patience", 0)
    if type(patience) is not int or patience < 0:
        raise ValueError("train.early_stopping_patience must be a nonnegative integer")
    for key in ("coco_root", "checkpoint"):
        config[key] = path.parent / Path(config[key].replace("{model}", run)).expanduser()
    export = config["export"]
    if export["mode"] not in ("smoke", "checkpoint"):
        raise ValueError("config.yaml: export.mode must be smoke or checkpoint")
    for key in ("checkpoint_dir", "smoke_dir"):
        export[key] = path.parent / Path(export[key].replace("{model}", run)).expanduser()
    return config
