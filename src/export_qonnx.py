import numpy as np
import torch
from brevitas.export import export_qonnx
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.infer_shapes import InferShapes

from models import build_model
from settings import load_config


def export_model(config):
    if config["train"]["stage"] == "float":
        raise ValueError("For FINN export, select qat_finetune or qat and use its QAT checkpoint.")
    mode = config["export"]["mode"]
    output = config["export"][mode + "_dir"]
    torch.manual_seed(7)
    model = build_model(config["model"], config["quantization"], config["input_size"], config["fuse_stride16"], simcc_head=config["simcc_head"], output_stride=config["backbone_output_stride"]).eval()
    if mode == "checkpoint":
        model.load_state_dict(torch.load(config["checkpoint"], map_location="cpu", weights_only=True))
    elif config["model"] == "lightpose_simcc" and config["train"].get("pretrained"):
        from pathlib import Path
        source = Path(__file__).resolve().parent / config["train"]["pretrained"]
        weights = torch.load(source, map_location="cpu", weights_only=True)
        backbone = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in weights.items()
                    if k.removeprefix("module.").startswith("backbone.")}
        from models.lightpose import Backbone
        from models import prepare_qat
        float_backbone = Backbone(output_stride=config["backbone_output_stride"])
        float_backbone.load_state_dict(backbone)
        model.backbone = prepare_qat(float_backbone, config["quantization"]).eval()
    pixels = torch.randint(256, (1, 3, *config["input_size"])).float() / 128 - 1
    with torch.no_grad():
        expected = model(pixels).numpy()
    output.mkdir(parents=True, exist_ok=True)
    path = output / "pose_qonnx.onnx"
    export_qonnx(model, args=pixels, export_path=str(path), dynamo=False, opset_version=13)
    graph = ModelWrapper(str(path)).transform(InferShapes())
    actual = execute_onnx(graph, {graph.graph.input[0].name: pixels.numpy()})[graph.graph.output[0].name]
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
    np.save(output / "input.npy", pixels.numpy())
    name = "expected_logits.npy" if config["model"] in ("lightpose_simcc", "cspnext_simcc") else "expected_heatmaps.npy"
    np.save(output / name, expected)
    print(f"Verified {path}: {actual.shape}, max error {np.abs(actual - expected).max():.3g}")


if __name__ == "__main__":
    export_model(load_config())
