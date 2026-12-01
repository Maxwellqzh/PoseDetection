import torch
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from torch.utils.data import DataLoader

from coco_pose import CocoPose
from models import build_model, LightPose, prepare_qat
from models import LightPoseSimCC
from models.simcc import coordinate_loss, decode_coordinates
from settings import load_config


def run_epoch(model, loader, device, optimizer=None, log_interval=50, profile_batches=0, sigma=0):
    model.train(optimizer is not None)
    error_sum = samples = 0
    hits = visible = 0
    phase = "train" if optimizer is not None else "val"
    stages = ("data_wait", "to_device", "forward_loss", "backward", "optimizer", "metrics")
    durations = dict.fromkeys(stages, 0.0)
    profile_end = min(len(loader), 3 + profile_batches)

    def timestamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    with torch.set_grad_enabled(optimizer is not None):
        for step, (images, targets, mask) in enumerate(loader, 1):
            profiling = 3 < step <= profile_end
            if profiling:
                marks.append(timestamp())
            images, targets, mask = images.to(device), targets.to(device), mask.to(device)
            if profiling:
                marks.append(timestamp())
            predictions = model(images)
            if isinstance(model, LightPoseSimCC):
                loss = coordinate_loss(predictions, targets, mask, model.bins, sigma, model.split_ratio)
            else:
                loss = 0.5 * ((predictions - targets).square().mean(dim=(-1, -2)) * mask).mean()
            if profiling:
                marks.append(timestamp())
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if profiling:
                    marks.append(timestamp())
                optimizer.step()
                if profiling:
                    marks.append(timestamp())
            error_sum += loss.item() * len(images)
            samples += len(images)
            with torch.no_grad():
                if isinstance(model, LightPoseSimCC):
                    height = images.shape[-2]
                    dx, dy = (decode_coordinates(predictions, model.bins, model.split_ratio) - targets).unbind(-1)
                else:
                    height, width = targets.shape[-2:]
                    pred = predictions.detach().flatten(2).argmax(2)
                    true = targets.flatten(2).argmax(2)
                    dx = pred % width - true % width
                    dy = pred // width - true // width
                hits += ((dx.square() + dy.square() <= (0.05 * height) ** 2) & mask).sum().item()
                visible += mask.sum().item()
            if profiling:
                marks.append(timestamp())
                for stage, start, end in zip(stages, marks, marks[1:]):
                    durations[stage] += end - start
                if step == profile_end:
                    count = step - 3
                    total = sum(durations.values())
                    details = "  ".join(f"{s}={1000*t/count:.1f}ms ({t/total:.1%})"
                                        for s, t in durations.items())
                    print(f"Profile ({count} train batches): {1000*total/count:.1f}ms/batch  {details}", flush=True)
            if step == 1 or step % log_interval == 0 or step == len(loader):
                print(f"{phase} {step}/{len(loader)}  loss={loss.item():.6f}  "
                      f"avg_loss={error_sum/samples:.6f}  PCK@0.05h={hits/max(visible,1):.2%}", flush=True)
            if 3 <= step < profile_end:
                marks = [timestamp()]
    return error_sum / samples, hits / max(visible, 1)


def save_atomic(data, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(data, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    config = load_config()
    train = config["train"]
    q = config["quantization"]
    patience = train.get("early_stopping_patience", 0)
    checkpoint = config["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simcc = config["model"] in ("lightpose_simcc", "cspnext_simcc")
    sigma = train.get("simcc_sigma", 0) if simcc else 0
    loaders = [DataLoader(CocoPose(config["coco_root"], split, coordinates=simcc, fractional=bool(sigma) or config["simcc_head"] == "paper", input_size=config["input_size"]), batch_size=train["batch_size"],
                          shuffle=split == "train2017", num_workers=train["workers"])
               for split in ("train2017", "val2017")]
    resume_file = checkpoint.with_name("training_state.pt")
    last_file = checkpoint.with_name("last.pt")
    resume = train.get("resume", True)
    restoring = resume and (resume_file.exists() or last_file.exists())
    stage = train["stage"]
    if stage == "qat_finetune" and not restoring:
        source = config["float_checkpoint"]
        if not source.is_file():
            raise FileNotFoundError(f"Train the float stage first: missing {source}")
        model = build_model(config["model"], q, config["input_size"], config["fuse_stride16"], simcc_head=config["simcc_head"], output_stride=config["backbone_output_stride"], quantized=False)
        model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        model = prepare_qat(model, q)
        print(f"QAT initialized from full float model: {source}", flush=True)
    elif not restoring and config["model"] in ("lightpose", "lightpose_simcc") and train.get("pretrained"):
        source = Path(__file__).resolve().parent / train["pretrained"]
        model = LightPose()
        state = torch.load(source, map_location="cpu", weights_only=True)
        model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        if simcc:
            student = LightPoseSimCC(q, config["input_size"], config["fuse_stride16"], simcc_head=config["simcc_head"], output_stride=config["backbone_output_stride"])
            student.backbone.load_state_dict(model.backbone.state_dict())
            model = student
        if stage != "float":
            model = prepare_qat(model, q)
    else:
        model = build_model(config["model"], q, config["input_size"], config["fuse_stride16"], simcc_head=config["simcc_head"], output_stride=config["backbone_output_stride"], quantized=stage != "float")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train["learning_rate"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[90, 120], gamma=0.1)
    completed = 0
    stale_epochs = 0
    if resume and resume_file.exists():
        state = torch.load(resume_file, map_location="cpu", weights_only=True)
        if state["model_name"] != config["model"]:
            raise ValueError(f"Checkpoint is for {state['model_name']}, configured {config['model']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        completed, best = state["epoch"], state["best_val_loss"]
        stale_epochs = state.get("stale_epochs", 0)
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"Restored epoch {completed}, Adam and LR scheduler from {resume_file}", flush=True)
    elif resume and last_file.exists():
        completed = train.get("legacy_completed_epochs", 0)
        print(f"Legacy weights from {last_file}; starting with fresh Adam, "
              f"configured completed epochs={completed}", flush=True)
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            best, _ = run_epoch(model, loaders[1], device, log_interval=train["log_interval"], sigma=sigma)
        model.load_state_dict(torch.load(last_file, map_location="cpu", weights_only=True))
        if completed:
            milestones = list(scheduler.milestones.elements())
            for group in optimizer.param_groups:
                group["lr"] *= scheduler.gamma ** sum(m < completed for m in milestones)
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=milestones, gamma=scheduler.gamma, last_epoch=completed - 1)
    print(f"{device} {stage} -> {checkpoint.parent}: {len(loaders[0].dataset)} train people, "
          f"{len(loaders[1].dataset)} val people", flush=True)
    for epoch in range(completed + 1, train["epochs"] + 1):
        if patience and stale_epochs >= patience:
            print(f"Early stopping: val_loss did not improve for {stale_epochs} epochs.", flush=True)
            break
        print(f"Epoch {epoch}/{train['epochs']}  lr={optimizer.param_groups[0]['lr']:.6g}", flush=True)
        train_loss, train_pck = run_epoch(model, loaders[0], device, optimizer, train["log_interval"],
                                          train.get("profile_batches", 0) if epoch == 1 else 0, sigma=sigma)
        scheduler.step()
        val_loss, val_pck = run_epoch(model, loaders[1], device, log_interval=train["log_interval"], sigma=sigma)
        print(f"Epoch {epoch}  train_loss={train_loss:.6f}  train_PCK={train_pck:.2%}  "
              f"val_loss={val_loss:.6f}  val_PCK={val_pck:.2%}", flush=True)
        if val_loss < best:
            save_atomic(model.state_dict(), checkpoint)
            best = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        if patience:
            print(f"Best val_loss={best:.6f}, epochs without improvement={stale_epochs}/{patience}", flush=True)
        save_atomic(model.state_dict(), last_file)
        save_atomic(dict(model_name=config["model"], model=model.state_dict(), epoch=epoch,
                         best_val_loss=best, stale_epochs=stale_epochs, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                    resume_file)


if __name__ == "__main__":
    main()
