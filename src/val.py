"""Evaluate final QAT weights on COCO val and render predictions on val/test."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.transforms.functional import pil_to_tensor

from coco_pose import CocoPose, crop_geometry, crop_person, image_directory, image_tensor
from model import STRIDE, HEIGHT, WIDTH
from models import build_model
from settings import load_config

EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
         (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
         (13, 15), (12, 14), (14, 16)]


def prediction(heatmaps, box, image_id, box_score=1.0, input_size=(HEIGHT, WIDTH)):
    scale, left, top = crop_geometry(box, input_size)
    if heatmaps.ndim == 2:
        ratio, remainder = divmod(heatmaps.shape[-1], sum(input_size))
        if remainder or ratio < 1:
            raise ValueError("SimCC logits do not match the input dimensions")
        xs, ys = np.split(heatmaps, [ratio * input_size[1]], axis=-1)
        x, y = xs.argmax(-1) / ratio, ys.argmax(-1) / ratio
        # Peak probability for each axis, computed after subtracting its maximum.
        px = 1 / np.exp(xs - xs.max(-1, keepdims=True)).sum(-1)
        py = 1 / np.exp(ys - ys.max(-1, keepdims=True)).sum(-1)
        scores = np.sqrt(px * py)
    else:
        flat = heatmaps.reshape(17, -1)
        peak = flat.argmax(axis=1)
        y, x = np.divmod(peak, heatmaps.shape[-1])
        x, y = x * STRIDE, y * STRIDE
        scores = flat[np.arange(17), peak]
    points = np.column_stack((x * scale + left, y * scale + top, scores))
    confident = scores[scores > 0.2]
    score = float(confident.mean()) if confident.size else 0.0
    return dict(image_id=image_id, category_id=1, score=score * box_score,
                keypoints=points.flatten().tolist())


def render(image, people, path, threshold=0.2):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    for person in people:
        pts = np.asarray(person["keypoints"]).reshape(17, 3)
        for i, j in EDGES:
            if min(pts[i, 2], pts[j, 2]) > threshold:
                draw.line((*pts[i, :2], *pts[j, :2]), fill="deepskyblue", width=3)
        for x, y, score in pts:
            if score > threshold:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="yellow")
    image.save(path, quality=88)


def evaluate(model, root, output, device, batch_size, render_threshold=0.2, input_size=(HEIGHT, WIDTH)):
    # Optional project-local installation used by this workstation.
    sys.path.append(str(Path(__file__).resolve().parent / ".runtime"))
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = CocoPose(root, "val2017", input_size=input_size)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    results = []
    per_image = defaultdict(list)
    for pixels, _, _ in loader:
        for heatmaps in model(pixels.to(device)).cpu().numpy():
            name, box, _ = data.people[len(results)]
            item = prediction(heatmaps, box, data.image_ids[name], input_size=input_size)
            results.append(item)
            per_image[name].append(item)
    (output / "val_predictions.json").write_text(json.dumps(results))
    coco = COCO(str(data.annotation_file))
    evaluator = COCOeval(coco, coco.loadRes(results), "keypoints")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    labels = ("AP", "AP50", "AP75", "AP_medium", "AP_large",
              "AR", "AR50", "AR75", "AR_medium", "AR_large")
    metrics = dict(zip(labels, evaluator.stats.tolist()))
    metrics.update(split="val2017", boxes="ground_truth", people=len(results))
    (output / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    folder = output / "val_images"
    folder.mkdir(exist_ok=True)
    for name, people in per_image.items():
        with Image.open(data.images / name) as img:
            render(img, people, folder / name, render_threshold)


def infer_test(model, root, output, device, batch_size, detector_path, render_threshold=0.2, input_size=(HEIGHT, WIDTH)):
    detector = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=91)
    detector.load_state_dict(torch.load(detector_path, map_location="cpu", weights_only=True))
    detector.to(device).eval()
    folder = output / "test_images"
    folder.mkdir(exist_ok=True)
    files = sorted(image_directory(root, "test2017").glob("*.jpg"))
    if not files:
        raise FileNotFoundError("Missing test2017 JPG files")
    for start in range(0, len(files), 8):
        paths = files[start:start+8]
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        detections = detector([pil_to_tensor(im).to(device).float()/255 for im in images])
        for path, image, det in zip(paths, images, detections):
            keep = (det["labels"] == 1) & (det["scores"] >= 0.5)
            boxes = det["boxes"][keep].cpu().numpy()
            boxes[:, 2:] -= boxes[:, :2]
            scores = det["scores"][keep].cpu().tolist()
            people = []
            for i in range(0, len(boxes), batch_size):
                crops = torch.stack([image_tensor(crop_person(image, box, input_size)) for box in boxes[i:i+batch_size]])
                for heat, box, score in zip(model(crops.to(device)).cpu().numpy(),
                                            boxes[i:i+batch_size], scores[i:i+batch_size]):
                    people.append(prediction(heat, box, int(path.stem), score, input_size))
            render(image, people, folder / path.name, render_threshold)
        if start % 1000 == 0:
            print(f"test {start+len(paths)}/{len(files)}", flush=True)


@torch.inference_mode()
def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], cfg["quantization"], cfg["input_size"], cfg["fuse_stride16"],
                        simcc_head=cfg["simcc_head"], output_stride=cfg["backbone_output_stride"], quantized=cfg["train"]["stage"] != "float")
    weights = cfg["validation"].get("weights", "last")
    if weights not in ("best", "last"):
        raise ValueError("validation.weights must be best or last")
    checkpoint = cfg["checkpoint"] if weights == "best" else cfg["checkpoint"].with_name("last.pt")
    print(f"Evaluating {checkpoint} on val2017 ({device})", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()
    root = Path(__file__).resolve().parent
    output = root / cfg["validation"]["output"].format(model=cfg["model"])
    output.mkdir(exist_ok=True, parents=True)
    batch_size = cfg["train"]["batch_size"]
    threshold = cfg["validation"].get("simcc_render_threshold", 0.05) if cfg["model"] in ("lightpose_simcc", "cspnext_simcc") else 0.2
    evaluate(model, cfg["coco_root"], output, device, batch_size, threshold, cfg["input_size"])
    if cfg["validation"].get("run_test", True):
        infer_test(model, cfg["coco_root"], output, device, batch_size,
                   root / cfg["validation"]["detector"] if "detector" in cfg["validation"] else
                   checkpoint.parent / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth", threshold, cfg["input_size"])


if __name__ == "__main__":
    main()
