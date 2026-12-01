"""One-person photo inference for the AUP-ZU3 LightPose SimCC k=1 deployment."""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parent
PHOTO = ROOT / "person.jpg"
BOX = None  # Optional (left, top, width, height) in the upright photo.
WIDTH, HEIGHT = 192, 256
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
         (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
         (13, 15), (12, 14), (14, 16)]


def prepare(image, box):
    x, y, w, h = box
    if min(w, h) <= 0:
        raise ValueError("Person box must have positive width and height")
    scale = 1.25 * max(w / WIDTH, h / HEIGHT)
    left = x + (w - WIDTH * scale) / 2
    top = y + (h - HEIGHT * scale) / 2
    crop = image.transform((WIDTH, HEIGHT), Image.AFFINE,
                           (scale, 0, left, 0, scale, top), Image.BILINEAR)
    pixels = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 128 - 1
    return pixels.ravel(), (scale, left, top)


def infer(pixels):
    from pynq import Overlay, allocate

    layout = json.loads((ROOT / "layout.json").read_text())
    overlay = Overlay(str(ROOT / "lightpose.bit"))
    kernel = overlay.lightpose_0
    with allocate(shape=(layout["words"],), dtype=np.float32) as mem:
        mem[:] = np.fromfile(ROOT / "memory.f32", dtype=np.float32)
        start = layout["input"]
        mem[start:start + pixels.size] = pixels
        mem.flush()
        addr = int(mem.device_address)
        kernel.write(0x10, addr & 0xffffffff)
        kernel.write(0x14, addr >> 32)
        began = time.monotonic()
        kernel.write(0, 1)
        while not kernel.read(0) & 2:
            if time.monotonic() - began > 120:
                raise TimeoutError("No ap_done within 120 seconds")
            time.sleep(0.001)
        elapsed = time.monotonic() - began
        mem.invalidate()
        start = layout["output"]
        logits = mem[start:start + 17 * (WIDTH + HEIGHT)].copy().reshape(17, -1)
    return logits, elapsed


def draw(image, logits, geometry):
    scale, left, top = geometry
    x = logits[:, :WIDTH].argmax(1) * scale + left
    y = logits[:, WIDTH:].argmax(1) * scale + top
    points = [(round(a), round(b)) for a, b in zip(x, y)]
    pen = ImageDraw.Draw(image)
    radius = max(2, round(scale * 2))
    for a, b in EDGES:
        pen.line([points[a], points[b]], fill="deepskyblue", width=radius)
    for a, b in points:
        pen.ellipse((a-radius, b-radius, a+radius, b+radius), fill="yellow")


if __name__ == "__main__":
    with Image.open(PHOTO) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    pixels, geometry = prepare(image, BOX or (0, 0, *image.size))
    logits, elapsed = infer(pixels)
    draw(image, logits, geometry)
    result = ROOT / "pose_result.jpg"
    image.save(result, quality=94)
    print(f"FPGA {elapsed:.3f} s | {result}")
