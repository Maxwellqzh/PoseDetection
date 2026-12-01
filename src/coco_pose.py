"""Top-down crops from COCO person annotations. Both v=1 and v=2 supervise."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from model import HEIGHT, WIDTH, JOINTS, STRIDE

FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def image_directory(root, split):
    for folder in (root / split / split, root / split, root / "images" / split):
        if folder.is_dir():
            return folder
    raise FileNotFoundError(f"Missing {split} images in {root}")


def crop_geometry(box, input_size=(HEIGHT, WIDTH)):
    height, width = input_size
    x, y, w, h = box
    scale = 1.25 * max(w / width, h / height)
    return scale, x + w / 2 - width * scale / 2, y + h / 2 - height * scale / 2


def crop_person(image, box, input_size=(HEIGHT, WIDTH)):
    scale, left, top = crop_geometry(box, input_size)
    return image.convert("RGB").transform(
        input_size[::-1], Image.Transform.AFFINE, (scale, 0, left, 0, scale, top),
        resample=Image.Resampling.BILINEAR)


def image_tensor(crop):
    return torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 128 - 1


class CocoPose(Dataset):
    # Workers may unpickle heatmap datasets created before coordinate labels existed.
    coordinates = False
    input_size = (HEIGHT, WIDTH)

    def __init__(self, root, split, coordinates=False, input_size=(HEIGHT, WIDTH), fractional=False):
        root = Path(root)
        self.augment = split == "train2017"
        self.coordinates = coordinates
        self.fractional = fractional
        self.input_size = input_size
        self.images = image_directory(root, split)
        annotations = root / "annotations"
        if not annotations.is_dir():
            annotations = root / "annotations_trainval2017" / "annotations"
        self.annotation_file = annotations / f"person_keypoints_{split}.json"
        with self.annotation_file.open(encoding="utf8") as f:
            records = json.load(f)
        names = {image["id"]: image["file_name"] for image in records["images"]}
        self.image_ids = {name: key for key, name in names.items()}
        self.people = [(names[a["image_id"]], a["bbox"], a["keypoints"])
                       for a in records["annotations"]
                       if a["category_id"] == 1 and not a["iscrowd"] and a["num_keypoints"] > 0
                       and min(a["bbox"][2:]) > 0]
        if not self.people:
            raise ValueError(f"No annotated people in {split}")

    def __len__(self):
        return len(self.people)

    def __getitem__(self, index):
        filename, box, points = self.people[index]
        height, width = self.input_size
        scale, left, top = crop_geometry(box, self.input_size)
        with Image.open(self.images / filename) as image:
            crop = crop_person(image, box, self.input_size)
        joints = np.array(points, dtype=np.float32).reshape(JOINTS, 3)
        joints[:, :2] = (joints[:, :2] - [left, top]) / scale
        if self.augment and torch.rand(()).item() < 0.5:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            joints = joints[FLIP]
            joints[:, 0] = width - 1 - joints[:, 0]
        if self.coordinates and getattr(self, "fractional", False):
            xy = joints[:, :2].copy()
            valid = (joints[:, 2] > 0) & ((xy >= 0) & (xy < [width, height])).all(axis=1)
            xy[~valid] = 0
            return image_tensor(crop), torch.from_numpy(xy), torch.from_numpy(valid)
        cx, cy = np.floor(joints[:, :2] / STRIDE + 0.5).astype(int).T
        rows, cols = height // STRIDE, width // STRIDE
        valid = (joints[:, 2] > 0) & (cx >= 0) & (cy >= 0) & (cx < cols) & (cy < rows)
        if self.coordinates:
            xy = np.floor(joints[:, :2] + 0.5).astype(np.int64)
            xy = np.clip(xy, [0, 0], [width - 1, height - 1])
            return image_tensor(crop), torch.from_numpy(xy), torch.from_numpy(valid)
        yy, xx = np.ogrid[:rows, :cols]
        dist2 = (xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2
        sigma = 1.5
        target = np.exp(-dist2 / (2 * sigma**2)) * valid[:, None, None]
        pixels = image_tensor(crop)
        return pixels, torch.from_numpy(target.astype(np.float32)), torch.from_numpy(valid)
