"""LightPose backbone with pixel-bin coordinate classification."""
import torch
from torch import nn
from settings import Quantization

from model import HEIGHT, WIDTH, JOINTS
from .lightpose import Backbone


class LightPoseSimCC(nn.Module):
    def __init__(self, quantization=Quantization(), input_size=(HEIGHT, WIDTH), fuse_stride16=False, simcc_head="legacy", backbone=None, output_stride=32):
        super().__init__()
        self.backbone = Backbone(output_stride=output_stride) if backbone is None else backbone
        self.joints = nn.Conv2d(160 if backbone is None else backbone.out_channels, JOINTS, 1, bias=simcc_head == "paper")
        height, width = input_size
        self.split_ratio = 2 if simcc_head == "paper" else 1
        self.bins = (width * self.split_ratio, height * self.split_ratio)
        self.lateral = nn.Conv2d(48, JOINTS, 1, bias=False) if fuse_stride16 else None
        stride = 16 if fuse_stride16 else output_stride
        self.spatial_features = (height // stride) * (width // stride)
        if simcc_head == "paper":
            self.coordinates_x = nn.Linear(self.spatial_features, self.bins[0])
            self.coordinates_y = nn.Linear(self.spatial_features, self.bins[1])
        else:
            self.coordinates = nn.Linear(self.spatial_features, width + height, bias=False)

    def forward(self, pixels):
        if self.lateral is None:
            joints = self.joints(self.backbone(pixels))
        else:
            # Last 48-channel block before the stride-32 stage.
            x = pixels
            for i, block in enumerate(self.backbone.features):
                x = block(x)
                if i == 12:
                    shallow = self.lateral(x)
            deep = nn.functional.interpolate(self.joints(x), scale_factor=2, mode="nearest")
            joints = shallow + deep
        features = joints.reshape(-1, JOINTS, self.spatial_features)
        if self.split_ratio == 2:
            return torch.cat((self.coordinates_x(features), self.coordinates_y(features)), dim=-1)
        return self.coordinates(features)


def coordinate_loss(logits, xy, mask, bins=(WIDTH, HEIGHT), sigma=0, split_ratio=1):
    losses = []
    for axis, scores in enumerate(logits.split(bins, dim=-1)):
        if split_ratio == 2:
            index = (xy[..., axis] * split_ratio + 0.5).floor().long().clamp(0, scores.shape[-1] - 1)
            target = torch.full_like(scores, 0.1 / (scores.shape[-1] - 1))
            target.scatter_(-1, index.unsqueeze(-1), 0.9)
            loss = nn.functional.kl_div(scores.log_softmax(-1), target, reduction="none").sum(-1)
        elif sigma:
            positions = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.float32)
            distance = (positions - xy[..., axis, None]) / sigma
            target = torch.softmax(-0.5 * distance.square(), dim=-1)
            loss = -(target * scores.log_softmax(-1)).sum(-1)
        else:
            loss = nn.functional.cross_entropy(scores.transpose(1, 2), xy[..., axis], reduction="none")
        losses.append(loss)
    return ((losses[0] + losses[1]) * mask).sum() / (2 * mask.sum().clamp_min(1))


def decode_coordinates(logits, bins=(WIDTH, HEIGHT), split_ratio=1):
    xs, ys = logits.split(bins, dim=-1)
    return torch.stack((xs.argmax(-1), ys.argmax(-1)), dim=-1) / split_ratio
