import torch.nn as nn
from .module import DCBR, PCB, LB, HeatmapHead

def _make_divisible(ch, divisor=8):
    if ch % 8 != 0:
        ch += 8 - ch % 8
    return int(ch)

class Backbone(nn.Module):

    def __init__(self, alpha=0.5, round_nearest=8, num_bits=8, fused=True, output_stride=32):
        super(Backbone, self).__init__()
        input_channel = _make_divisible(32 * alpha, round_nearest)
        self.fused = fused
        self.num_bits = num_bits
        self.inverted_residual_setting = [[6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
        features = []
        self.conv1 = nn.Sequential(nn.Conv2d(3, input_channel, kernel_size=3, stride=2, padding=1, bias=False), DCBR(input_channel, 1), PCB(input_channel, int(input_channel / 2)))
        input_channel = int(input_channel / 2)
        features.append(self.conv1)
        for (t, c, n, s) in self.inverted_residual_setting:
            output_channel = _make_divisible(c * alpha, round_nearest)
            for i in range(n):
                if output_stride == 16 and c == 160:
                    s = 1
                stride = s if i == 0 else 1
                shortcut = False if i == 0 else True
                features.append(LB(input_channel, output_channel, t, stride, shortcut))
                input_channel = output_channel
        self.features = nn.Sequential(*features)

    def forward(self, x):
        x = self.features(x)
        return x

class LightPose(nn.Module):

    def __init__(self, alpha=0.5, num_bits=8, round_nearest=8, fused=True):
        super(LightPose, self).__init__()
        self.num_bits = num_bits
        self.backbone = Backbone(alpha, round_nearest, num_bits=num_bits, fused=fused)
        oup = _make_divisible(320 * alpha, round_nearest)
        self.header = HeatmapHead(oup)

    def forward(self, x):
        return self.header(self.backbone(x))
