"""The pose_round register interface, shared by both camera paths."""
from time import monotonic, sleep

import numpy as np


def launch(core, mask, buffers):
    for offset, buf in zip(range(0x18, 0x79, 12), buffers):
        address = int(buf.device_address)
        core.write(offset, address & 0xffffffff)
        core.write(offset + 4, address >> 32)
    core.write(0x10, mask)
    core.write(0, 1)


def wait_done(core):
    deadline = monotonic() + 3
    while not core.read(0) & 2:
        if monotonic() > deadline:
            raise TimeoutError("pose_net did not finish")
        sleep(.0005)


def decode(logits):
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite pose output")
    x, y = logits[:, :192], logits[:, 192:]
    px = 1 / np.exp(x - x.max(1, keepdims=True)).sum(1)
    py = 1 / np.exp(y - y.max(1, keepdims=True)).sum(1)
    return np.stack((x.argmax(1), y.argmax(1)), axis=1), np.sqrt(px * py)


class PhoneInference:
    """Single-request path: drain all three stages before returning that crop."""
    def __init__(self, assets):
        from pynq import Overlay, allocate
        weights = np.fromfile(assets / 'weights.i8', dtype='i1')
        if weights.size != 488560:
            raise ValueError("unexpected weight size")
        self.overlay = Overlay(str(assets / 'pose3.bit'))
        self.core = self.overlay.pose_net
        self.image = allocate((256, 192, 3), dtype='i1')
        self.front = allocate((98304,), dtype='i1')
        self.back = allocate((7680,), dtype='i1')
        self.logits = allocate((17, 448), dtype='f4')
        self.weights = allocate(weights.shape, dtype='i1')
        self.weights[:] = weights
        self.weights.flush()

    def infer(self, rgb):
        np.bitwise_xor(rgb, 128, out=self.image.view('u1'))
        self.image.flush()
        w = self.weights
        buffers = (self.image, self.front, self.front, self.back, self.back,
                   self.logits, w, w, w)
        for mask in (1, 2, 4):
            launch(self.core, mask, buffers)
            wait_done(self.core)
        self.logits.invalidate()
        points, scores = decode(np.asarray(self.logits))
        return points.tolist(), scores.tolist()
