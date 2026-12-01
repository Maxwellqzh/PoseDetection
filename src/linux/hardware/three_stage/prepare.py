"""Extract the three-stage layer descriptors, weights and calibration constants."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


@dataclass
class Operation:
    kind: str
    dst: int
    src: int
    rhs: int
    weights: int
    scales: int
    c: int
    h: int
    w: int
    oc: int
    oh: int
    ow: int
    kernel: int
    stride: int
    pad: int
    groups: int
    lower: int
    upper: int
    inv: float
    scale: float
    act_step: float
    weight_step: float

    @classmethod
    def parse(cls, line):
        fields = line.split(",")
        return cls(fields[0], *map(int, fields[1:18]),
                   *(float(x.removesuffix("f")) for x in fields[18:]))


root = Path(__file__).resolve().parents[2]
source = root / "hardware/parameters"
out = root / "hardware_build/three_stage_single_fast"
out.mkdir(parents=True, exist_ok=True)
mem = np.memmap(source / "memory.f32", dtype="<f4", mode="r")
lines = re.findall(r"^  \{(.*)\}", (source / "schedule.hpp").read_text(), re.M)
ops = [Operation.parse(line) for line in lines]
convs = [i for i, op in enumerate(ops) if op.kind in ("CONV", "PROJECTION")]
assert len(convs) == 53
weights, multipliers, biases, descriptors = [], [], [], []
for n, i in enumerate(convs):
    op = ops[i]
    count = op.c // op.groups * op.kernel**2 * op.oc if n < 52 else 48 * 448
    values = mem[op.weights:op.weights + count]
    assert np.array_equal(values, values.astype(np.int8))
    address = len(weights)
    weights.extend(values.astype(np.int8))
    scale = op.act_step * op.weight_step
    if n == 52:
        assert op.kind == "PROJECTION"
        projection_scale, projection_address = scale, address
        break

    post = ops[i+1:convs[n+1]]
    gain, bias = np.ones(op.oc), np.zeros(op.oc)
    for transform in post:
        if transform.kind == "BN":
            start = transform.scales
            gain, bias = mem[start:start + 2*op.oc].reshape(-1, 2).T.astype(np.float64)
    step = ops[convs[n+1]].act_step
    is_projection = 3 <= n <= 50 and (n - 3) % 3 == 2
    # Keep a higher-precision residual until the next block's expansion.
    multiplier = scale * gain if is_projection else scale * gain / step
    intercept = bias if is_projection else bias / step
    clipped = any(x.kind == "CLIP" for x in post)
    has_skip = any(x.kind == "ADD" for x in post)
    low, high = (0, min(127, round(6 / step))) if clipped else (-128, 127)
    descriptors.append([op.c, op.h, op.w, op.oc, op.oh, op.ow, op.kernel, op.stride,
                        address, len(multipliers), low, high, round((1 << 22) / step), int(has_skip)])
    precision = 34 if is_projection else 22
    multipliers.extend(np.rint(multiplier * (1 << precision)).astype(np.int64))
    biases.extend(np.rint(intercept * (1 << precision)).astype(np.int64))

# Verify every RAM bound in the shared engine against this particular model.
for n in range(3, 51, 3):
    a, b, c = (ops[convs[j]] for j in (n, n+1, n+2))
    assert a.w * a.oc <= 4608 and a.c * a.oc <= 38400
    assert b.oc * 9 <= 4320 and c.c * c.oc <= 76800
    assert max(a.c, c.oc) <= 160 and c.c <= 480
    assert a.kernel == c.kernel == 1 and b.kernel == 3 and b.groups == b.c == b.oc
    if n < 48:
        assert c.oc * c.oh * c.ow <= 49152
assert int(max(map(abs, multipliers))) * 480 * 128**2 + int(max(map(abs, biases))) < 2**63
np.array(weights, dtype="i1").tofile(out / "weights.i8")

def c_array(name, values):
    return "static const long long "+name+"[] = {"+",".join(map(str, values))+"};\n"

header = "static const Layer layer[] = {\n"
header += ",\n".join("  {"+",".join(map(str, row))+"}" for row in descriptors)+"\n};\n"
header += c_array("K", multipliers) + c_array("J", biases)
header += f"constexpr int projection_address={projection_address};\n"
header += f"constexpr float projection_scale={projection_scale:.12e}f;\n"
(out / "network.hpp").write_text(header)
