"""PYNQ timing of isolated stages and one full pipeline round, without camera I/O."""
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from accelerator import PhoneInference, launch


def measure(core, mask, buffers):
    # Include PS register writes and completion polling, with no sleep interval.
    start = perf_counter_ns()
    launch(core, mask, buffers)
    while not (core.read(0) & 2):
        if perf_counter_ns() - start > 3_000_000_000:
            raise TimeoutError(f"mask={mask}: no ap_done within 3 s")
    return (perf_counter_ns() - start) / 1e6


def profile(engine, front_alt, back_alt):
    engine.image[:] = np.random.default_rng(42).integers(
        -128, 128, size=engine.image.shape, dtype=np.int8)
    engine.image.flush()
    w = engine.weights
    front, back = engine.front, engine.back
    single = (engine.image, front, front, back, back, engine.logits, w, w, w)
    samples = {1: [], 2: [], 4: [], 7: []}
    for n in range(33):
        for mask in (1, 2, 4):
            elapsed = measure(engine.core, mask, single)
            if n >= 3:
                samples[mask].append(elapsed)
    engine.logits.invalidate()
    reference = np.array(engine.logits, copy=True)
    if not np.isfinite(reference).all():
        raise ValueError("Invalid serial output")
    # Both input slots are primed by the isolated runs. Never overwrite a live input.
    for n in range(33):
        buffers = (engine.image, front_alt, front, back_alt, back, engine.logits, w, w, w)
        elapsed = measure(engine.core, 7, buffers)
        if n >= 3:
            samples[7].append(elapsed)
        front, front_alt = front_alt, front
        back, back_alt = back_alt, back
    engine.logits.invalidate()
    np.testing.assert_array_equal(reference, np.asarray(engine.logits))
    print("PS launch to done (ms), 3 warmups + 30 samples")
    for mask, name in [(1, "Front"), (2, "Backbone"), (4, "SimCC"), (7, "Full round")]:
        times = samples[mask]
        print(f"{name:12} mean={np.mean(times):.3f} median={np.median(times):.3f} "
              f"p95={np.percentile(times, 95):.3f}")


if __name__ == "__main__":
    import fcntl
    from pynq import allocate

    with open("/tmp/lightpose-camera.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Stop the LightPose camera service first.")
        engine = PhoneInference(Path(__file__).resolve().parents[1] / "hardware")
        with allocate(engine.front.shape, dtype="i1") as fa, allocate(engine.back.shape, dtype="i1") as ba:
            profile(engine, fa, ba)
