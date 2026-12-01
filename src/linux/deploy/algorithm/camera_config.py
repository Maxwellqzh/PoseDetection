from pathlib import Path
from time import sleep


def configure_reference(cam):
    table = Path(__file__).with_name("reference_xga.txt").read_text().splitlines()
    cam.set_lines(12, 8)
    sleep(.02)
    cam.set_lines(12, 0)
    sleep(.01)
    cam.set_lines(12, 4)
    sleep(.03)
    chip = cam.read(0x300a) << 8 | cam.read(0x300b)
    if chip != 0x5640:
        raise RuntimeError(f"Unexpected chip ID {chip:#06x}")
    for line in table:
        if line.startswith("#"):
            continue
        reg, val = (int(x, 16) for x in line.split())
        cam.write(reg, val)
        if reg == 0x3008 and val == 0x82:
            sleep(.01)
