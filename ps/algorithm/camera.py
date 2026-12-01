"""OV5640 SCCB on AXI GPIO and one bounded simple-mode S2MM transfer per frame."""
from pathlib import Path
from time import monotonic, sleep

class Camera:
    def __init__(self, overlay):
        self.gpio = overlay.camera_gpio.mmio
        self.dma = overlay.camera_dma.mmio
        self.lines = 8
        self.gpio.write(0, self.lines)
        self.gpio.write(4, 0)
        self.gpio.write(12, 31)
        self.dma_reset()

    def dma_reset(self):
        self.dma.write(0x30, 4)
        deadline = monotonic() + 1
        while self.dma.read(0x30) & 4:
            if monotonic() > deadline:
                raise TimeoutError("S2MM reset timed out")

    def set_lines(self, mask, value):
        self.lines = (self.lines & ~mask) | value
        self.gpio.write(0, self.lines)

    def wire(self, scl, sda):
        self.set_lines(3, (1-scl) | (1-sda)<<1)
        if scl:
            deadline = monotonic() + 0.01
            while not (self.gpio.read(8) & 2):
                if monotonic() > deadline:
                    raise TimeoutError("SCCB SCL held low")
        sleep(0.000003)

    def start(self):
        self.wire(1,1)
        if not self.gpio.read(8) & 1:
            raise IOError("SCCB SDA held low")
        self.wire(1,0)
        self.wire(0,0)

    def stop(self):
        self.wire(0,0)
        self.wire(1,0)
        self.wire(1,1)

    def send(self, byte):
        for bit in range(7,-1,-1):
            value = (byte>>bit)&1
            self.wire(0,value)
            self.wire(1,value)
            self.wire(0,value)
        self.wire(0,1)
        self.wire(1,1)
        ack = not self.gpio.read(8)&1
        self.wire(0,1)
        if not ack:
            raise IOError(f"SCCB byte 0x{byte:02x} received no ACK")

    def write(self, reg, value):
        self.start()
        try:
            for byte in (0x78, reg>>8, reg&255, value):
                self.send(byte)
        finally:
            self.stop()

    def read(self, reg):
        self.start()
        try:
            for byte in (0x78, reg>>8, reg&255):
                self.send(byte)
            self.stop()
            self.start()
            self.send(0x79)
            value = 0
            for _ in range(8):
                self.wire(1,1)
                value = value*2 + (self.gpio.read(8)&1)
                self.wire(0,1)
            self.wire(1,1)  # NACK final byte
            self.wire(0,1)
            return value
        finally:
            self.stop()

    def configure(self, bars=False):
        self.set_lines(12,8)
        sleep(0.02)
        self.set_lines(12,0)
        sleep(0.01)
        self.set_lines(12,4)
        sleep(0.03)
        chip = (self.read(0x300a)<<8) | self.read(0x300b)
        print(f"chip_id=0x{chip:04x}", flush=True)
        if chip != 0x5640:
            raise RuntimeError("OV5640 identification failed")
        for line in Path(__file__).with_name("vga_rgb565.txt").read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            reg, val = (int(word,16) for word in line.split())
            if reg == 0xffff:
                sleep(val/1000)
            else:
                self.write(reg,val)
        self.write(0x503d,0x80 if bars else 0)
        for reg,val in ((0x3808,2),(0x3809,128),(0x380a,1),(0x380b,224),(0x4300,0x61),(0x4740,0x22)):
            if self.read(reg) != val:
                raise RuntimeError(f"OV5640 register 0x{reg:04x} readback mismatch")
        sleep(0.3)

    def request(self, buf):
        if buf.nbytes != 614400:
            raise ValueError("Expected VGA uint16 buffer")
        buf.flush()
        addr = int(buf.device_address)
        self.dma.write(0x30,1)
        self.dma.write(0x34,0x7000)
        self.dma.write(0x48,addr & 0xffffffff)
        self.dma.write(0x4c,addr >> 32)
        self.dma.write(0x58,buf.nbytes)
        self.set_lines(16,(~self.lines)&16)

    def collect(self, buf):
        deadline = monotonic() + 2
        while True:
            dma = self.dma.read(0x34)
            state = self.gpio.read(8)
            accepted = bool(state&4) == bool(self.lines&16)
            if dma&0x770 or (accepted and state&8):
                raise RuntimeError(f"capture error: S2MM={dma:#x} DVP={state:#x}")
            if accepted and dma&0x1000 and dma&2:
                break
            if monotonic()>deadline:
                raise TimeoutError(f"frame timeout: S2MM={dma:#x} DVP={state:#x}")
            sleep(0.0003)
        if self.dma.read(0x58) != buf.nbytes:
            raise IOError("short VGA DMA transfer")
        buf.invalidate()

    def close(self):
        self.set_lines(12,8)
        self.dma_reset()
