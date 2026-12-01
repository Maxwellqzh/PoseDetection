"""Send the camera frame with its matching pose to the PS DisplayPort."""
from pathlib import Path

import cv2
import numpy as np


def open_monitor():
    from pynq.lib.video.common import PIXEL_RGB
    from pynq.lib.video.drm import DrmDriver

    for connector in sorted(Path('/sys/class/drm').glob('card*-DP-*/status')):
        if connector.read_text().strip() == 'connected':
            card = connector.parent.name.split('-', 1)[0]
            break
    else:
        raise RuntimeError('No connected DisplayPort monitor in /sys/class/drm')
    driver = DrmDriver('/dev/dri/' + card)
    try:
        modes = [m for m in driver.modes if m.width >= 640 and m.height >= 480]
        if not modes:
            raise RuntimeError('DisplayPort did not advertise a mode of at least 640x480')
        mode = min(modes, key=lambda m: (m.width*m.height, abs(m.fps-60)))
        driver.configure(mode, PIXEL_RGB)
        print(f'Mini DP: {mode.width}x{mode.height} at {mode.fps} Hz', flush=True)
    except Exception:
        driver.close()
        raise
    return driver


def draw_pose(rgb, points, visible=None):
    # DRM RG24 stores B,G,R bytes on the ARM little-endian system.
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    coords = np.rint(points).astype(int)
    for i,j in ((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),
                (5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
        if visible is None or (visible[i] and visible[j]):
            cv2.line(image,tuple(coords[i]),tuple(coords[j]),(30,210,255),2)
    for xy in (coords if visible is None else coords[visible]):
        cv2.circle(image,tuple(xy),3,(40,220,40),-1)
    return image


def show_pose(driver, rgb, points, visible=None):
    image = draw_pose(rgb, points, visible)
    frame = driver.newframe()
    h,w = image.shape[:2]
    fh,fw = frame.shape[:2]
    if h > fh or w > fw:
        scale = min(fh/h, fw/w)
        w,h = round(w*scale),round(h*scale)
        image = cv2.resize(image,(w,h),interpolation=cv2.INTER_LINEAR)
    if (fh,fw) != (h,w):
        frame.fill(0)
    x,y = (fw-w)//2,(fh-h)//2
    frame[y:y+h,x:x+w] = image
    driver.writeframe(frame)
