import cv2
import numpy as np


def preprocess(raw, dest, box, portrait=None):
    # RGB565 little-endian in DDR. Match OpenCV's BGR565 -> RGB conversion.
    rgb = cv2.cvtColor(np.asarray(raw).view('u1').reshape(480,640,2),cv2.COLOR_BGR5652RGB)
    if portrait:
        if portrait == 'center':
            # Keep the full height and draw the pose on this same 3:4 crop.
            rgb = rgb[:, 140:500].copy()
        else:
            direction = cv2.ROTATE_90_CLOCKWISE if portrait == 'cw' else cv2.ROTATE_90_COUNTERCLOCKWISE
            rgb = cv2.rotate(rgb, direction)
        crop = cv2.resize(rgb, (192,256), interpolation=cv2.INTER_LINEAR)
        # OpenCV resize maps destination pixel centers back into the upright image.
        scale = rgb.shape[1] / crop.shape[1]
        offset = (scale - 1) / 2
        inverse = np.float32([[scale, 0, offset], [0, scale, offset]])
    else:
        x,y,w,h = box
        scale = 192/(1.25*max(w,h*0.75))
        transform = np.float32([[scale,0,96-scale*(x+w/2)],[0,scale,128-scale*(y+h/2)]])
        crop = cv2.warpAffine(rgb, transform,(192,256))
        inverse = cv2.invertAffineTransform(transform)
    np.bitwise_xor(crop,np.uint8(128),out=dest.view('u1'))
    dest.flush()
    return rgb,inverse
