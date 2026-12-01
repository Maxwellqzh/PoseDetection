"""Capture VGA frames in DDR, crop on ARM and run the existing three-stage pose IP."""
import argparse
from itertools import count
import signal
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from preprocess import preprocess
from monitor import draw_pose
import json
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np
from camera import Camera


def main():
    from pynq import Overlay, allocate
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bit',default=str(Path(__file__).resolve().parents[1] / 'hardware/pose3.bit'))
    parser.add_argument('--weights',default=str(Path(__file__).resolve().parents[1] / 'hardware/weights.i8'))
    parser.add_argument('--frames',type=int,default=20)
    framing = parser.add_mutually_exclusive_group()
    framing.add_argument('--portrait',choices=('cw','ccw'),help='rotate the sensor image, then resize the full portrait frame')
    framing.add_argument('--bbox',nargs=4,type=float,default=(0,0,640,480),metavar=('X','Y','W','H'))
    parser.add_argument('--display',action='store_true',help='show matching camera frames and skeletons on Mini DisplayPort')
    parser.add_argument('--live',action='store_true',help='continuously show pose on DisplayPort without saving frames')
    parser.add_argument('--bars',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--preview-jpeg', type=Path, help='publish the latest annotated portrait frame for the phone preview')
    parser.add_argument('--min-score', type=float, default=0.4,
                        help='minimum raw SimCC peak required on both axes to draw a joint')
    args=parser.parse_args()
    if args.preview_jpeg and not (args.live and args.portrait):
        parser.error('--preview-jpeg requires --live and --portrait')
    if not np.isfinite(args.min_score):
        parser.error('--min-score must be finite')
    if args.frames<1 or min(args.bbox[2:])<=0:
        parser.error('expected positive frame count and box dimensions')
    if args.live:
        args.display = True
        def stop_live(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop_live)
    elif args.output is None:
        parser.error("--output is required when saving")
    else:
        args.output.mkdir(parents=True,exist_ok=False)
    ov=Overlay(args.bit)
    core=ov.pose_net
    weights=np.fromfile(args.weights,'i1')
    if weights.size!=488560:
        raise ValueError('unexpected weight size')
    w=allocate(weights.shape,'i1')
    w[:]=weights
    w.flush()
    def slots(shape,dtype):
        return [allocate(shape,dtype) for _ in range(2)]
    raw=slots((480,640),'u2')
    inputs=slots((256,192,3),'i1')
    front=slots((98304,),'i1')
    back=slots((7680,),'i1')
    logits=allocate((17,448),'f4')
    cam=Camera(ov)
    display=None
    pending_frames = {}
    writer = ThreadPoolExecutor(max_workers=1)
    jobs = deque()
    preview_job = None
    next_preview = 0.0

    def publish_preview(image):
        destination = args.preview_jpeg
        temporary = destination.with_suffix('.tmp.jpg')
        if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_JPEG_QUALITY, 72]):
            raise IOError(f'Cannot encode {destination}')
        temporary.replace(destination)

    def save_frame(index, rgb, xy, row, visible):
        stem = f"frame_{index+1:05d}"
        raw_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for suffix, image in (("raw", raw_bgr), ("pose", draw_pose(rgb,xy,visible))):
            if not cv2.imwrite(str(args.output/f"{stem}_{suffix}.jpg"), image):
                raise IOError(f"Could not save {stem}_{suffix}")
        np.save(args.output/f"{stem}_logits.npy", row)

    def prepare(index):
        slot=index%2
        expected = bool(index % 2 == 0)
        next_armed = False
        deadline = monotonic()+2
        while True:
            status = cam.gpio.read(8)
            dma = cam.dma.read(0x34)
            accepted = bool(status & 4) == expected
            if dma & 0x770 or (accepted and status & 8):
                raise RuntimeError(f'capture {index}: DMA={dma:#x} DVP={status:#x}')
            if accepted and not next_armed and (args.live or index+1 < args.frames):
                cam.set_lines(16, 0 if expected else 16)
                next_armed = True
            if dma & 0x1000 and dma & 2 and (accepted or next_armed):
                break
            if monotonic()>deadline:
                raise TimeoutError(f'frame {index} timed out')
            sleep(.0003)
        if cam.dma.read(0x58)!=raw[slot].nbytes:
            raise IOError("short capture")
        if args.live or index+1 < args.frames:
            target=raw[1-slot]
            target.flush()
            addr=int(target.device_address)
            cam.dma.write(0x30,1)
            cam.dma.write(0x34,0x7000)
            cam.dma.write(0x48,addr & 0xffffffff)
            cam.dma.write(0x4c,addr >> 32)
            cam.dma.write(0x58,target.nbytes)
        raw[slot].invalidate()
        img,inv=preprocess(raw[slot],inputs[slot],args.bbox,args.portrait)
        pending_frames[index] = (img, inv)
    try:
        desktop_window = args.live and bool(args.portrait)
        if desktop_window:
            cv2.namedWindow("LightPose", cv2.WINDOW_AUTOSIZE)
            cv2.moveWindow("LightPose", 0, 0)
        elif args.display:
            from monitor import open_monitor, show_pose
            display=open_monitor()
        from camera_config import configure_reference
        configure_reference(cam)
        for reg, val in ((0x3808,2),(0x3809,128),(0x380a,1),(0x380b,224),(0x4740,0x20)):
            cam.write(reg,val)
        # At a 48 MHz sensor timing clock and HTS=2240, 1071 lines gives 20 Hz.
        frame_lines = 1071
        for base in (0x380e, 0x3a02, 0x3a14):
            cam.write(base, frame_lines >> 8)
            cam.write(base + 1, frame_lines & 255)
            if (cam.read(base) << 8 | cam.read(base + 1)) != frame_lines:
                raise RuntimeError(f"Register readback failed at {base:#x}")
        sleep(.4)
        cam.write(0x503d, 0x80 if args.bars else 0)
        start=monotonic()
        cam.request(raw[0])
        prepare(0)
        points=[]
        for tick in (count() if args.live else range(args.frames+2)):
            rd=tick%2
            wr=1-rd
            mask=int(tick<args.frames)+2*int(0<=tick-1<args.frames)+4*int(0<=tick-2<args.frames)
            if args.live:
                mask=1+2*int(tick>=1)+4*int(tick>=2)
            buffers=(inputs[rd],front[wr],front[rd],back[wr],back[rd],logits,w,w,w)
            for off,buf in zip(range(0x18,0x79,12),buffers):
                addr=int(buf.device_address)
                core.write(off,addr&0xffffffff)
                core.write(off+4,addr>>32)
            core.write(0x10,mask)
            core.write(0,1)
            try:
                if args.live or tick+1<args.frames:
                    prepare(tick+1)
            finally:
                deadline=monotonic()+3
                while not core.read(0)&2:
                    if monotonic()>deadline:
                        raise TimeoutError('pose_net did not finish')
                    sleep(0.0005)
            if mask&4:
                completed = monotonic()-start
                logits.invalidate()
                row=np.asarray(logits)
                if not np.isfinite(row).all():
                    raise ValueError('nonfinite pose output')
                rgb, inv = pending_frames.pop(tick-2)
                bins=np.stack([row[:,:192].argmax(1),row[:,192:].argmax(1)],axis=1)
                xy=bins@inv[:,:2].T+inv[:,2]
                scores = np.minimum(row[:, :192].max(axis=1), row[:, 192:].max(axis=1))
                visible = scores >= args.min_score
                if not args.live:
                    points.append(dict(frame=tick-1, result_s=completed, keypoints=xy.tolist()))
                    if len(jobs) >= 8:
                        jobs.popleft().result()
                    jobs.append(writer.submit(save_frame, tick-2, rgb, xy, row.copy(), visible))
                if args.display:
                    if desktop_window:
                        annotated = draw_pose(rgb, xy, visible)
                        if args.preview_jpeg and completed >= next_preview and (preview_job is None or preview_job.done()):
                            if preview_job is not None:
                                preview_job.result()
                            preview_job = writer.submit(publish_preview, annotated)
                            next_preview = max(next_preview + 0.1, completed)
                        cv2.imshow("LightPose", annotated)
                        cv2.waitKey(1)
                    else:
                        show_pose(display,rgb,xy,visible)
                    if args.live and (tick == 2 or (tick-1)%100 == 0):
                        print(f"displayed={tick-1} elapsed={monotonic()-start:.2f}s", flush=True)
        seconds=monotonic()-start
        for job in jobs:
            job.result()
        (args.output/'keypoints.json').write_text(json.dumps(points))
        print(f'{args.frames} frames, {seconds:.3f} s, {args.frames/seconds:.2f} FPS')
    finally:
        try:
            writer.shutdown(wait=True)
            cam.close()
        finally:
            if display is not None:
                display.close()
            if desktop_window:
                cv2.destroyAllWindows()

if __name__=='__main__':
    main()
