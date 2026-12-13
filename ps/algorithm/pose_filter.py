"""Display filtering in 192 x 256 crop coordinates. Scores are not person probabilities."""
from time import monotonic

import numpy as np


# COCO order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
THRESHOLDS = np.array([.055, .055, .055, .05, .05, .045, .045, .04, .04,
                       .045, .045, .04, .04, .045, .045, .055, .055])
TORSO = [5, 6, 11, 12]


class PoseFilter:
    def __init__(self):
        self.previous = None
        self.last_time = 0

    def apply(self, points, scores, context=None):
        xy = np.asarray(points, dtype=np.float32).copy()
        scores = np.asarray(scores)
        visible = scores >= THRESHOLDS
        reasons = np.where(visible, '', '分数低').astype('<U12')
        shoulders = visible[5:7]
        hips = visible[11:13]
        # A close-up can have reliable shoulders and face, but no hips.
        torso_ok = (shoulders.any() and hips.any()) or (
            shoulders.all() and visible[:5].sum() >= 2)
        anchors = xy[TORSO][visible[TORSO]]
        span = np.linalg.norm(np.ptp(anchors, axis=0)) if len(anchors) else 0
        if not torso_ok or span < 12 or visible.sum() < 5:
            reasons[visible] = '人体证据不足'
            visible[:] = False
        else:
            # Reject collapsed or implausibly long limb segments. Never invent a missing joint.
            for parent, child in ((5,7),(6,8),(7,9),(8,10),(11,13),(12,14),(13,15),(14,16)):
                if not visible[child]:
                    continue
                if not visible[parent]:
                    if child >= 13:
                        visible[child] = False
                        reasons[child] = '缺少髋或膝'
                    continue
                length = np.linalg.norm(xy[child] - xy[parent])
                if length < max(3, span * .10) or length > span * 2.2:
                    visible[child] = False
                    reasons[child] = '骨段长度异常'
            if visible.sum() < 5:
                reasons[visible] = '有效点不足'
                visible[:] = False

        now = monotonic()
        if self.previous is not None and now - self.last_time < .5:
            prior, mask, prior_context = self.previous
            if context == prior_context:
                # Smooth small movements only. Missing points disappear immediately.
                stable = visible & mask & (np.linalg.norm(xy - prior, axis=1) < 12)
                xy[stable] = .6 * xy[stable] + .4 * prior[stable]
        self.previous = (xy, visible, context) if visible.any() else None
        self.last_time = now
        return xy, visible, reasons.tolist()
