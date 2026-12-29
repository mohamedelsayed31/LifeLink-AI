"""LifeLink facial-expression monitoring + gaze features (Phase IV, rubric items 5 and 6).

Method (facial landmarks and gaze heatmap, as in Lab 7; MediaPipe, as in Lab 5):
  * MediaPipe already finds the face points for the camera program. We use 25 of them and the two pupils,
    under the numbers of the well-known 68-point face map.
  * Expression = distances between those points, compared with the person's own neutral face.
  * Gaze = position of the pupil between the eye corners + how open the eyelids are (they go down when
    we look down) + direction of the head.
    The browser changes these numbers to a place on the screen after a 9-point calibration.
Academic demo. Not a validated emotion / pain detector.
"""
from __future__ import annotations
from collections import Counter, deque
from math import hypot
import numpy as np

EXPRESSIONS = ('NEUTRAL', 'HAPPY', 'SAD', 'SURPRISED', 'DISTRESS')
BASELINE_FRAMES = 30            # ~2 s of relaxed face
EYE_A = (36, 37, 38, 39, 40, 41)  # eye on the image-left side: outer corner 36, inner corner 39
EYE_B = (42, 43, 44, 45, 46, 47)  # eye on the image-right side: inner corner 42, outer corner 45
# number in the 68-point face map -> number in the MediaPipe face mesh
MESH = {0: 234, 16: 454, 8: 152, 27: 168, 30: 4, 19: 105, 21: 107, 22: 336, 24: 334,      # cheeks, chin, nose, brows
        36: 33, 37: 160, 38: 158, 39: 133, 40: 153, 41: 144,                              # eye A
        42: 362, 43: 385, 44: 387, 45: 263, 46: 373, 47: 380,                             # eye B
        48: 61, 54: 291, 62: 13, 66: 14}                                                  # mouth
PUPILS = (468, 473)


def _d(a, b): return hypot(a[0] - b[0], a[1] - b[1])
def _clamp(v, lo=0.0, hi=1.0): return lo if v < lo else hi if v > hi else v


def eye_aspect(p, idx):
    """Eye openness: (two vertical lid distances) / (2 x eye width). Falls when the eye closes or squints."""
    a, b, c, d, e, f = (p[i] for i in idx)
    return (_d(b, f) + _d(c, e)) / (2 * max(_d(a, d), 1e-6))


def mesh_points(face, w=640, h=480):
    """MediaPipe face -> (points as seen, the same points turned to the front, pupils turned to the front).

    Turning the face to the front keeps the distances the same when the patient moves the head.
    """
    if face is None or len(face.landmark) < 478: return None, None, None
    p3 = {k: np.array((face.landmark[i].x * w, face.landmark[i].y * h, face.landmark[i].z * w)) for k, i in MESH.items()}
    right = p3[16] - p3[0]; right = right / max(np.linalg.norm(right), 1e-6)            # cheek to cheek
    down = p3[8] - p3[27]; down = down - right * down.dot(right); down = down / max(np.linalg.norm(down), 1e-6)
    turn = lambda q: (float(q.dot(right)), float(q.dot(down)))
    pupils = [turn(np.array((face.landmark[i].x * w, face.landmark[i].y * h, face.landmark[i].z * w))) for i in PUPILS]
    return {k: (float(q[0]), float(q[1])) for k, q in p3.items()}, {k: turn(q) for k, q in p3.items()}, pupils


def pupil_offset(p, idx, pupil):
    """Where the pupil is between the two eye corners: (0, 0) = middle, x = -1 / +1 at the corners."""
    a, d = p[idx[0]], p[idx[3]]; half = max(_d(a, d) / 2, 1e-6)
    return (pupil[0] - (a[0] + d[0]) / 2) / half, (pupil[1] - (a[1] + d[1]) / 2) / half


def extract(seen, p=None, pupils=None):
    """Measurements that do not depend on the distance to the camera. None when there is no usable face."""
    if seen is None: return None
    p = p or seen
    fw = _d(seen[0], seen[16]); fh = _d(seen[27], seen[8])
    if fw < 20 or fh < 15: return None
    mid_x = (seen[0][0] + seen[16][0]) / 2
    yaw = (seen[30][0] - mid_x) / fw                                   # nose offset inside the face box
    pitch = (seen[30][1] - seen[27][1]) / fh                        # nose length ratio changes when nodding
    fw = _d(p[0], p[16]); fh = _d(p[27], p[8])
    ear = (eye_aspect(p, EYE_A) + eye_aspect(p, EYE_B)) / 2
    mouth_w = _d(p[48], p[54]) / fw
    mouth_open = _d(p[62], p[66]) / fh                              # inner-lip gap
    corner_y = (p[48][1] + p[54][1]) / 2
    smile_lift = (p[62][1] - corner_y) / fh                         # bigger when the mouth corners go up (upper lip: it stays when the mouth opens)
    eye_top_y = (min(p[37][1], p[38][1]) + min(p[43][1], p[44][1])) / 2
    brow_h = (eye_top_y - (p[19][1] + p[24][1]) / 2) / fh           # larger = brows raised
    brow_gap = _d(p[21], p[22]) / fw                                # smaller = brows pulled together (furrow)
    gx = gy = 0.0
    if pupils is not None:
        a = pupil_offset(p, EYE_A, pupils[0]); b = pupil_offset(p, EYE_B, pupils[1])
        gx = (a[0] + b[0]) / 2; gy = a[1] + b[1]                     # up/down is a small movement, so it counts double
    return dict(yaw=yaw, pitch=pitch, ear=ear, mouth_w=mouth_w, mouth_open=mouth_open, smile_lift=smile_lift,
                brow_h=brow_h, brow_gap=brow_gap, gx=gx, gy=gy)


class FaceAnalyzer:
    """Stateful per-frame analyser: neutral baseline, expression smoothing, blink counting."""
    def __init__(self, hold=0.5):
        self.hold = hold
        self.reset()

    def reset(self):
        self._base_samples = []; self.base = None
        self._votes = deque(maxlen=9)
        self.expression = 'NEUTRAL'; self.confidence = 0.0
        self._cand = 'NEUTRAL'; self._cand_since = 0.0
        self._eye_closed_since = None; self.blinks = 0; self._blink_times = deque(maxlen=30)
        self.last_seen = None

    def recalibrate(self): self._base_samples = []; self.base = None; self._votes.clear()

    def _update_baseline(self, f):
        if abs(f['yaw']) > .2 or f['mouth_open'] > .06: return     # learn only from a calm, frontal face
        self._base_samples.append(f)
        if len(self._base_samples) >= BASELINE_FRAMES:
            keys = ('ear', 'mouth_w', 'mouth_open', 'smile_lift', 'brow_h', 'brow_gap')
            n = len(self._base_samples)
            self.base = {k: sorted(s[k] for s in self._base_samples)[n // 2] for k in keys}

    def _classify(self, f):
        b = self.base
        d_smile = f['smile_lift'] - b['smile_lift']; d_w = f['mouth_w'] - b['mouth_w']
        d_open = f['mouth_open'] - b['mouth_open']; d_brow = f['brow_h'] - b['brow_h']
        d_gap = f['brow_gap'] - b['brow_gap']; d_ear = f['ear'] - b['ear']
        wide_open = d_open > .05                       # an open mouth pulls the corners down, that is not sad
        scores = {
            'HAPPY':     _clamp(max(0 if wide_open else d_smile / .02, d_w / .06)),
            'SURPRISED': _clamp(min(d_open / .045, max(d_brow / .02, d_open / .15))),
            # nodding the head already changes this by .010, a really sad mouth by about .017
            'SAD':       0 if wide_open else _clamp(max(-d_smile, 0) / .024 * (1 if d_brow < .012 else .4)),
            # pain: the brows go down or together AND the eyes get narrow
            'DISTRESS':  _clamp(min(max(-d_brow / .012, -d_gap / .03, 0), max(-d_ear, 0) / .025)),
        }
        if scores['SURPRISED'] > .6: scores['HAPPY'] *= .4
        if scores['DISTRESS'] > .6: scores['SURPRISED'] *= .4
        label, score = max(scores.items(), key=lambda kv: kv[1])
        return (label, score) if score >= .55 else ('NEUTRAL', 1 - max(scores.values()))

    def update(self, t, seen, front=None, pupils=None):
        """Always returns a JSON-able dict so the UI can show 'no face'."""
        f = extract(seen, front, pupils)
        if f is None:
            if self.last_seen is not None and t - self.last_seen > 1.0:
                self._votes.clear(); self.expression = 'NEUTRAL'; self.confidence = 0.0
            return dict(face=False, t=round(t, 3))
        self.last_seen = t
        if self.base is None:
            self._update_baseline(f)
            return dict(face=True, t=round(t, 3), expression='CALIBRATING', confidence=0.0,
                        baseline=round(len(self._base_samples) / BASELINE_FRAMES, 2), **self._gaze(f, t))
        # Closed eyes (sleeping, blinking) say nothing about the feeling.
        closed = f['ear'] < self.base['ear'] * .6
        label, score = ('NEUTRAL', .5) if closed else self._classify(f)
        if not closed and label in ('NEUTRAL', 'SAD'):
            # The normal face follows the patient slowly, so a calm face does not stay "sad".
            step = .004 if label == 'NEUTRAL' else .001
            for k in self.base: self.base[k] += step * (f[k] - self.base[k])
        self._votes.append(label)
        top, n = Counter(self._votes).most_common(1)[0]
        if n >= max(3, len(self._votes) // 2 + 1) and top != self._cand: self._cand, self._cand_since = top, t
        if self._cand != self.expression and t - self._cand_since >= self.hold: self.expression = self._cand
        self.confidence = round(score if label == self.expression else 0.5 * score, 2)
        return dict(face=True, t=round(t, 3), expression=self.expression, confidence=self.confidence,
                    raw=label, baseline=1.0, **self._gaze(f, t))

    def _gaze(self, f, t):
        closed = self.base is not None and f['ear'] < self.base['ear'] * .6
        blink = False
        if closed and self._eye_closed_since is None: self._eye_closed_since = t
        if not closed and self._eye_closed_since is not None:
            if .05 <= t - self._eye_closed_since <= .6:
                blink = True; self.blinks += 1; self._blink_times.append(t)
            self._eye_closed_since = None
        rate = sum(1 for x in self._blink_times if t - x <= 60)
        return dict(gx=round(float(f['gx']), 4), gy=round(float(f['gy']), 4), lid=round(f['ear'] * 2, 4),
                    yaw=round(f['yaw'], 4), pitch=round(f['pitch'], 4),
                    eyes_closed=bool(closed), blink=blink, blinks=self.blinks, blinks_per_min=rate)

