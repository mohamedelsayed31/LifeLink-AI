"""Offline tests for face_analysis.py (no camera needed).   Run:  python test_face_analysis.py
Synthetic 68-point faces check the expression/gaze/blink rules."""
import face_analysis as fa

def neutral():
    """A symmetric 68-point face, 200 px wide, centred in a 640x480 frame."""
    p = [(320.0, 240.0)] * 68
    def s(i, x, y): p[i] = (float(x), float(y))
    s(0, 220, 220); s(16, 420, 220); s(8, 320, 380); s(27, 320, 210); s(30, 320, 255)
    for base, cx in ((36, 270), (42, 370)):                 # eyes: width 32, open height 8
        s(base, cx - 16, 215); s(base + 3, cx + 16, 215)
        s(base + 1, cx - 7, 211); s(base + 2, cx + 7, 211); s(base + 4, cx + 7, 219); s(base + 5, cx - 7, 219)
    s(48, 285, 320); s(54, 355, 320); s(62, 320, 318); s(66, 320, 326)
    s(19, 270, 190); s(24, 370, 190); s(21, 300, 195); s(22, 340, 195)
    return p


def pupils(dx=0, dy=0):
    """Both pupils, moved a few pixels from the middle of the eye."""
    return [(270 + dx, 215 + dy), (370 + dx, 215 + dy)]


def run(mod=None, frames=40, look=None):
    an = fa.FaceAnalyzer(hold=0.2); t = 0.0
    for _ in range(fa.BASELINE_FRAMES + 2): an.update(t, neutral(), None, pupils()); t += .066
    assert an.base, 'baseline should be learnt'
    out = None
    for _ in range(frames):
        p = neutral()
        if mod: mod(p)
        out = an.update(t, p, None, look or pupils()); t += .066
    return out, an


def move(p, i, x, y): p[i] = (float(x), float(y))

def test_neutral():
    out, _ = run(); assert out['expression'] == 'NEUTRAL', out

def test_happy():
    def m(p): move(p, 48, 278, 310); move(p, 54, 362, 310)
    out, _ = run(m); assert out['expression'] == 'HAPPY', out

def test_sad():
    def m(p): move(p, 48, 285, 332); move(p, 54, 355, 332)
    out, _ = run(m); assert out['expression'] == 'SAD', out

def test_nodding_is_not_sad():
    def m(p): move(p, 48, 285, 321.7); move(p, 54, 355, 321.7)      # the change of a 15 degree nod
    out, _ = run(m); assert out['expression'] == 'NEUTRAL', out

def test_same_face_becomes_normal():
    def m(p): move(p, 48, 285, 323); move(p, 54, 355, 323)
    out, _ = run(m, 600); assert out['expression'] == 'NEUTRAL', out

def test_surprised():
    def m(p):
        move(p, 66, 320, 345); move(p, 19, 270, 175); move(p, 24, 370, 175)
    out, _ = run(m); assert out['expression'] == 'SURPRISED', out

def test_distress():
    def m(p):
        move(p, 21, 310, 202); move(p, 22, 330, 202); move(p, 19, 270, 203); move(p, 24, 370, 203)
        for b in (36, 42):
            move(p, b + 4, p[b + 4][0], 216.5); move(p, b + 5, p[b + 5][0], 216.5)
    out, _ = run(m); assert out['expression'] == 'DISTRESS', out

def test_pupil_direction():
    right, _ = run(None, 3, pupils(dx=6)); left, _ = run(None, 3, pupils(dx=-6))
    down, _ = run(None, 3, pupils(dy=2)); up, _ = run(None, 3, pupils(dy=-2))
    assert right['gx'] > .3 and left['gx'] < -.3, (left['gx'], right['gx'])
    assert down['gy'] > up['gy'], (up['gy'], down['gy'])

def test_blink_and_no_face():
    an = fa.FaceAnalyzer(); t = 0.
    for _ in range(fa.BASELINE_FRAMES + 2): an.update(t, neutral(), None, pupils()); t += .066
    for _ in range(4):
        p = neutral()
        for b in (36, 42):
            move(p, b + 1, p[b + 1][0], 214.5); move(p, b + 2, p[b + 2][0], 214.5); move(p, b + 4, p[b + 4][0], 215.5); move(p, b + 5, p[b + 5][0], 215.5)
        an.update(t, p, None, pupils()); t += .066
    an.update(t, neutral(), None, pupils()); assert an.blinks == 1, an.blinks
    assert an.update(t + .1, None)['face'] is False

def test_sleeping_is_not_pain():
    def m(p):
        for b in (36, 42):
            for i, y in ((1, 214.5), (2, 214.5), (4, 215.5), (5, 215.5)): move(p, b + i, p[b + i][0], y)
    out, _ = run(m); assert out['expression'] == 'NEUTRAL' and out['eyes_closed'], out

if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'): fn(); print('[PASS]', name)
