import unittest
from types import SimpleNamespace
from complex_gesture import ComplexGesture, pose_features

class WaveTest(unittest.TestCase):
    def run_sequence(self, pieces, side='L', elbow=True):
        g=ComplexGesture(); t=0.; events=[]; blocked=[]; x=0.
        for duration,end in pieces:
            n=round(duration*20)
            for j in range(n):
                if end is None: data=None
                else:
                    q=x+(end-x)*(j+1)/n
                    data={side:(q,-.18,q*.5 if elbow else 0.,.24)}
                b,e=g.update(t,data)
                if b: blocked.append(t)
                if e: events.append(t)
                t+=.05
            if end is not None: x=end
        return g,events,blocked
    def wave(self, direction=1):
        return [(.6,0.)]+[(.42,direction*(.46 if i%2==0 else -.46)) for i in range(6)]
    def test_left_and_right(self):
        for side in ('L','R'):
            for direction in (-1,1):
                g,e,b=self.run_sequence(self.wave(direction),side)
                self.assertEqual(len(e),1); self.assertTrue(b); self.assertEqual(g.strokes,6)
    def test_single_swipe_not_blocked(self):
        _,e,b=self.run_sequence([(.6,0),(.5,.6),(2,.6)])
        self.assertFalse(e);self.assertFalse(b)
    def test_two_strokes_not_emergency(self):
        _,e,b=self.run_sequence([(.6,0),(.45,.5),(.45,-.5),(3,-.5)])
        self.assertFalse(e);self.assertTrue(b)
    def test_wrist_only_rejected(self):
        _,e,_=self.run_sequence(self.wave(),elbow=False)
        self.assertFalse(e)
    def test_tracking_loss(self):
        _,e,_=self.run_sequence([(.6,0),(.42,.46),(.42,-.46),(.7,None)]+self.wave()[1:])
        self.assertFalse(e)
    def test_slow_swipes(self):
        _,e,_=self.run_sequence([(.6,0)]+[(1.6,.46 if i%2==0 else -.46) for i in range(6)])
        self.assertFalse(e)
    def test_release_and_repeat(self):
        _,e,_=self.run_sequence(self.wave()+[(3,-.46),(.5,0)]+self.wave())
        self.assertEqual(len(e),2)
    def test_vertical_only_and_low_arm(self):
        for low in (False,True):
            g=ComplexGesture()
            for i in range(100):
                x=(.5 if i%10<5 else -.5) if low else 0
                y=.5 if low else -.18+(.18 if i%10<5 else -.18)
                b,e=g.update(i*.05,{'L':(x,y,x*.5,.7 if low else .24)})
                self.assertFalse(e);self.assertFalse(b)
    def test_pose_without_hips(self):
        lm=[SimpleNamespace(x=0.,y=0.,visibility=0.) for _ in range(33)]
        for i,x,y in [(11,.4,.5),(12,.6,.5),(13,.44,.58),(15,.43,.38)]:
            lm[i]=SimpleNamespace(x=x,y=y,visibility=.95)
        p=pose_features(SimpleNamespace(landmark=lm))
        self.assertIn('L',p); self.assertTrue(ComplexGesture.elevated(p['L']))
    def test_existing_engine_interaction(self):
        from automatic_runtime import Continuous, InputArbiter
        from multimodal_recognition_v3 import prepare
        bank=[]
        for cmd,(dx,dy) in {'NEXT':(100,0),'PREVIOUS':(-100,0),'CONFIRM':(0,-100),'BACK':(0,100)}.items():
            points=[(i*.05,dx*max(0,min(1,(i-12)/20)),dy*max(0,min(1,(i-12)/20))) for i in range(50)]
            bank.append((cmd,'L Wrist',prepare(points,points[-1][0],'L Wrist')))
        def scenario(pieces):
            g=ComplexGesture(); engine=Continuous(bank); arbiter=InputArbiter(); events=[]; t=0.; x=0.
            for duration,end in pieces:
                n=round(duration*20)
                for j in range(n):
                    q=x+(end-x)*(j+1)/n
                    b,e=g.update(t,{'L':(q,-.18,q*.5,.24)},allow_start=engine.state!='LOCKED')
                    if b:
                        engine.begin_cooldown(t)
                        if e: events.append('EMERGENCY_SHORTCUT')
                    else:
                        event=arbiter.update(t,engine,{'L Wrist':(q*180,-.18*180)},[],set())
                        if event and event[0]!='REJECTED': events.append(event[0])
                    t+=.05
                x=end
            return events
        self.assertEqual(scenario([(1.1,0)]+self.wave()[1:]+[(4,-.46)]),['EMERGENCY_SHORTCUT'])
        self.assertEqual(scenario([(1.1,0),(1,.56),(4,.56)]),['NEXT'])

    def test_disabled_start(self):
        g=ComplexGesture()
        for i in range(100):
            b,e=g.update(i*.05,{'L':(0.,-.18,0.,.24)},allow_start=False)
            self.assertFalse(b or e)

if __name__=='__main__': unittest.main()
