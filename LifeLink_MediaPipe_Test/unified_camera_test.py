"""LifeLink phase 3: single-camera detection smoke test. No network commands."""
from pathlib import Path
import time
import cv2
import mediapipe as mp
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'yolo26n.pt'
ALLOWED_OBJECTS = {'bottle', 'cup', 'cell phone', 'remote', 'book', 'mouse',
                   'keyboard', 'sports ball', 'spoon', 'fork', 'bowl', 'banana',
                   'apple', 'orange'}
YOLO_EVERY = 4


def main():
    print('OpenCV:', cv2.__version__)
    print('MediaPipe:', mp.__version__)
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    print('Loading local model:', MODEL.name)
    model = YOLO(str(MODEL))
    holistic_api = mp.solutions.holistic
    drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Camera unavailable. Close any other camera application.')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    count = 0
    objects = []
    last_log = 0.0
    fps = 0.0
    print('[READY] Single camera | detection only | Q to exit')
    try:
        with holistic_api.Holistic(model_complexity=0,
                                    min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5) as holistic:
            while True:
                start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    print('[ERROR] Failed to read camera frame')
                    break
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = holistic.process(rgb)
                if count % YOLO_EVERY == 0:
                    pred = model.predict(frame, imgsz=416, conf=0.35, device='cpu', verbose=False)[0]
                    objects = []
                    for box in pred.boxes:
                        name = pred.names[int(box.cls[0].item())]
                        if name in ALLOWED_OBJECTS:
                            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                            objects.append((name, float(box.conf[0].item()), x1,y1,x2,y2))
                count += 1
                h,w = frame.shape[:2]
                left = result.left_hand_landmarks is not None
                right = result.right_hand_landmarks is not None
                arms = []
                if result.pose_landmarks is not None:
                    lm = result.pose_landmarks.landmark
                    for label, indices in [('L',(11,13,15)), ('R',(12,14,16))]:
                        points = [lm[i] for i in indices]
                        # Draw only joints with adequate landmark visibility.
                        if all(p.visibility >= 0.5 and 0 <= p.x <= 1 and 0 <= p.y <= 1 for p in points):
                            arms.append(label)
                            xy = [(int(p.x*w), int(p.y*h)) for p in points]
                            for a,b in zip(xy,xy[1:]):
                                cv2.line(frame,a,b,(255,180,0),3)
                            for p,name in zip(xy,['S','E','W']):
                                cv2.circle(frame,p,6,(255,180,0),-1)
                                cv2.putText(frame,name,(p[0]+8,p[1]),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,180,0),2)
                for hand in (result.left_hand_landmarks, result.right_hand_landmarks):
                    if hand is not None:
                        drawing.draw_landmarks(frame,hand,holistic_api.HAND_CONNECTIONS)
                for name,conf,x1,y1,x2,y2 in objects:
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),2)
                    cv2.circle(frame,((x1+x2)//2,(y1+y2)//2),5,(0,165,255),-1)
                    cv2.putText(frame,f'{name} {conf:.2f}',(x1,max(20,y1-7)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,165,255),2)
                status = f'Hands: L={left} R={right} | Arms: {",".join(arms) or "none"}'
                obj_status = 'Objects: '+ (', '.join(sorted({o[0] for o in objects})) or 'none')
                cv2.rectangle(frame,(0,0),(w,89),(24,24,24),-1)
                for y,txt in [(20,'LifeLink | Single camera | TEST ONLY'),(42,status),(64,obj_status),(83,f'FPS: {fps:.1f} | Q: exit | No commands')]:
                    cv2.putText(frame,txt,(8,y),cv2.FONT_HERSHEY_SIMPLEX,0.48,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow('LifeLink Unified Camera Test',frame)
                now = time.perf_counter()
                fps = 1/max(now-start,1e-6) if fps == 0 else 0.9*fps+0.1/max(now-start,1e-6)
                if now-last_log >= 2:
                    print(f'{status} | {obj_status} | FPS: {fps:.1f}',flush=True)
                    last_log = now
                if cv2.waitKey(1) & 0xFF in (ord('q'),27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print('[STOPPED] Camera released')


if __name__ == '__main__':
    main()
