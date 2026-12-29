"""Profile raw trained-model fire candidates without changing detector state."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai.environmental import TrainedFireSmokeDetector


def metrics(frame, confidence, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    crop = frame[max(0,y1):min(height,y2),max(0,x1):min(width,x2)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    warm = float((((hue <= 35) | (hue >= 170)) & (saturation >= 85) & (value >= (200 if confidence < .25 else 150))).mean())
    white = float(((value >= 225) & (saturation <= 70)).mean())
    edge = x1 <= width*.01 or y1 <= height*.01 or x2 >= width*.99 or y2 >= height*.99
    return {"confidence":round(confidence,3),"bbox":box,"warm":round(warm,3),"white":round(white,3),
            "edge":edge,"supported":TrainedFireSmokeDetector._fire_candidate_supported(frame,(confidence,box))}


def scan(path, start, stop, step=.5):
    capture = cv2.VideoCapture(str(ROOT/path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    model = YOLO(str(ROOT/"models/fire_smoke_yolov8.pt"))
    rows=[]
    for seconds in np.arange(start,stop+.001,step):
        capture.set(cv2.CAP_PROP_POS_FRAMES,round(seconds*fps))
        ok,frame=capture.read()
        if not ok: continue
        result=model.predict(frame,conf=.05,imgsz=640,device=None,verbose=False)[0]
        candidates=[]
        for box in result.boxes or []:
            if str(result.names[int(box.cls.item())]).lower() != "fire": continue
            score=float(box.conf.item()); xyxy=[int(v) for v in box.xyxy[0].cpu().tolist()]
            candidates.append(metrics(frame,score,xyxy))
        if candidates: rows.append({"seconds":round(float(seconds),2),"candidates":candidates})
    capture.release()
    return {"video":str(path),"rows":rows}


def main():
    report=[scan(Path("data/videos/fire3.mp4"),0,14),scan(Path("data/videos/fire4.mp4"),8,26),
            scan(Path("data/videos/Avi and Akshat fight.mp4"),0,20,1),
            scan(Path("data/videos/unidentified object left behind.mp4"),0,20,1)]
    output=ROOT/"outputs/fire_candidate_profile.json"
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps([{"video":r["video"],"frames":len(r["rows"]),"rows":r["rows"]} for r in report],indent=2))


if __name__=="__main__": main()
