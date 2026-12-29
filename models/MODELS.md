# Local model assets

IBVAP never downloads weights at runtime. Place validated assets in this folder before enabling their corresponding camera option.

| Capability | Required local asset | Expected file |
|---|---|---|
| Face detection | OpenCV Zoo YuNet ONNX, 232,589 bytes, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | `face_detection_yunet_2023mar.onnx` |
| Offline face gallery comparison | OpenCV Zoo SFace ONNX, 38,696,353 bytes, SHA-256 `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | `face_recognition_sface_2021dec.onnx` |
| Plate OCR | PaddleOCR package and its local English OCR models | managed by PaddleOCR after explicit install |
| Pose | Ultralytics YOLO26n Pose, 17 COCO keypoints | `yolo26n-pose.pt` |
| Fire and smoke | Fine-tuned YOLOv8n (`fire`, `smoke`) | `fire_smoke_yolov8.pt` |
| Audio events | Google YAMNet AudioSet weights converted to ONNX + 521-class map | `yamnet/yamnet.onnx`, `yamnet/yamnet_categories.tsv` |

Model sources: OpenCV Zoo's YuNet/SFace, official Ultralytics pose weights, `mfranzon/fire-smoke-yolov8` (AGPL-3.0), and Google's Apache-2.0 YAMNet weights through a public ONNX conversion. Review deployment licence obligations before distribution.

`qwen3-vl:8b` is already available through local Ollama at `http://127.0.0.1:11434`. IBVAP's optional narrator sends an incident frame only to that local endpoint, and it cannot create, raise, or silence an alarm.

## Calibration rule

Run `python scripts/validate_advanced_models.py` after changing model files or hardware. Face/OCR still require camera-specific enrollment and calibration; visual/audio alarms remain human-verification cues.
