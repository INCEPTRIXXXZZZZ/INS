# CCTV Model Training & Fine-Tuning Pipeline (`training/`)

This guide pairs with `training/datasets_manifest.json` and `integrations/registry.json` so you can continuously improve detection accuracy across every CCTV use case without breaking the production app.

## 1. Two-Tier Production Inference Strategy
- **Tier 1 (Always-on Edge):** Quantized ONNX / TensorRT FP16/INT8 YOLO models (`person`, `vehicle`, `weapon`, `fire/smoke`, `ppe`, `plate`, `pose`) + `BoxMOT`/`ByteTrack` + `Silero-VAD`.
- **Tier 2 (Verification & Search):** Triggered only on Tier-1 candidates — `SigLIP` (`Fire-Detection-Siglip2` + `Qdrant` semantic search), `PANNs Cnn14` (audio threat verification), and `Qwen-VL` / `Florence-2` (incident narration).

## 2. Standard CCTV Augmentations (Must Enable)
Always train security detectors with conditions matching real low-cost CCTV feeds:
- **Low-light / gamma jitter** (prevents night blindness & IR glare false alarms)
- **Motion blur & defocus blur** (moving subjects in dim scenes)
- **JPEG compression noise** (low-bitrate RTSP streams)
- **Mosaic + multi-scale random crop** (small distant weapons/fires/plates)
- **Elevated / wide-angle perspective** (ceiling/pole-mounted cameras)

## 3. Hard-Negative Mining Loop (Eliminating False Alarms)
1. Operators click **False Positive** in the dashboard drawer (already wired in `frontend/app.js`).
2. Periodically export false-positive snapshots (wallets/phones misread as guns, sunsets/steam as fire, fireworks as gunshots).
3. Add them back into the dataset as **background / negative samples** and re-run fine-tuning.

## 4. Recommended Fine-Tuning Command (YOLO26 / YOLOv11)
```powershell
# Example: fine-tune on a merged YOLO-format CCTV dataset (never commit large datasets to git)
yolo detect train `
  model=yolo26s.pt `
  data=path/to/data.yaml `
  epochs=80 `
  imgsz=640 `
  batch=16 `
  mosaic=1.0 `
  hsv_v=0.5 `
  fliplr=0.5 `
  project=outputs/training `
  name=cctv_v1
```

Export for fast edge inference:
```powershell
yolo export model=outputs/training/cctv_v1/weights/best.pt format=onnx half=True simplify=True
```
