"""
IBVAP Demo Pipeline Script
Run the CV pipeline on an MP4 file and save annotated output.
Can be used standalone without the FastAPI server.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --video data/videos/my_video.mp4
    python scripts/run_demo.py --model yolo26n.pt --confidence 0.3
"""

import argparse
import os
import sys
import time

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import cv2
from dotenv import load_dotenv

# Load env
load_dotenv(os.path.join(PROJECT_ROOT, ".env.example"))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=True)


def main():
    parser = argparse.ArgumentParser(description="IBVAP Demo Pipeline")
    parser.add_argument(
        "--video",
        default=os.getenv("VIDEO_SOURCE", "data/videos/demo.mp4"),
        help="Path to input video (relative to project root)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("MODEL_NAME", "yolo26s.pt"),
        help="YOLO model name",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=float(os.getenv("CONFIDENCE_THRESHOLD", "0.4")),
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=int(os.getenv("IMAGE_SIZE", "640")),
        help="Inference image size",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=int(os.getenv("DETECTION_STRIDE", "2")),
        help="Detection stride (run inference every N frames)",
    )
    parser.add_argument(
        "--device",
        default=os.getenv("DEVICE", "auto"),
        help="Inference device (auto/cuda/cpu)",
    )
    parser.add_argument(
        "--zone-config",
        default=os.getenv("ZONE_CONFIG", "configs/zones.json"),
        help="Zone configuration JSON path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display video in a window during processing",
    )
    args = parser.parse_args()

    # Resolve paths
    video_path = os.path.join(PROJECT_ROOT, args.video)
    zone_config_path = os.path.join(PROJECT_ROOT, args.zone_config)
    output_dir = os.path.join(PROJECT_ROOT, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("  IBVAP — Demo Pipeline")
    print("=" * 60)
    print(f"  Video:    {video_path}")
    print(f"  Model:    {args.model}")
    print(f"  Device:   {args.device}")
    print(f"  Zones:    {zone_config_path}")
    print("=" * 60)

    # Import AI modules
    from ai.sources.video_source import create_source
    from ai.pipeline.detector import Detector
    from ai.tracking.tracker import annotate_frame
    from ai.zones.zone_manager import ZoneManager

    # Initialize source
    source = create_source("file", video_path)
    w, h = source.get_frame_size()
    native_fps = source.get_fps()
    total_frames = source.get_total_frames()

    print(f"\n[Source] {w}x{h} @ {native_fps:.1f} FPS, {total_frames} frames")

    # Initialize detector
    detector = Detector(
        model_name=args.model,
        confidence=args.confidence,
        imgsz=args.imgsz,
        device=args.device,
        stride=args.stride,
    )

    # Initialize zone manager
    zone_mgr = ZoneManager(zone_config_path)

    # Output writer
    output_path = os.path.join(output_dir, "annotated_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(output_path, fourcc, native_fps, (w, h))

    # Process
    frame_count = 0
    event_count = 0
    start_time = time.perf_counter()
    fps_counter = 0
    fps_timer = time.perf_counter()
    current_fps = 0.0

    print("\n[Processing] Starting...")

    while source.is_opened():
        ret, frame = source.read()
        if not ret or frame is None:
            break

        frame_count += 1

        # Detect and track
        batch = detector.detect(frame)
        detections = batch.detections

        # Check zones
        events = zone_mgr.check_intrusions(detections, evaluate_motion=batch.inferred)

        # Draw zones
        annotated = zone_mgr.draw_zones(frame)

        # Draw annotations
        annotated = annotate_frame(annotated, detections, fps=current_fps)

        # Write output
        out_writer.write(annotated)

        # Handle events
        for ev in events:
            event_count += 1
            print(f"  [EVENT #{event_count}] {ev.explanation}")

        # FPS
        fps_counter += 1
        elapsed = time.perf_counter() - fps_timer
        if elapsed >= 1.0:
            current_fps = fps_counter / elapsed
            fps_counter = 0
            fps_timer = time.perf_counter()

        # Progress
        if frame_count % 100 == 0:
            pct = (frame_count / total_frames * 100) if total_frames > 0 else 0
            print(f"  Frame {frame_count}/{total_frames} ({pct:.1f}%) — {current_fps:.1f} FPS — {len(detections)} detections")

        # Show window if requested
        if args.show:
            cv2.imshow("IBVAP Demo", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[User] Quit requested")
                break

    # Cleanup
    total_time = time.perf_counter() - start_time
    source.release()
    out_writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Summary
    avg_fps = frame_count / total_time if total_time > 0 else 0
    print("\n" + "=" * 60)
    print("  Processing Complete")
    print("=" * 60)
    print(f"  Frames processed:  {frame_count}")
    print(f"  Total time:        {total_time:.1f}s")
    print(f"  Average FPS:       {avg_fps:.1f}")
    print(f"  Intrusion events:  {event_count}")
    print(f"  Output saved:      {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
