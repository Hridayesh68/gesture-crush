#!/usr/bin/env python3
"""Interactive webcam data collector for recording custom 21-point 3D hand signs."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gesture_crush.config import DATA_DIR, POWERUP_CLASSES
from gesture_crush.vision import HandTracker, draw_hand_overlay


KEY_TO_CLASS = {
    ord("0"): "neutral",
    ord("1"): "three_bomb",
    ord("2"): "peace_shuffle",
    ord("3"): "rock_clear",
}


def main() -> None:
    out_csv = DATA_DIR / "custom_gestures.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()

    tracker = HandTracker()
    if not tracker.start():
        print(f"Could not start webcam: {tracker.status_message}")
        return

    counts = {cls: 0 for cls in POWERUP_CLASSES}
    print("Press keys 0-3 while holding a hand sign to record a sample:")
    print("  0: neutral | 1: three_bomb | 2: peace_shuffle | 3: rock_clear | q: quit")

    try:
        with out_csv.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                header = ["label"] + [
                    f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")
                ]
                writer.writerow(header)

            while True:
                frame = tracker.get_latest()
                if frame.rgb_frame is None:
                    continue

                vis_rgb = draw_hand_overlay(frame.rgb_frame, frame.landmarks)
                vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
                status = " | ".join(f"{k}:{v}" for k, v in counts.items())
                cv2.putText(
                    vis_bgr,
                    status,
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (80, 255, 180),
                    2,
                )
                cv2.imshow("GestureCrush - Landmark Recorder (0-3 save, q quit)", vis_bgr)
                key = cv2.waitKey(16) & 0xFF
                if key == ord("q"):
                    break
                if key in KEY_TO_CLASS and frame.landmarks is not None:
                    label = KEY_TO_CLASS[key]
                    flat = frame.landmarks.reshape(-1).tolist()
                    writer.writerow([label, *flat])
                    counts[label] += 1
    finally:
        tracker.stop()
        cv2.destroyAllWindows()
        print(f"Saved samples to {out_csv}. Run `gesture-crush-train` to retrain.")


if __name__ == "__main__":
    main()
