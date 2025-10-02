#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple webcam labeler: press number keys (1..9) to instantly save a frame
into the corresponding class folder. Keeps a CSV log and shows an on-screen HUD.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(
        description="Webcam labeler: press 1..9 to save labeled images instantly."
    )
    p.add_argument("--labels", nargs="+", required=True,
                   help="List of class names in order (max 9). Example: --labels apple banana")
    p.add_argument("--out", default="data", help="Output root directory (default: data)")
    p.add_argument("--split", default="train", help="Subfolder split name: train/val/test (default: train)")
    p.add_argument("--camera", type=int, default=0, help="Preferred webcam index to try first (default: 0)")
    p.add_argument("--width", type=int, default=0, help="Capture width (0 = keep driver default)")
    p.add_argument("--height", type=int, default=0, help="Capture height (0 = keep driver default)")
    p.add_argument("--flip", action="store_true", help="Flip horizontally (mirror view)")
    p.add_argument("--jpg-quality", type=int, default=95, help="JPEG quality 0-100 (default: 95)")
    p.add_argument("--font-scale", type=float, default=0.7, help="HUD font scale (default: 0.7)")
    p.add_argument("--thickness", type=int, default=2, help="HUD text thickness (default: 2)")
    return p.parse_args()


def ensure_dirs(out_root: Path, split: str, labels: list[str]) -> dict[str, Path]:
    """
    Create output directories for each label and return mapping label->Path.
    Also store classes.json at out_root.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "classes.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    split_root = out_root / split
    split_root.mkdir(parents=True, exist_ok=True)

    dirs = {}
    for lab in labels:
        p = split_root / lab
        p.mkdir(parents=True, exist_ok=True)
        dirs[lab] = p
    return dirs


def init_counts(dirs: dict[str, Path]) -> dict[str, int]:
    """
    Initialize per-label counters by scanning existing files.
    """
    counts = {}
    for lab, p in dirs.items():
        counts[lab] = sum(1 for f in p.glob("*.jpg"))
    return counts


def draw_hud(frame, text_lines, font_scale=0.7, thickness=2):
    """
    Render a simple semi-transparent HUD with multiple text lines.
    """
    if frame is None:
        return frame

    overlay = frame.copy()
    h, w = frame.shape[:2]
    pad = 10
    line_h = int(24 * font_scale) + 8

    box_h = pad * 2 + line_h * len(text_lines)
    box_w = int(w * 0.48)
    x0, y0 = pad, pad
    x1, y1 = x0 + box_w, y0 + box_h

    # Box
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Text
    y = y0 + pad + line_h - 8
    for line in text_lines:
        cv2.putText(frame, line, (x0 + pad, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_h
    return frame


def save_capture(img, dst_dir: Path, label: str, jpg_quality: int) -> Path:
    """
    Save the given frame to dst_dir with a timestamped filename.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    # Add a short monotonic suffix to avoid collisions within the same second
    suffix = f"{int((time.time() % 1)*1000):03d}"
    fname = f"{label}_{ts}_{suffix}.jpg"
    fpath = dst_dir / fname
    ok = cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
    if not ok:
        raise RuntimeError("Failed to write image file")
    return fpath


def append_csv(csv_path: Path, row: dict):
    """
    Append a row to CSV log, creating header if needed.
    """
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "split", "label", "filepath"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)


# ---------------- Camera helpers (backend & discovery) ---------------- #

def detect_backend() -> int:
    """
    Choose a sane OpenCV backend per OS.
    - Linux: V4L2
    - Windows: DirectShow
    - macOS: AVFoundation
    - Fallback: ANY
    """
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        # AVFoundation tends to be the most reliable on macOS
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def try_configure_common(cap, width: int, height: int):
    """
    Apply commonly helpful settings: resolution, MJPG fourcc, FPS.
    """
    # Resolution first
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # FourCC MJPG improves latency/compat on many webcams
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass

    # Target a reasonable FPS
    try:
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass


def open_first_camera(preferred_index: int, width: int, height: int):
    """
    Try opening the preferred index first, then fall back across 0..5.
    Returns (cap, actual_index) or (None, None) if none open.
    """
    backend = detect_backend()
    candidates = [preferred_index] + [i for i in range(6) if i != preferred_index]
    for idx in candidates:
        cap = cv2.VideoCapture(idx, backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            continue
        try_configure_common(cap, width, height)

        if cap.isOpened():
            return cap, idx

        cap.release()

    return None, None


# ------------------------------- Main --------------------------------- #

def main():
    args = parse_args()

    labels = args.labels
    if not (1 <= len(labels) <= 9):
        print("Please provide between 1 and 9 labels. Example: --labels apple banana", file=sys.stderr)
        sys.exit(2)

    out_root = Path(args.out).resolve()
    label_dirs = ensure_dirs(out_root, args.split, labels)
    counts = init_counts(label_dirs)
    csv_path = out_root / "captures.csv"

    # Key mapping: '1'..'9' -> labels[0]..labels[8]
    key_to_label = {ord(str(i + 1)): lab for i, lab in enumerate(labels)}

    # Open camera with backend-aware discovery
    cap, actual_idx = open_first_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"Could not open any camera (tried indices {list(range(6))}). "
              f"If on Linux, check /dev/video* and that no other app is using the camera.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Using camera index: {actual_idx} "
          f"({'/dev/video'+str(actual_idx) if sys.platform.startswith('linux') else 'OK'})")

    last_saved_path = None
    show_hud = True
    paused = False

    window = "Webcam Labeler"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    # Pre-read a frame to ensure stream works
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Failed to read the first frame from webcam.", file=sys.stderr)
        cap.release()
        sys.exit(1)

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read frame from webcam.", file=sys.stderr)
                break

        if args.flip and ret:
            frame = cv2.flip(frame, 1)

        # Build HUD text lines
        if show_hud and frame is not None:
            lines = [
                "Press 1..9 to SAVE into that class",
                "u: undo last | p: pause | h: toggle help | q/ESC: quit",
                f"Split: {args.split} | Output: {str(out_root)}",
                "Classes:"
            ]
            # Add class lines with counts
            for idx, lab in enumerate(labels, start=1):
                c = counts.get(lab, 0)
                lines.append(f"  [{idx}] {lab}  (saved: {c})")
            if last_saved_path:
                lines.append(f"Last saved: {last_saved_path.name}")
            frame = draw_hud(frame, lines, font_scale=args.font_scale, thickness=args.thickness)

        # Show
        cv2.imshow(window, frame)

        # Handle key
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):  # ESC or q
            break
        elif key == ord('h'):
            show_hud = not show_hud
        elif key == ord('p'):
            paused = not paused
        elif key == ord('u'):
            # Undo: remove last saved file if exists
            if last_saved_path and last_saved_path.exists():
                try:
                    os.remove(last_saved_path)
                    # Decrement count for its label (parse from filename prefix)
                    name = last_saved_path.stem  # label_YYYYmmdd_...
                    lab = name.split("_", 1)[0]
                    if lab in counts and counts[lab] > 0:
                        counts[lab] -= 1
                    print(f"Undone: {last_saved_path}")
                except Exception as e:
                    print(f"Failed to undo: {e}")
                last_saved_path = None
        elif key in key_to_label:
            lab = key_to_label[key]
            try:
                fpath = save_capture(frame, label_dirs[lab], lab, args.jpg_quality)
                counts[lab] += 1
                last_saved_path = fpath
                append_csv(csv_path, {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "split": args.split,
                    "label": lab,
                    "filepath": str(fpath),
                })
                # Brief visual feedback: draw a green rectangle flash
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (4, 4), (w - 4, h - 4), (0, 255, 0), 6)
                cv2.imshow(window, frame)
                cv2.waitKey(60)  # small flash delay
            except Exception as e:
                print(f"Error saving image: {e}", file=sys.stderr)

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
