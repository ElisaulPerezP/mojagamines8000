#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Live prediction from webcam using the trained ResNet18 classifier (0..5 fingers).
- Auto-picks best checkpoint from runs/classifier_resnet18
- Shows predicted class and confidence
- Optional smoothing over last N frames
- Backend-aware camera open (V4L2 on Linux, DSHOW on Windows, AVFoundation on macOS)
"""

import os, json, argparse, time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# Help OpenCV GUI on Wayland
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


# -------------------- Camera helpers -------------------- #

def detect_backend() -> int:
    """Pick a sane OpenCV backend for the OS."""
    if os.name == "posix" and "linux" in os.sys.platform:
        return cv2.CAP_V4L2
    if os.name == "nt":
        return cv2.CAP_DSHOW
    if os.sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def try_configure_common(cap: cv2.VideoCapture, width: int, height: int):
    """Resolution, MJPG FourCC, target FPS."""
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # MJPG often lowers latency on USB webcams
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_FPS, 30)
    except Exception:
        pass


def open_first_camera(preferred: int, width: int, height: int):
    """Try preferred index first, then 0..5."""
    backend = detect_backend()
    candidates = [preferred] + [i for i in range(6) if i != preferred]
    for idx in candidates:
        cap = cv2.VideoCapture(idx, backend)
        if cap is not None and cap.isOpened():
            try_configure_common(cap, width, height)
            # quick probe
            ok, _ = cap.read()
            if ok:
                return cap, idx
            cap.release()
    return None, None


# -------------------- Model / Inference -------------------- #

def load_checkpoint(runs_dir: Path, ckpt_arg: str | None):
    """Pick checkpoint: --ckpt or best->interrupt->last."""
    if ckpt_arg:
        ckpt = Path(ckpt_arg)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return ckpt
    for name in ["best_model.pt", "interrupt_model.pt", "last_model.pt"]:
        p = runs_dir / name
        if p.exists():
            return p
    raise FileNotFoundError("No checkpoint found (best/interrupt/last). Train first.")


def build_model(num_classes: int, device: torch.device):
    """ResNet18 head matching training script (Dropout + Linear)."""
    model = models.resnet18(weights=None)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_feats, num_classes))
    return model.to(device).eval()


def draw_prob_bars(frame, classes, probs, origin=(10, 70), bar_w=220, bar_h=18, gap=6):
    """Draw per-class probability bars."""
    x0, y0 = origin
    for i, (name, p) in enumerate(zip(classes, probs)):
        y = y0 + i * (bar_h + gap)
        # background
        cv2.rectangle(frame, (x0, y), (x0 + bar_w, y + bar_h), (40, 40, 40), -1)
        # fill
        fill = int(bar_w * float(p))
        cv2.rectangle(frame, (x0, y), (x0 + fill, y + bar_h), (0, 180, 0), -1)
        # text
        cv2.putText(frame, f"{name}: {p:.2f}", (x0 + bar_w + 10, y + bar_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="Live finger-count prediction from webcam")
    ap.add_argument("--runs-dir", default="runs/classifier_resnet18", help="Folder with classes.json and checkpoints")
    ap.add_argument("--ckpt", default=None, help="Path to a specific checkpoint .pt (optional)")
    ap.add_argument("--camera", type=int, default=0, help="Preferred camera index (default: 0)")
    ap.add_argument("--width", type=int, default=640, help="Capture width")
    ap.add_argument("--height", type=int, default=480, help="Capture height")
    ap.add_argument("--img-size", type=int, default=224, help="Model input size")
    ap.add_argument("--flip", action="store_true", help="Mirror view")
    ap.add_argument("--smooth", type=int, default=5, help="Temporal smoothing window (frames); 1 = off")
    ap.add_argument("--show-bars", action="store_true", help="Draw per-class probability bars")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    classes_path = runs_dir / "classes.json"
    if not classes_path.exists():
        raise FileNotFoundError(f"{classes_path} not found")

    classes = json.loads(classes_path.read_text())
    num_classes = len(classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = load_checkpoint(runs_dir, args.ckpt)
    model = build_model(num_classes, device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    # Preprocessing (match evaluation transforms in training)
    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    # Camera
    cap, idx = open_first_camera(args.camera, args.width, args.height)
    if cap is None:
        raise RuntimeError("Could not open any camera (tried 0..5). Is it in use by another app?")
    print(f"Using camera index: {idx} ({'/dev/video'+str(idx) if os.name=='posix' else 'OK'})")
    cv2.namedWindow("Live", cv2.WINDOW_NORMAL)

    # Smoothing
    smooth_n = max(1, int(args.smooth))
    buf = deque(maxlen=smooth_n)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Failed to read frame. Exiting.")
            break

        if args.flip:
            frame = cv2.flip(frame, 1)

        # Prepare input (BGR -> RGB -> PIL -> transforms)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        x = tfm(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        # Temporal smoothing
        buf.append(probs)
        smoothed = np.mean(buf, axis=0) if smooth_n > 1 else probs
        top = int(np.argmax(smoothed))
        conf = float(smoothed[top])

        # HUD
        text = f"{classes[top]} ({conf:.2f})"
        cv2.putText(frame, f"ckpt: {ckpt.name}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, text, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)

        if args.show_bars:
            draw_prob_bars(frame, classes, smoothed, origin=(10, 80), bar_w=220, bar_h=18, gap=6)

        cv2.imshow("Live", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27 or k == ord('q'):
            break
        elif k == ord('f'):
            args.flip = not args.flip
        elif k == ord('s'):
            out = runs_dir / f"live_{int(time.time())}.jpg"
            cv2.imwrite(str(out), frame)
            print(f"Saved frame: {out}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
