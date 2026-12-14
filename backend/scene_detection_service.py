"""OpenCV scene-change candidates for a stored Rewind AI video.

This is a heuristic detector; detections are not ground-truth scene boundaries.
"""
from pathlib import Path
import cv2
import numpy as np


def _hist(frame, mode):
    if mode == "center":
        width = frame.shape[1]
        frame = frame[:, int(width * .34):max(int(width * .66), int(width * .34) + 1)]
    frame = cv2.resize(frame, (90, 120))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _gray(frame, mode):
    """Low-resolution grayscale thumbnail for structure comparison."""
    if mode == "center":
        width = frame.shape[1]
        frame = frame[:, int(width * .34):max(int(width * .66), int(width * .34) + 1)]
    frame = cv2.resize(frame, (90, 120))
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def detect_scenes(video_path: Path, mode="center", threshold=.65, interval=.2, min_gap=1.0):
    if mode not in {"full", "center"}:
        raise ValueError("mode는 full 또는 center여야 합니다.")
    if not 0 <= threshold <= 2:
        raise ValueError("threshold 범위는 0~2입니다.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"영상 파일을 열 수 없습니다: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count <= 0:
            raise ValueError("영상 FPS 또는 프레임 수를 읽을 수 없습니다.")
        duration = count / fps
        prev = None
        prev_gray = None
        last_cut = -min_gap
        cuts = []
        # Frame indices instead of repeated floating-point timestamp seeking.
        for frame_id in sorted(set(min(count-1, round(t*fps)) for t in np.arange(0, duration, interval))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = cap.read()
            if not ok:
                continue
            time_s = frame_id / fps
            hist = _hist(frame, mode)
            gray = _gray(frame, mode)
            if prev is not None:
                score = 1.0 - float(cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL))
                # A color-to-monochrome cut may keep a similar H/S histogram;
                # a large per-pixel luminance change can still reveal it.
                gray_difference = float(np.mean(cv2.absdiff(prev_gray, gray)) / 255.0)
                histogram_cut = score >= threshold
                grayscale_cut = gray_difference >= 0.20
                if (histogram_cut or grayscale_cut) and time_s - last_cut >= min_gap:
                    cuts.append({
                        "time": round(time_s, 2),
                        "difference": round(score, 4),
                        "gray_difference": round(gray_difference, 4),
                        "reason": "histogram" if histogram_cut else "grayscale",
                    })
                    last_cut = time_s
            prev = hist
            prev_gray = gray
        starts = [0.0] + [cut["time"] for cut in cuts]
        ends = [cut["time"] for cut in cuts] + [round(duration, 2)]
        scenes = [{"index": i+1, "start": round(s, 2), "end": round(e, 2)}
                  for i, (s, e) in enumerate(zip(starts, ends)) if e > s]
        return {"duration": round(duration, 2), "mode": mode, "threshold": threshold,
                "interval": interval, "total_cuts": len(cuts), "cuts": cuts, "scenes": scenes}
    finally:
        cap.release()
