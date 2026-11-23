# REWIND_AI2_02_INDEX_PATCH
"""Optional V8 result post-processor: split retrieved spans at actual video cuts.

This is *not* a flower / object detector. The original V8 CLIP retrieval is
unchanged. Video cuts are estimated from 0.25-second video samples.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from backend.video_service import VIDEO_DIR
from backend.multilingual_service import get_models, get_video_features

# These settings apply to cut *detection*, not a fixed clip duration.
CUT_SAMPLE_INTERVAL = 0.25
MIN_CUT_SPACING = 0.8
MIN_PIECE_LENGTH = 0.6
# Conservative evidence gate; can still produce false positives or omissions.
MIN_SCENE_PEAK = 0.20  # candidate floor; not a semantic verifier
def _frame_signature(frame):
    img = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return hist, gray


@lru_cache(maxsize=20)
def _find_cuts_cached(path_str: str, mtime_ns: int, file_size: int):
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError('장면 전환 분석용 영상을 열 수 없습니다.')
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frame_count <= 0:
            return ()
        duration = frame_count / fps
        sample_t = np.arange(0, duration, CUT_SAMPLE_INTERVAL)
        prev = None
        changes = []
        for sec in sample_t:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(sec) * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            sig = _frame_signature(frame)
            if prev is not None:
                hist_d = float(cv2.compareHist(prev[0], sig[0], cv2.HISTCMP_BHATTACHARYYA))
                pixel_d = float(np.mean(cv2.absdiff(prev[1], sig[1]))) / 255.0
                # The hist and pixel terms are both normalized in [0, 1].
                changes.append((float(sec), max(hist_d, 2 * pixel_d)))
            prev = sig
        if len(changes) < 4:
            return ()
        vals = np.array([score for _, score in changes], dtype=np.float64)
        median = float(np.median(vals))
        mad = float(np.median(np.abs(vals - median)))
        # High-confidence cuts only: avoid chopping continuous camera motion.
        cutoff = max(0.40, median + 6.0 * mad, float(np.percentile(vals, 97)))
        candidates = [(t, value) for t, value in changes if value >= cutoff]
        candidates.sort(key=lambda item: item[1], reverse=True)
        chosen = []
        for timepoint, _ in candidates:
            if all(abs(timepoint - other) >= MIN_CUT_SPACING for other in chosen):
                chosen.append(timepoint)
        return tuple(sorted(chosen))
    finally:
        cap.release()


def split_v8_results(video_id: str, query: str, response: dict) -> dict:
    """Return original JSON response with candidate spans split at hard cuts.

    Re-score the resulting pieces with the same original V8 text encoder.
    A hard cut is *not* semantic proof: pinecones may still match '꽃'.
    """
    raw_segments = response.get('segments') or []
    if not raw_segments:
        return response
    path = VIDEO_DIR / f'{video_id}.mp4'
    if not path.is_file():
        return response  # Let the original API continue handling missing streams.
    stat = path.stat()
    cuts = _find_cuts_cached(str(path), stat.st_mtime_ns, stat.st_size)

    image_model, text_model = get_models()
    vec, ts, duration = get_video_features(video_id, image_model)
    ts = np.asarray(ts, dtype=np.float64)
    vec = np.asarray(vec, dtype=np.float32)
    vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
    qvec = text_model.encode([query], convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
    score = vec @ np.asarray(qvec[0], dtype=np.float32)

    # Preserve original V8 candidate retrieval. Only split and re-evaluate each piece.
    pieces = []
    for segment in raw_segments:
        a, b = float(segment['start']), float(segment['end'])
        boundaries = [a] + [c for c in cuts if a + MIN_PIECE_LENGTH < c < b - MIN_PIECE_LENGTH] + [b]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right - left < MIN_PIECE_LENGTH:
                continue
            idx = np.flatnonzero((ts >= left) & (ts < right))
            if idx.size == 0:
                # 1s original V8 features cannot reliably assess sub-second pieces.
                continue
            peak = float(score[idx].max())
            mean = float(score[idx].mean())
            if peak < MIN_SCENE_PEAK:
                continue
            pieces.append({
                'start': round(left, 2), 'end': round(right, 2),
                'duration': round(right - left, 2),
                'peak_score': round(peak, 4), 'mean_score': round(mean, 4),
                'frame_count': int(idx.size),
            })

    # Deduplicate boundaries when V8 candidates overlap; keep highest score.
    pieces.sort(key=lambda item: (-item['peak_score'], item['start']))
    unique = []
    for p in pieces:
        if any(abs(p['start'] - old['start']) < 0.15 and abs(p['end'] - old['end']) < 0.15 for old in unique):
            continue
        unique.append(p)
    results = unique[:12]
    for i, result in enumerate(results, 1):
        result['rank'] = i
    print(f'[V8 scene cut] query={query!r} raw={len(raw_segments)} cuts={len(cuts)} final={len(results)}', flush=True)
    return {
        **response,
        'search_model': str(response.get('search_model', 'V8')) + '+scene-cut',
        'segments': results,
        'total_results': len(results),
        'matched': bool(results),
        'message': ('관련 장면 후보를 찾았습니다. 장면 전환으로 구간을 분리했습니다.'
                    if results else '검증을 통과한 구간이 없습니다. 실제 장면이 누락될 수도 있습니다.'),
    }
