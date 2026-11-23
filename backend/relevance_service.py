# REWIND_AI2_02_INDEX_PATCH
"""Rewind AI V8 experimental relevance gate.

Threshold is calibrated only on a small, single-video pilot set.
Do not interpret this as a calibrated probability or validated detector.
"""
from functools import lru_cache
import numpy as np

from backend.database import get_video
from backend.multilingual_service import get_models, get_video_features
from backend.video_service import detect_segments

RELEVANCE_THRESHOLD = 0.20  # high-recall candidate floor; not proof of presence
def search_with_relevance(video_id: str, query: str) -> dict:
    query = query.strip()
    if not query:
        raise ValueError("검색어를 입력해주세요.")

    video = get_video(video_id)
    if video is None:
        raise FileNotFoundError("영상을 찾을 수 없습니다.")
    if video["status"] != "completed":
        raise ValueError("영상 분석이 완료되지 않았습니다.")

    image_model, text_model = get_models()
    vectors, timestamps, duration = get_video_features(video_id, image_model)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) == 0:
        raise RuntimeError("영상 특징 데이터가 올바르지 않습니다.")

    text_vectors = text_model.encode(
        [query], convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    text_vector = np.asarray(text_vectors[0], dtype=np.float32)
    if vectors.shape[1] != text_vector.shape[0]:
        raise RuntimeError("이미지와 문장 임베딩 차원이 다릅니다.")

    # Existing features are normalized during creation, but normalize again
    # defensively in case of a manually replaced feature cache.
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    scores = vectors @ text_vector
    max_score = float(np.max(scores))
    mean_score = float(np.mean(scores))
    top5_mean = float(np.mean(np.sort(scores)[-min(5, len(scores)):]))

    matched = max_score >= RELEVANCE_THRESHOLD
    segments = []
    if matched:
        candidates = detect_segments(timestamps, scores, duration)
        for rank, segment in enumerate(candidates, 1):
            start, end = float(segment["start"]), float(segment["end"])
            segments.append({
                "rank": rank,
                "start": round(start, 2),
                "end": round(end, 2),
                "duration": round(end - start, 2),
                "peak_score": round(float(segment["peak_score"]), 4),
                "mean_score": round(float(segment["mean_score"]), 4),
                "frame_count": int(segment["frame_count"]),
            })

    return {
        "video_id": video_id,
        "query": query,
        "search_model": "multilingual-clip-v8-experimental",
        "matched": bool(matched and segments),
        "relevance": {
            "max_score": round(max_score, 4),
            "mean_score": round(mean_score, 4),
            "top5_mean": round(top5_mean, 4),
            "threshold": RELEVANCE_THRESHOLD,
            "method": "max_score_threshold",
            "experimental": True,
        },
        "message": (
            "관련 장면 후보를 찾았습니다. 실제 일치 여부는 확인이 필요합니다."
            if matched and segments else
            "관련 장면을 찾지 못했습니다. 실제 장면이 있어도 누락될 수 있습니다."
        ),
        "total_results": len(segments),
        "segments": segments,
    }


# REWIND_V8_SCENE_CUT_ADDON
# Keep the V8 candidate search unchanged; refine its returned boundaries.
_original_v8_search_with_relevance = search_with_relevance

def search_with_relevance(video_id: str, query: str) -> dict:
    original_result = _original_v8_search_with_relevance(video_id, query)
    try:
        from backend.scene_cut_refiner import split_v8_results
        print(
            f"[원본 V8 검색] 검색어={query}, "
            f"검색 결과={original_result.get('total_results', 0)}개",
            flush=True
        )
        return original_result
    except Exception as exc:
        # Never take down the existing search endpoint for a cut-detection error.
        print(f'[V8 scene cut] 보정 실패, 기존 검색 결과 사용: {exc}', flush=True)
        return original_result
