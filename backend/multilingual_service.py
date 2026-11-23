# REWIND_AI2_02_INDEX_PATCH

from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer

from backend.video_service import VIDEO_DIR
from backend.database import get_video

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_DIR = BASE_DIR / "data" / "features"

IMAGE_MODEL_NAME = "sentence-transformers/clip-ViT-B-32"
TEXT_MODEL_NAME = (
    "sentence-transformers/"
    "clip-ViT-B-32-multilingual-v1"
)

BATCH_SIZE = 8
FRAME_INTERVAL = 0.2
# 동일 영상에 동시에 특징 파일을 생성하지 않도록 보호
feature_lock = Lock()


# ==========================================
# 1. 모델 불러오기
# ==========================================

@lru_cache(maxsize=1)
def get_models():
    print("[V7] 다국어 CLIP 모델 로딩 중...", flush=True)

    image_model = SentenceTransformer(
        IMAGE_MODEL_NAME,
        device="cpu",
    )

    text_model = SentenceTransformer(
        TEXT_MODEL_NAME,
        device="cpu",
    )

    print("[V7] 모델 로딩 완료", flush=True)

    return image_model, text_model


# ==========================================
# 2. 영상 프레임 임베딩
# ==========================================

def encode_video(video_path, image_model):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("영상을 열 수 없습니다.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps <= 0 or count <= 0:
        cap.release()
        raise RuntimeError("영상 정보를 읽을 수 없습니다.")

    duration = count / fps

    if duration > 305:
        cap.release()
        raise ValueError("현재는 5분 이하 영상만 지원합니다.")

    timestamps = []
    vectors = []
    batch_images = []

    def encode_batch():
        if not batch_images:
            return

        features = image_model.encode(
            batch_images,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        vectors.append(
            np.asarray(features, dtype=np.float32)
        )

        batch_images.clear()

    try:
        timestamp = 0.0

        while timestamp < duration:
            frame_number = min(
                round(timestamp * fps),
                int(count) - 1,
            )

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number,
            )

            ok, frame = cap.read()

            if ok:
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                batch_images.append(
                    Image.fromarray(frame)
                )

                timestamps.append(timestamp)

                if len(batch_images) >= BATCH_SIZE:
                    encode_batch()

            timestamp += FRAME_INTERVAL

        encode_batch()

    finally:
        cap.release()

    if not vectors:
        raise RuntimeError("분석된 프레임이 없습니다.")

    return (
        np.concatenate(vectors, axis=0),
        np.asarray(timestamps, dtype=np.float32),
        float(duration),
    )


# ==========================================
# 3. 영상별 특징 벡터 캐시
# ==========================================

def get_video_features(video_id, image_model):
    feature_path = (
        FEATURE_DIR / f"{video_id}_multilingual.npz"
    )

    with feature_lock:
        if feature_path.exists():
            with np.load(feature_path) as saved:
                saved_model = str(
                    saved["image_model"].item()
                )

                if (saved_model == IMAGE_MODEL_NAME
                    and len(saved["timestamps"]) > 1
                    and abs(float(np.median(np.diff(saved["timestamps"]))) - FRAME_INTERVAL) < 0.04
                ):
                    print(
                        "[V7] 저장된 다국어 특징 사용",
                        flush=True,
                    )

                    return (
                        saved["vectors"].copy(),
                        saved["timestamps"].copy(),
                        float(saved["duration"].item()),
                    )

        if feature_path.exists():
            print(f"[0.2초] 기존 1초 캐시 재생성: {video_id}", flush=True)

        video_path = VIDEO_DIR / f"{video_id}.mp4"

        if not video_path.is_file():
            raise FileNotFoundError(
                "분석할 영상 파일이 없습니다."
            )

        print(
            "[V7] 새 영상 임베딩 생성 시작",
            flush=True,
        )

        vectors, timestamps, duration = encode_video(
            video_path, image_model
        )

        FEATURE_DIR.mkdir(
            parents=True, exist_ok=True
        )

        temp_path = feature_path.with_suffix(".tmp")

        with temp_path.open("wb") as file:
            np.savez_compressed(
                file,
                vectors=vectors,
                timestamps=timestamps,
                duration=np.array(duration),
                image_model=np.array(
                    IMAGE_MODEL_NAME
                ),
            )

        temp_path.replace(feature_path)

        print(
            f"[V7] 분석 완료: {len(timestamps)}장",
            flush=True,
        )

        return vectors, timestamps, duration


# ==========================================
# 4. 한국어 자연어 검색
# ==========================================

def search_multilingual(video_id, query):
    video = get_video(video_id)

    if video is None:
        raise FileNotFoundError(
            "영상 ID를 찾을 수 없습니다."
        )

    if video["status"] != "completed":
        raise ValueError(
            "영상 분석이 완료되지 않았습니다."
        )

    image_model, text_model = get_models()

    vectors, timestamps, duration = (
        get_video_features(
            video_id, image_model
        )
    )

    text_vectors = text_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    text_vector = np.asarray(
        text_vectors[0],
        dtype=np.float32,
    )

    if vectors.shape[1] != text_vector.shape[0]:
        raise RuntimeError(
            "이미지와 문장 임베딩 차원이 다릅니다."
        )

    scores = vectors @ text_vector

    # 기존 V3 구간 추정 알고리즘 재사용
    from backend.video_service import detect_segments

    segments = detect_segments(
        timestamps,
        scores,
        duration,
    )

    results = []

    for rank, segment in enumerate(segments, 1):
        start = float(segment["start"])
        end = float(segment["end"])

        results.append({
            "rank": rank,
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "peak_score": round(
                float(segment["peak_score"]), 4
            ),
            "mean_score": round(
                float(segment["mean_score"]), 4
            ),
            "frame_count": int(
                segment["frame_count"]
            ),
        })

    return results
