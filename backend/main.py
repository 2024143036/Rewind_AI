from fastapi.middleware.cors import CORSMiddleware
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import CLIPModel, CLIPProcessor


# ==========================================
# 1. 프로젝트 경로 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

# 기존 V1 / V3 함수 재사용
from clip_search import (
    MODEL_NAME,
    load_frames,
    prepare_features,
)

from clip_search_v3 import (
    calculate_similarities,
    detect_segments,
)

VIDEO_PATH = (
    BASE_DIR / "data" / "raw_videos" / "test_video.mp4"
)


# ==========================================
# 2. FastAPI 설정
# ==========================================

app = FastAPI(
    title="Rewind AI API",
    description="자연어 기반 영상 장면 검색 API",
    version="0.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


# ==========================================
# 3. 요청 / 응답 데이터 구조
# ==========================================

class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="검색할 영상 장면의 자연어 설명",
        examples=["close up of orange flowers"],
    )


class SegmentResult(BaseModel):
    rank: int
    start: float
    end: float
    duration: float
    peak_score: float
    mean_score: float
    frame_count: int


class SearchResponse(BaseModel):
    query: str
    video_name: str
    video_url: str
    total_results: int
    segments: list[SegmentResult]


# ==========================================
# 4. 영상 정보 읽기
# ==========================================

def read_video_info():
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"영상 파일이 없습니다: {VIDEO_PATH}"
        )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("영상 파일을 열 수 없습니다.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0:
            raise RuntimeError(
                "영상 FPS를 확인할 수 없습니다."
            )

        return {
            "video_name": VIDEO_PATH.name,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration": round(frame_count / fps, 2),
        }
    finally:
        cap.release()


# ==========================================
# 5. CLIP 모델 및 영상 벡터 로딩
# ==========================================

@lru_cache(maxsize=1)
def get_ai_resources():
    print("CLIP AI 리소스 로딩 시작")

    # CPU 사용
    model = CLIPModel.from_pretrained(MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )
    model.eval()

    paths, timestamps = load_frames()

    vectors = prepare_features(
        paths,
        timestamps,
        model,
        processor,
    )

    _, duration = get_video_duration()

    print("CLIP AI 리소스 준비 완료")

    return {
        "model": model,
        "processor": processor,
        "paths": paths,
        "timestamps": timestamps,
        "vectors": vectors,
        "duration": duration,
    }


def get_video_duration():
    info = read_video_info()
    return info["fps"], info["duration"]


# ==========================================
# 6. 서버 기본 API
# ==========================================

@app.get("/")
def home():
    return {
        "service": "Rewind AI",
        "version": "0.4.0",
        "status": "running",
        "model": MODEL_NAME,
        "device": "cpu",
    }


@app.get("/video/info")
def video_info():
    try:
        info = read_video_info()
        info["video_url"] = "/video"
        return info

    except (FileNotFoundError, RuntimeError) as e:
        raise HTTPException(
            status_code=404,
            detail=str(e),
        )


# ==========================================
# 7. MP4 영상 제공 API
# ==========================================

@app.get("/video")
def get_video():
    if not VIDEO_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail="영상 파일이 없습니다.",
        )

    return FileResponse(
        path=VIDEO_PATH,
        media_type="video/mp4",
        filename=VIDEO_PATH.name,
        content_disposition_type="inline",
    )


# ==========================================
# 8. 자연어 영상 검색 API
# ==========================================

@app.post(
    "/search",
    response_model=SearchResponse,
)
def search(request: SearchRequest):

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="검색어를 입력해주세요.",
        )

    try:
        resources = get_ai_resources()

        with torch.inference_mode():
            scores = calculate_similarities(
                query,
                resources["model"],
                resources["processor"],
                resources["vectors"],
            )

        segments = detect_segments(
            resources["timestamps"],
            scores,
            resources["duration"],
        )

        results = []

        for rank, segment in enumerate(
            segments, start=1
        ):
            start = float(segment["start"])
            end = float(segment["end"])

            results.append(
                SegmentResult(
                    rank=rank,
                    start=round(start, 2),
                    end=round(end, 2),
                    duration=round(end - start, 2),
                    peak_score=round(
                        float(segment["peak_score"]), 4
                    ),
                    mean_score=round(
                        float(segment["mean_score"]), 4
                    ),
                    frame_count=int(
                        segment["frame_count"]
                    ),
                )
            )

        return SearchResponse(
            query=query,
            video_name=VIDEO_PATH.name,
            video_url="/video",
            total_results=len(results),
            segments=results,
        )

    except (FileNotFoundError, RuntimeError,
            ValueError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"영상 검색 실패: {e}",
        )

# ==========================================
# Rewind AI V6 - 영상 업로드 API
# ==========================================

import uuid

from fastapi import (
    UploadFile,
    File,
    BackgroundTasks,
)
from fastapi.responses import FileResponse

from backend.database import (
    add_video,
    get_video as db_get_video,
    list_videos as db_list_videos,
)

from backend.video_service import (
    UPLOAD_DIR,
    VIDEO_DIR,
    process_video,
    search_uploaded_video,
)


@app.post("/api/videos/upload", status_code=202)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    if Path(file.filename or "").suffix.lower() != ".mp4":
        raise HTTPException(
            status_code=400,
            detail="MP4 파일만 업로드할 수 있습니다."
        )

    video_id = uuid.uuid4().hex
    target = UPLOAD_DIR / f"{video_id}.mp4"

    # 테스트 환경: 최대 500MB
    max_size = 500 * 1024 * 1024
    total_size = 0

    try:
        with target.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total_size += len(chunk)

                if total_size > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail="500MB 이하 영상을 업로드해주세요."
                    )

                output.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="빈 파일입니다."
            )

        add_video(
            video_id,
            Path(file.filename).name
        )

        background_tasks.add_task(
            process_video,
            video_id
        )

        return {
            "video_id": video_id,
            "status": "pending",
            "message": "영상 업로드 완료. 분석을 시작합니다."
        }

    except Exception:
        target.unlink(missing_ok=True)
        raise

    finally:
        await file.close()


@app.get("/api/videos")
def get_video_list():
    return db_list_videos()


@app.get("/api/videos/{video_id}")
def get_video_detail(video_id: str):
    video = db_get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="영상을 찾을 수 없습니다."
        )

    return video


@app.get("/api/videos/{video_id}/stream")
def stream_uploaded_video(video_id: str):
    video = db_get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="영상을 찾을 수 없습니다."
        )

    if video["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail="아직 분석 중인 영상입니다."
        )

    video_path = VIDEO_DIR / f"{video_id}.mp4"

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="영상 파일이 없습니다."
        )

    return FileResponse(
        video_path,
        media_type="video/mp4",
        content_disposition_type="inline"
    )


@app.post("/api/videos/{video_id}/search")
def search_in_uploaded_video(
    video_id: str,
    request: SearchRequest
):
    video = db_get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="영상을 찾을 수 없습니다."
        )

    if video["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail="영상 분석이 완료되지 않았습니다."
        )

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="검색어를 입력해주세요."
        )

    try:
        segments = search_uploaded_video(
            video_id,
            query
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    return {
        "video_id": video_id,
        "video_name": video["original_name"],
        "video_url": f"/api/videos/{video_id}/stream",
        "query": query,
        "total_results": len(segments),
        "segments": segments,
    }

# ==========================================
# V7 - 다국어 영상 검색 API
# ==========================================

from backend.multilingual_service import (
    search_multilingual,
)


@app.post("/api/videos/{video_id}/search-ko")
def search_korean_video(
    video_id: str,
    request: SearchRequest,
):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="검색어를 입력해주세요.",
        )

    video = db_get_video(video_id)

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="영상을 찾을 수 없습니다.",
        )

    if video["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail="영상 분석이 완료되지 않았습니다.",
        )

    try:
        segments = search_multilingual(
            video_id,
            query,
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception as exc:
        print(f"[V7] 검색 오류: {exc}", flush=True)
        raise HTTPException(
            status_code=500,
            detail="다국어 영상 검색 중 오류가 발생했습니다.",
        )

    return {
        "video_id": video_id,
        "query": query,
        "search_model": "multilingual-clip",
        "total_results": len(segments),
        "segments": segments,
    }

# ==========================================
# V8 - 실험적 관련성 판별 한국어 검색 API
# 기존 /search-ko API는 그대로 유지
# ==========================================
from backend.relevance_service import search_with_relevance


@app.post("/api/videos/{video_id}/search-v8")
def search_korean_video_v8(video_id: str, request: SearchRequest):
    try:
        return search_with_relevance(video_id, request.query)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        print(f"[V8] 검색 오류: {exc}", flush=True)
        raise HTTPException(
            status_code=500,
            detail="V8 관련성 검색 중 오류가 발생했습니다.",
        )


# Rewind AI2: delete a selected, non-processing uploaded video.
@app.delete('/api/videos/{video_id}')
def delete_uploaded_video(video_id: str):
    from backend.database import delete_video_record
    from backend.multilingual_service import FEATURE_DIR

    video = db_get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail='삭제할 영상을 찾을 수 없습니다.')
    if video['status'] in ('pending', 'processing'):
        raise HTTPException(status_code=409, detail='분석 중인 영상은 삭제할 수 없습니다.')

    # IDs are generated with uuid4().hex by the upload endpoint.
    # Validate before using the ID to construct any file paths.
    import re
    if re.fullmatch(r'[0-9a-f]{32}', video_id) is None:
        raise HTTPException(status_code=400, detail='영상 ID 형식이 올바르지 않습니다.')

    paths = [UPLOAD_DIR / f'{video_id}.mp4', VIDEO_DIR / f'{video_id}.mp4']
    if FEATURE_DIR.is_dir():
        paths.extend(p for p in FEATURE_DIR.glob(f'{video_id}_*') if p.is_file())
    try:
        for path in paths:
            path.unlink(missing_ok=True)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f'영상 파일 삭제 실패: {exc}')

    delete_video_record(video_id)
    return {'deleted': True, 'video_id': video_id}


# REWIND_SCENE_DETECTION_WEB_ADDON
from backend.scene_detection_router import router as scene_detection_router
app.include_router(scene_detection_router)
