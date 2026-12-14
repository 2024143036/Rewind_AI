"""Separate endpoint so original V8/V9 search routes remain untouched."""
import re
from fastapi import APIRouter, HTTPException, Query
from backend.database import get_video
from backend.video_service import VIDEO_DIR
from backend.scene_detection_service import detect_scenes

router = APIRouter(prefix="/api/videos", tags=["Scene detection"])

@router.get("/{video_id}/scene-detection")
def scene_detection(video_id: str,
                    mode: str = Query("center", pattern="^(center|full)$"),
                    threshold: float = Query(0.65, ge=0, le=2)):
    if re.fullmatch(r"[0-9a-f]{32}", video_id) is None:
        raise HTTPException(status_code=400, detail="영상 ID 형식이 올바르지 않습니다.")
    video = get_video(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="영상을 찾을 수 없습니다.")
    if video["status"] != "completed":
        raise HTTPException(status_code=409, detail="영상 분석이 완료되지 않았습니다.")
    path = VIDEO_DIR / f"{video_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="저장된 영상을 찾을 수 없습니다.")
    try:
        return detect_scenes(path, mode=mode, threshold=threshold)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
