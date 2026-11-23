"""Rewind AI V8: CSV manual review API."""
import csv
import io
import os
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend.database import get_video

router = APIRouter(prefix="/api/review", tags=["V8 CSV review"])
ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "evaluation" / "relevance_results.csv"
# Use the actual ID printed by evaluate_relevance.py (update this if you evaluate another video).
VIDEO_ID = "12a55eb761ba4307b0261dd638edba6e"
LOCK = threading.Lock()


class LabelRequest(BaseModel):
    index: int = Field(ge=0)
    decision: str  # "present", "absent", "hold"
    notes: str = Field(default="", max_length=2000)


def read_csv():
    if not CSV_PATH.is_file():
        raise HTTPException(404, f"CSV 파일이 없습니다: {CSV_PATH}")
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)
    if "query" not in fields:
        raise HTTPException(400, "CSV에 query 열이 없습니다.")
    for field in ("verified_present", "review_status", "notes"):
        if field not in fields:
            fields.append(field)
    for row in rows:
        for field in fields:
            row.setdefault(field, "")
        # Support labels already filled in a previous session.
        if not row["review_status"] and row["verified_present"] in ("0", "1"):
            row["review_status"] = "present" if row["verified_present"] == "1" else "absent"
    return fields, rows


def save_csv(fields, rows):
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = CSV_PATH.with_name(CSV_PATH.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, CSV_PATH)
    finally:
        if temp.exists():
            temp.unlink()


@router.get("")
def get_review_items():
    _, rows = read_csv()
    video = get_video(VIDEO_ID)
    if not video or video.get("status") != "completed":
        raise HTTPException(404, "설정한 VIDEO_ID의 분석 완료 영상을 찾지 못했습니다.")
    items = [{"index": i, **row} for i, row in enumerate(rows)]
    return {"video_id": VIDEO_ID, "video_name": video.get("original_name", ""),
            "total": len(items), "items": items}


@router.post("/label")
def label_review_item(payload: LabelRequest):
    if payload.decision not in ("present", "absent", "hold"):
        raise HTTPException(422, "decision은 present, absent, hold 중 하나여야 합니다.")
    with LOCK:
        fields, rows = read_csv()
        if payload.index >= len(rows):
            raise HTTPException(404, "해당 검색어 번호가 없습니다.")
        row = rows[payload.index]
        row["review_status"] = payload.decision
        row["verified_present"] = {"present": "1", "absent": "0", "hold": ""}[payload.decision]
        row["notes"] = payload.notes
        save_csv(fields, rows)
    return {"ok": True, "index": payload.index,
            "review_status": row["review_status"], "verified_present": row["verified_present"]}


@router.get("/download")
def download_review_csv():
    # Generate response in-memory so that a browser download cannot see a partial write.
    with LOCK:
        fields, rows = read_csv()
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        data = ("\ufeff" + stream.getvalue()).encode("utf-8")
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="relevance_results_reviewed.csv"'},
    )
