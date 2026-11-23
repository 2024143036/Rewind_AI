"""V9 experimental multi-frame visual-language verification.

This is not a certified accident detector. The VLM analyzes a sparse montage
of a candidate segment and can miss short/occluded events.
"""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import re

import cv2
import numpy as np
import torch
from PIL import Image

from backend.video_service import VIDEO_DIR
from backend.relevance_service import search_with_relevance

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
# Dense temporal verification: 8 frames in each 2-second window (0.25 seconds).
FRAME_INTERVAL = 0.25
WINDOW_SECONDS = 2.0
# Expand around CLIP timestamps, without tying detection to any particular clip.
SEARCH_PADDING_SECONDS = 12.0
MAX_WINDOWS_PER_CANDIDATE = 13
MAX_TOTAL_WINDOWS = 22
MAX_CANDIDATES = 3
# All VLM executions are serialized to avoid concurrent GPU OOMs.
GPU_LOCK = Lock()


@lru_cache(maxsize=1)
def get_verifier():
    if not torch.cuda.is_available():
        raise RuntimeError("V9 검증에는 CUDA GPU가 필요합니다.")
    try:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Qwen2.5-VL 로딩 실패. pip install 'transformers>=4.51,<5' accelerate 를 확인하세요."
        ) from exc

    print("[V9] 영상 검증 모델 최초 로딩 (다운로드가 오래 걸릴 수 있음)...", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=128 * 28 * 28,
        max_pixels=384 * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    print("[V9] 영상 검증 모델 로딩 완료", flush=True)
    return processor, model


def video_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError("검증용 영상을 열 수 없습니다.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or count <= 0:
            raise RuntimeError("영상 길이를 확인하지 못했습니다.")
        return float(count / fps)
    finally:
        cap.release()


def sample_frames(video_path: Path, start: float, end: float):
    """Read frames in chronological order, approximately every 0.25 seconds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError("검증용 영상을 열 수 없습니다.")
    images = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise RuntimeError("영상 FPS 또는 프레임 수가 올바르지 않습니다.")
        limit = total / fps
        start = max(0.0, min(float(start), limit))
        end = max(start, min(float(end), limit))
        for second in np.arange(start, end, FRAME_INTERVAL):
            # Seeking by frame is relatively reliable for uploaded H.264 MP4s.
            frame_no = min(int(round(float(second) * fps)), total - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            scale = min(1.0, 640.0 / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            images.append(Image.fromarray(frame))
    finally:
        cap.release()
    if not images:
        raise RuntimeError("검증용 프레임을 추출하지 못했습니다.")
    return images


def build_windows(segment: dict, duration: float):
    """Nearby two-second windows; check closest to CLIP result first."""
    center = (float(segment["start"]) + float(segment["end"])) / 2.0
    left = max(0.0, float(segment["start"]) - SEARCH_PADDING_SECONDS)
    right = min(duration, float(segment["end"]) + SEARCH_PADDING_SECONDS)
    windows = []
    t = left
    while t < right - 0.1:
        e = min(t + WINDOW_SECONDS, right)
        windows.append((round(t, 3), round(e, 3)))
        t += WINDOW_SECONDS
    # Prioritize nearby frames, then widen outward. Bound GPU inference cost.
    windows.sort(key=lambda pair: abs((pair[0] + pair[1]) / 2 - center))
    return windows[:MAX_WINDOWS_PER_CANDIDATE]


def verify_candidate(query: str, frames: list[Image.Image]) -> dict:
    processor, model = get_verifier()
    prompt = (
        "You are checking whether a precise event appears in a short VIDEO sequence. "
        "The attached images are ordered chronologically, sampled from one continuous clip. "
        "User query (Korean): " + query + "\n"
        "Answer YES only if the specific objects AND actions/events required by the query "
        "are clearly visible in the images. Similar scenery alone does NOT count. "
        "For car accidents, a normal road or cars driving is NOT proof of a collision. "
        "For ski/snow scenes, snow alone is NOT proof that someone is skiing. "
        "If an event might occur BETWEEN sparse frames, do NOT guess. "
        "Answer NO if clearly absent, or UNCERTAIN if evidence is insufficient. "
        "Output exactly two lines: first line YES, NO, or UNCERTAIN; "
        "second line short Korean evidence."
    )
    contents = [{"type": "text", "text": prompt}]
    contents += [{"type": "image", "image": img} for img in frames]
    messages = [{"role": "user", "content": contents}]

    with GPU_LOCK:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=90, do_sample=False)
        generated = out[:, inputs["input_ids"].shape[1]:]
        answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        del inputs, out, generated
    first_line = answer.splitlines()[0].strip().upper() if answer else ""
    match = re.match(r"^(YES|NO|UNCERTAIN)\b", first_line)
    verdict = match.group(1) if match else "UNCERTAIN"
    evidence = " ".join(answer.splitlines()[1:]).strip() if "\n" in answer else answer
    return {"verdict": verdict, "evidence": evidence[:500], "checked_frames": len(frames)}


def search_with_event_verification(video_id: str, query: str) -> dict:
    """CLIP retrieval -> expanded, dense 2-second VLM verification windows."""
    base = search_with_relevance(video_id, query)
    if not base.get("segments"):
        return {
            **base,
            "search_model": "multilingual-clip+qwen2.5-vl-v9-dense",
            "verification": {
                "model": MODEL_ID, "checked": 0, "accepted": 0,
                "uncertain": 0, "details": [], "experimental": True,
                "note": "V8 threshold discarded all candidates before dense verification.",
            },
        }

    video_path = VIDEO_DIR / f"{video_id}.mp4"
    if not video_path.is_file():
        raise FileNotFoundError("분석된 영상이 없습니다.")
    duration = video_duration(video_path)

    approved = []
    details = []
    seen_windows = set()
    checked_count = 0

    for segment in base["segments"][:MAX_CANDIDATES]:
        for start, end in build_windows(segment, duration):
            if checked_count >= MAX_TOTAL_WINDOWS:
                break
            # Overlapping CLIP segments should not cause duplicate VLM passes.
            key = (start, end)
            if key in seen_windows:
                continue
            seen_windows.add(key)

            frames = sample_frames(video_path, start, end)
            result = verify_candidate(query, frames)
            checked_count += 1
            details.append({"start": start, "end": end, **result})
            print(
                f"[V9 dense] {query}: {start:.2f}~{end:.2f} "
                f"({len(frames)} frames) => {result['verdict']}", flush=True,
            )
            if result["verdict"] == "YES":
                approved.append({
                    **segment,
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "duration": round(end - start, 2),
                    "rank": len(approved) + 1,
                    "verification_status": "verified_by_vlm",
                    "verification_evidence": result["evidence"],
                    "verified_window": True,
                })
                # One verified two-second window per candidate is enough for
                # this prototype. Wider event boundaries need later refinement.
                break
        if checked_count >= MAX_TOTAL_WINDOWS:
            break

    uncertain = sum(item["verdict"] == "UNCERTAIN" for item in details)
    if approved:
        message = "추가 AI 검증에서 관련 구간이 확인되었습니다. 실제 장면을 재확인해주세요."
    elif uncertain:
        message = "일부 구간이 불확실합니다. 장면이 있어도 검증에서 누락될 수 있습니다."
    else:
        message = "검토한 후보 주변 구간에서 사건을 확인하지 못했습니다."

    return {
        **base,
        "search_model": "multilingual-clip+qwen2.5-vl-v9-dense",
        "matched": bool(approved),
        "message": message,
        "total_results": len(approved),
        "segments": approved,
        "verification": {
            "model": MODEL_ID,
            "checked": len(details),
            "accepted": len(approved),
            "uncertain": uncertain,
            "details": details,
            "frame_interval": FRAME_INTERVAL,
            "window_seconds": WINDOW_SECONDS,
            "padding_seconds": SEARCH_PADDING_SECONDS,
            "experimental": True,
        },
    }
