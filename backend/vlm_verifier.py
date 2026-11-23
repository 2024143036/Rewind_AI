"""Rewind AI2: CLIP candidates -> Ollama visual verification -> merged scenes.

Drop-in replacement for project-root vlm_verifier.py.
No changes to upload, delete, indexing, search routes, or V8 model.
"""
import base64
import json
import os
import re
import urllib.error
import urllib.request

import cv2
import numpy as np

from backend.video_service import VIDEO_DIR

MODEL_NAME = os.getenv("REWIND_VLM_MODEL", "qwen2.5vl:3b")
OLLAMA_CHAT_URL = os.getenv("REWIND_OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
CONTEXT_SECONDS = 3.0
SAMPLE_SECONDS = 1.0   # VLM confirmation cadence; CLIP indexing remains 0.2s
FRAMES_PER_CALL = 4
MAX_CANDIDATES = 12
MAX_FRAMES_PER_CANDIDATE = 35
MAX_TOTAL_FRAMES = 100
MIN_POSITIVE_SAMPLES = 2   # a one-frame hallucination is not a scene
# Adjacent frames must be from approximately the same shot to bridge one false.
MAX_ONE_FRAME_GAP = 1


def _read_samples(path, seconds):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("검증할 영상 파일을 열 수 없습니다.")
    result = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total < 1:
            raise RuntimeError("영상 FPS 또는 프레임 수를 확인하지 못했습니다.")
        for t in seconds:
            frame_no = min(total - 1, max(0, int(round(float(t) * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            ratio = min(1.0, 448.0 / max(h, w))
            if ratio < 1:
                frame = cv2.resize(frame, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                result.append((float(t), base64.b64encode(jpg.tobytes()).decode("ascii")))
    finally:
        cap.release()
    return result


def _parse_verdicts(reply, count):
    text = reply.strip()
    candidates = [text]
    found = re.search(r"\{[\s\S]*\}", text)
    if found:
        candidates.append(found.group(0))
    for item in candidates:
        try:
            obj = json.loads(item)
        except (ValueError, TypeError):
            continue
        values = obj.get("matches") if isinstance(obj, dict) else obj
        if isinstance(values, list) and len(values) == count and all(type(v) is bool for v in values):
            return values
    raise ValueError(f"판정 개수 불일치: 이미지 {count}장, 응답={text[:160]}")


def _ask_ollama(query, items, strict=False):
    if not items:
        return []
    if strict:
        instruction = (
            "사진의 주요 물체를 먼저 관찰하고, 사용자 검색어가 지정한 실제 대상이 "
            "분명히 보이는 경우만 true로 답하세요. 색, 모양, 배경의 유사성은 근거가 아닙니다. "
            "비슷하게 보이는 다른 물체를 검색 대상으로 착각하지 마세요. 불확실하면 false로 답하세요. "
        )
    else:
        instruction = (
            "각 이미지를 독립적으로 판단하세요. 검색어에 해당하는 대상이나 동작이 실제로 "
            "명확하게 보일 때만 true로 답하세요. 비슷한 배경이나 색만으로 판단하지 마세요. "
            "불확실하면 false로 답하세요. "
        )
    prompt = (
        instruction + "사용자 검색어: " + repr(query) + ". "
        + f"이미지는 {len(items)}장입니다. 정확히 {len(items)}개의 true/false를 배열로 내세요. "
        '다른 텍스트 없이 JSON만 반환: {"matches":[true,false]}'
    )
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 256, "num_ctx": 8192},
        "messages": [{"role": "user", "content": prompt, "images": [x[1] for x in items]}],
    }
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=420) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        reason = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {reason[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama 서버 연결 오류: {exc.reason}") from exc
    reply = (data.get("message") or {}).get("content", "")
    try:
        return _parse_verdicts(reply, len(items))
    except ValueError as exc:
        # Invalid output is not a yes. Try individually only for multi-image batches.
        print(f"[VLM 형식 오류] {exc}", flush=True)
        if len(items) > 1:
            return [bool(_ask_ollama(query, [item], strict=strict)[0]) for item in items]
        return [False]


def _visual_cut(left, right):
    """Detect obvious shot changes, not object appearance; conservative heuristic."""
    x = cv2.imdecode(np.frombuffer(base64.b64decode(left[1]), np.uint8), cv2.IMREAD_COLOR)
    y = cv2.imdecode(np.frombuffer(base64.b64decode(right[1]), np.uint8), cv2.IMREAD_COLOR)
    if x is None or y is None:
        return False
    x = cv2.resize(x, (96, 54))
    y = cv2.resize(y, (96, 54))
    hx = cv2.calcHist([cv2.cvtColor(x, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 24], [0, 180, 0, 256])
    hy = cv2.calcHist([cv2.cvtColor(y, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(hx, hx)
    cv2.normalize(hy, hy)
    corr = float(cv2.compareHist(hx, hy, cv2.HISTCMP_CORREL))
    difference = float(np.abs(x.astype(np.float32) - y.astype(np.float32)).mean() / 255.0)
    return corr < 0.48 and difference > 0.20


def _confirmed_groups(frames, verdicts):
    """Bridge one uncertain sample only between two positives in the same shot."""
    keep = list(verdicts)
    for i in range(1, len(keep) - 1):
        if (not keep[i] and verdicts[i - 1] and verdicts[i + 1]
            and frames[i+1][0] - frames[i-1][0] <= 2.25 * SAMPLE_SECONDS
            and not _visual_cut(frames[i-1], frames[i])
            and not _visual_cut(frames[i], frames[i+1])):
            keep[i] = True
    groups = []
    group = []
    for i, flag in enumerate(keep):
        if flag:
            if group and (frames[i][0] - frames[group[-1]][0] > 1.35 * SAMPLE_SECONDS
                          or _visual_cut(frames[group[-1]], frames[i])):
                groups.append(group)
                group = []
            group.append(i)
        elif group:
            groups.append(group)
            group = []
    if group:
        groups.append(group)
    return [g for g in groups if sum(bool(verdicts[i]) for i in g) >= MIN_POSITIVE_SAMPLES]


def _combine_overlaps(segments):
    if not segments:
        return []
    merged = [dict(s) for s in sorted(segments, key=lambda v: (v["start"], v["end"]))[:1]]
    for item in sorted(segments, key=lambda v: (v["start"], v["end"]))[1:]:
        last = merged[-1]
        # Merge only overlapping confirmations, not nearby unrelated scenes.
        if item["start"] <= last["end"]:
            last["end"] = max(last["end"], item["end"])
            last["duration"] = round(last["end"] - last["start"], 2)
            last["verified_frames"] += item["verified_frames"]
            last["checked_frames"] += item["checked_frames"]
            last["peak_score"] = max(last.get("peak_score", 0), item.get("peak_score", 0))
        else:
            merged.append(dict(item))
    return merged


def verify_search(video_id: str, query: str, base: dict) -> dict:
    if os.getenv("REWIND_VLM_ENABLED", "1").strip() == "0":
        return base
    candidates = (base.get("segments") or [])[:MAX_CANDIDATES]
    if not candidates:
        return {**base, "verification": {"enabled": True, "checked_frames": 0}}
    path = VIDEO_DIR / f"{video_id}.mp4"
    if not path.is_file():
        raise FileNotFoundError(f"원본 영상이 없습니다: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        fps, frame_count = float(cap.get(cv2.CAP_PROP_FPS)), float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if fps <= 0 or frame_count <= 0:
        raise RuntimeError("영상 길이를 확인하지 못했습니다.")
    duration = frame_count / fps
    accepted, checked = [], 0
    # Deduplicate overlapping CLIP candidates by the sampled time, to avoid repeated VLM calls.
    verdict_cache = {}
    frame_cache = {}
    for index, segment in enumerate(candidates, 1):
        if checked >= MAX_TOTAL_FRAMES:
            break
        start = max(0., float(segment["start"]) - CONTEXT_SECONDS)
        end = min(duration, float(segment["end"]) + CONTEXT_SECONDS)
        if end <= start:
            continue
        times = np.arange(start + min(.5, (end - start)/2), end, SAMPLE_SECONDS, dtype=float)
        times = times[:MAX_FRAMES_PER_CANDIDATE]
        if len(times) == 0:
            times = np.asarray([(start+end)/2])
        frames = _read_samples(path, times)
        if not frames:
            continue
        # Cache only exact repeat timestamps, safe independent of candidate rank.
        new = [f for f in frames if round(f[0], 3) not in verdict_cache]
        for offset in range(0, len(new), FRAMES_PER_CALL):
            batch = new[offset:offset + FRAMES_PER_CALL]
            if checked + len(batch) > MAX_TOTAL_FRAMES:
                break
            labels = _ask_ollama(query, batch)
            for item, label in zip(batch, labels):
                key = round(item[0], 3)
                verdict_cache[key] = label
                frame_cache[key] = item
            checked += len(batch)
        valid = [f for f in frames if round(f[0], 3) in verdict_cache]
        verdicts = [verdict_cache[round(f[0], 3)] for f in valid]
        if not valid:
            continue
        print(f"[VLM] {query!r} 후보 {index}: {start:.1f}~{end:.1f}s "
              f"검증={len(valid)}, true={sum(verdicts)}", flush=True)
        for group in _confirmed_groups(valid, verdicts):
            # Second visual-language check on the midpoint image to reject false positives.
            central = valid[group[len(group)//2]]
            confirmation = _ask_ollama(query, [central], strict=True)[0]
            if not confirmation:
                print(f"[VLM 재검증 제외] {central[0]:.1f}s", flush=True)
                continue
            positive = sum(verdicts[i] for i in group)
            left = max(start, valid[group[0]][0] - SAMPLE_SECONDS*.5)
            right = min(end, valid[group[-1]][0] + SAMPLE_SECONDS*.5)
            if right - left < .3:
                continue
            accepted.append({
                **segment,
                "start": round(left, 2), "end": round(right, 2),
                "duration": round(right - left, 2),
                "verification_status": "vlm_confirmed_twice",
                "checked_by": MODEL_NAME,
                "verified_frames": positive,
                "checked_frames": len(group),
            })
    accepted = _combine_overlaps(accepted)
    # A CLIP peak alone must not rank an unrelated brief candidate first.
    accepted.sort(key=lambda s: (s["verified_frames"],
                                 s["verified_frames"] / max(1, s["checked_frames"]),
                                 s["duration"], s.get("peak_score", 0)), reverse=True)
    for i, seg in enumerate(accepted, 1):
        seg["rank"] = i
    print(f"[VLM] {query!r} CLIP 후보={len(candidates)}개, 재검증 통과 구간={len(accepted)}개", flush=True)
    return {
        **base,
        "search_model": str(base.get("search_model", "V8")) + "+ollama-vlm-confirmed",
        "matched": bool(accepted), "segments": accepted,
        "total_results": len(accepted),
        "message": ("2차 AI 검증을 통과한 장면 후보입니다. 재생하여 확인해주세요." if accepted
                    else "2차 AI 검증에서 확실한 장면을 찾지 못했습니다. 실제 장면도 누락될 수 있습니다."),
        "verification": {"enabled": True, "model": MODEL_NAME, "checked_frames": checked,
                         "accepted_count": len(accepted), "experimental": True},
    }
