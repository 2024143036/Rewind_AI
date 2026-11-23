"""Rewind AI2 optional local VLM verification of existing V8 candidate spans.

Uses installed Ollama vision model; never changes video index, upload or deletion.
Does not hardcode object categories. Inference on CPU is expensive.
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

MODEL_NAME = os.getenv('REWIND_VLM_MODEL', 'qwen2.5vl:3b')
OLLAMA_CHAT_URL = os.getenv('REWIND_OLLAMA_URL', 'http://127.0.0.1:11434/api/chat')
# Cover scene edges and late CLIP starts, but only retain VLM-confirmed samples.
CONTEXT_SECONDS = 3.0
SAMPLE_SECONDS = 1.0
FRAMES_PER_CALL = 4
MAX_CANDIDATES = 12
MAX_FRAMES_PER_CANDIDATE = 35
MAX_TOTAL_FRAMES = 100
# A single confirmed frame is sufficient for a short object appearance.
MIN_POSITIVE_SAMPLES = 1


def _read_samples(path, seconds):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError('AI 검증을 위해 영상 파일을 열 수 없습니다.')
    result = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise RuntimeError('영상 FPS를 확인하지 못했습니다.')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for t in seconds:
            frame_no = min(total - 1, max(0, int(round(float(t) * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            ratio = min(1.0, 448.0 / max(height, width))
            if ratio < 1:
                frame = cv2.resize(frame, (int(width * ratio), int(height * ratio)), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                result.append((float(t), base64.b64encode(encoded.tobytes()).decode('ascii')))
    finally:
        cap.release()
    return result


def _parse_verdicts(reply, count):
    text = reply.strip()
    # Expect array of booleans. Never treat unparseable output as a YES.
    def convert(items):
        if not isinstance(items, list) or len(items) != count or not all(type(v) is bool for v in items):
            return None
        return items
    for candidate in (text, re.search(r'\{[\s\S]*\}', text).group(0) if re.search(r'\{[\s\S]*\}', text) else ''):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        result = convert(obj.get('matches')) if isinstance(obj, dict) else convert(obj)
        if result is not None:
            return result
    # Invalid response must be visible as error (not silently drop true hits).
    raise RuntimeError('VLM이 유효한 JSON 판정 결과를 반환하지 않았습니다: ' + text[:250])


def _ask_ollama(query, items):
    prompt = (
        '다음 이미지들은 한 동영상에서 시간 순서대로 추출한 서로 다른 프레임입니다. '
        '각 이미지에 사용자가 찾는 대상 또는 장면이 실제로 명확히 보이는지 독립적으로 판단하세요. '
        '비슷한 색, 배경, 자연환경 또는 연상되는 물체만으로 일치한다고 판단하면 안 됩니다. '
        '추측하지 말고 애매하거나 보이지 않으면 false로 답하세요. '
        '사용자 검색어: ' + repr(query) + '\n'
        f'입력 이미지는 {len(items)}장이고 순서대로 이미지 1부터 {len(items)}까지입니다. '
        '각 이미지마다 하나의 true/false를 배열로 내세요. '
        f'정확히 {len(items)}개의 부울 값으로 JSON만 출력: '
        '{"matches":[true,false,...]}'
    )
    payload = {
        'model': MODEL_NAME,
        'stream': False,
        'format': 'json',
        'options': {'temperature': 0, 'num_predict': 120},
        'messages': [{'role': 'user', 'content': prompt, 'images': [x[1] for x in items]}],
    }
    req = urllib.request.Request(OLLAMA_CHAT_URL, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=420) as resp:
            data = json.loads(resp.read().decode('utf-8'))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            'Ollama에 연결할 수 없습니다. Ollama 실행 여부와 "ollama pull qwen2.5vl:3b" 설치를 확인하세요. '
            f'({exc})'
        ) from exc
    reply = (data.get('message') or {}).get('content', '')
    return _parse_verdicts(reply, len(items))


def _verified_ranges(positive_times, lower, upper):
    """Connect nearby validated samples only, never bridge long negative spans."""
    if not positive_times:
        return []
    groups = [[positive_times[0]]]
    for t in positive_times[1:]:
        if t - groups[-1][-1] <= 1.35 * SAMPLE_SECONDS:
            groups[-1].append(t)
        else:
            groups.append([t])
    ranges = []
    for group in groups:
        if len(group) < MIN_POSITIVE_SAMPLES:
            continue
        start = max(lower, group[0] - SAMPLE_SECONDS * .5)
        end = min(upper, group[-1] + SAMPLE_SECONDS * .5)
        if end - start >= .3:
            ranges.append((start, end))
    return ranges


def _combine_overlaps(segments):
    if not segments:
        return []
    items = sorted(segments, key=lambda s: (s['start'], s['end']))
    merged = [dict(items[0])]
    for item in items[1:]:
        prev = merged[-1]
        if item['start'] <= prev['end'] + .26:
            prev['end'] = max(prev['end'], item['end'])
            prev['duration'] = round(prev['end'] - prev['start'], 2)
            prev['peak_score'] = max(prev.get('peak_score', 0), item.get('peak_score', 0))
            prev['frame_count'] = prev.get('frame_count', 0) + item.get('frame_count', 0)
        else:
            merged.append(dict(item))
    return merged


def verify_search(video_id: str, query: str, base: dict) -> dict:
    """V8 candidate retrieval -> local VLM per-frame verification -> temporal ranges."""
    if os.getenv('REWIND_VLM_ENABLED', '1').strip() == '0':
        return base
    candidates = (base.get('segments') or [])[:MAX_CANDIDATES]
    if not candidates:
        return {**base, 'verification': {'enabled': True, 'model': MODEL_NAME, 'checked_frames': 0,
                 'note': 'CLIP 검색 후보가 0개여서 검증할 장면이 없습니다.'}}
    path = VIDEO_DIR / f'{video_id}.mp4'
    if not path.is_file():
        raise FileNotFoundError('VLM 검증에 필요한 원본 영상이 없습니다: ' + str(path))
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if fps <= 0 or count <= 0:
        raise RuntimeError('영상 길이를 확인하지 못했습니다.')
    duration = float(count / fps)
    accepted = []
    checked = 0
    for index, segment in enumerate(candidates, 1):
        if checked >= MAX_TOTAL_FRAMES:
            break
        a = max(0, float(segment['start']) - CONTEXT_SECONDS)
        b = min(duration, float(segment['end']) + CONTEXT_SECONDS)
        if b <= a:
            continue
        times = np.arange(a + min(.5, (b-a)/2), b, SAMPLE_SECONDS, dtype=float)
        if len(times) == 0:
            times = np.array([(a+b)/2])
        if len(times) > MAX_FRAMES_PER_CANDIDATE:
            # Long candidates are sampled, not falsely represented as fully checked.
            times = times[:MAX_FRAMES_PER_CANDIDATE]
        remaining = MAX_TOTAL_FRAMES - checked
        times = times[:remaining]
        frames = _read_samples(path, times)
        if not frames:
            raise RuntimeError('VLM 이미지 프레임을 추출할 수 없습니다.')
        verdicts = []
        for i in range(0, len(frames), FRAMES_PER_CALL):
            batch = frames[i:i + FRAMES_PER_CALL]
            labels = _ask_ollama(query, batch)
            verdicts.extend(labels)
            checked += len(batch)
        good = [t for (t, _), ok in zip(frames, verdicts) if ok]
        print(f'[VLM] {query!r} 후보 {index}: {a:.1f}~{b:.1f}s, '
              f'검증 {len(frames)}장, 일치 {len(good)}장', flush=True)
        for start, end in _verified_ranges(good, a, b):
            accepted.append({
                **segment, 'start': round(start, 2), 'end': round(end, 2),
                'duration': round(end-start, 2), 'verification_status': 'vlm_confirmed',
                'checked_by': MODEL_NAME,
            })
    accepted = _combine_overlaps(accepted)
    accepted.sort(key=lambda s: (s['peak_score'], s['duration']), reverse=True)
    for rank, segment in enumerate(accepted, 1):
        segment['rank'] = rank
    print(f'[VLM] 검색어 {query!r}: CLIP후보 {len(candidates)}개 -> 확인구간 {len(accepted)}개', flush=True)
    return {
        **base,
        'search_model': str(base.get('search_model', 'V8')) + '+ollama-vlm',
        'matched': bool(accepted), 'segments': accepted, 'total_results': len(accepted),
        'message': ('VLM이 확인한 장면입니다. 실제 영상을 재확인해주세요.' if accepted
                    else 'VLM이 확인한 장면이 없습니다. 실제 장면도 누락될 수 있습니다.'),
        'verification': {'enabled': True, 'model': MODEL_NAME, 'checked_frames': checked,
                         'candidate_count': len(candidates), 'accepted_count': len(accepted),
                         'experimental': True},
    }
