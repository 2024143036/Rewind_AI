# REWIND_AI2_02_INDEX_PATCH

from pathlib import Path
import shutil
import cv2
import numpy as np
from backend.database import get_video,update_video
ROOT=Path(__file__).resolve().parent.parent
UPLOAD_DIR=ROOT/'data/uploads'
VIDEO_DIR=ROOT/'data/videos'
for folder in (UPLOAD_DIR,VIDEO_DIR):folder.mkdir(parents=True,exist_ok=True)

def process_video(video_id):
    source=UPLOAD_DIR/f'{video_id}.mp4'
    target=VIDEO_DIR/f'{video_id}.mp4'
    try:
        update_video(video_id,status='processing')
        if not source.exists():raise FileNotFoundError(source)
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened():raise RuntimeError('업로드한 영상을 열 수 없습니다')
        fps=cap.get(cv2.CAP_PROP_FPS); count=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        if fps<=0 or count<=0:raise RuntimeError('영상 FPS를 읽을 수 없습니다')
        duration=count/fps
        if duration>305:raise ValueError('5분 이하 영상만 지원합니다')
        shutil.move(str(source),str(target))
        # Analyze image embeddings at 0.2s; mark completed only afterwards.
        from backend.multilingual_service import get_models, get_video_features
        image_model, _ = get_models()
        _, timestamps, _ = get_video_features(video_id, image_model)
        update_video(video_id, status='completed', duration=duration,
                     frame_count=len(timestamps), error_message='')
        print(f'[0.2초] 업로드 영상 분석 완료: {len(timestamps)}장', flush=True)
    except Exception as e:
        update_video(video_id,status='failed',error_message=str(e))
        print('[영상 분석 실패]',str(e),flush=True)

def detect_segments(timestamps,scores,duration,top_k=5):
    ts=np.asarray(timestamps,dtype=float); vals=np.asarray(scores,dtype=float)
    if len(ts)==0 or len(ts)!=len(vals):return []
    order=np.argsort(ts); ts=ts[order];vals=vals[order]
    # V3 원본 소스가 남아 있지 않아 구현한 대체 구간 묶기 알고리즘
    cutoff=max(float(np.quantile(vals,0.80)),float(vals.mean()+0.25*vals.std()))
    active=np.flatnonzero(vals>=cutoff)
    if len(active)==0:return []
    chunks=[];current=[int(active[0])]
    step=float(np.median(np.diff(ts))) if len(ts)>1 else 1.0
    for idx in active[1:]:
        idx=int(idx)
        if ts[idx]-ts[current[-1]] <= max(1.5*step,1.2):current.append(idx)
        else:chunks.append(current);current=[idx]
    chunks.append(current)
    results=[]
    for group in chunks:
        start=float(ts[group[0]]);end=min(float(duration),float(ts[group[-1]]+max(step,1.0)))
        if end<=start:end=start+0.1
        results.append({'start':start,'end':end,'peak_score':float(vals[group].max()),
                        'mean_score':float(vals[group].mean()),'frame_count':len(group)})
    results.sort(key=lambda x:x['peak_score'],reverse=True)
    return results[:top_k]

def search_uploaded_video(video_id,query):
    from backend.multilingual_service import search_multilingual
    return search_multilingual(video_id,query)
