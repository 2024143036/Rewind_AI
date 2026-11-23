
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

MODEL_NAME = "openai/clip-vit-base-patch32"
ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "data" / "raw_videos" / "test_video.mp4"

def load_frames():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise FileNotFoundError(f"테스트 영상이 없습니다: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if fps <= 0 or count <= 0:
        cap.release()
        raise RuntimeError("FPS 정보를 읽을 수 없습니다")
    duration = count / fps
    folder = ROOT / "data" / "legacy_frames"
    folder.mkdir(parents=True,exist_ok=True)
    paths, timestamps = [], []
    t = 0.0
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            path = folder / f"frame_{round(t*1000):08d}.jpg"
            if not path.exists(): cv2.imwrite(str(path),frame)
            paths.append(path)
            timestamps.append(t)
        t += 1.0
    cap.release()
    return paths, np.asarray(timestamps,dtype=np.float32)

def prepare_features(paths, timestamps, model, processor):
    cache=ROOT/'data/features/legacy_clip.npz'
    if cache.is_file():
        with np.load(cache) as c:
            if len(c['vectors'])==len(paths):return torch.tensor(c['vectors'])
    result=[]
    for i in range(0,len(paths),8):
        batch=[Image.open(p).convert('RGB') for p in paths[i:i+8]]
        inputs=processor(images=batch,return_tensors='pt',padding=True)
        with torch.inference_mode():
            feats=model.get_image_features(**inputs)
            if not isinstance(feats,torch.Tensor): feats=feats.pooler_output
            feats=feats/feats.norm(dim=-1,keepdim=True).clamp(min=1e-12)
        result.append(feats.cpu())
        for im in batch: im.close()
    vectors=torch.cat(result)
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,vectors=vectors.numpy())
    return vectors
