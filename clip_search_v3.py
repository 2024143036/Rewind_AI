
import numpy as np
import torch
from backend.video_service import detect_segments

def calculate_similarities(query, model, processor, vectors):
    inputs=processor(text=[query],return_tensors='pt',padding=True,truncation=True)
    with torch.inference_mode():
        features=model.get_text_features(**inputs)
        if not isinstance(features,torch.Tensor):features=features.pooler_output
        features=features/features.norm(dim=-1,keepdim=True).clamp(min=1e-12)
    if isinstance(vectors,torch.Tensor):
        vectors=vectors.cpu().numpy()
    return np.asarray(vectors,dtype=np.float32)@features.cpu().numpy()[0]
