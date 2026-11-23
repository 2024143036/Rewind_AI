Rewind AI V8 - experimental relevance filtering

1. Copy relevance_service.py to rewind_ai/backend/relevance_service.py
2. REPLACE rewind_ai/backend/main.py with main_v8.py (rename to main.py first).
   Important: backup the original main.py. This replacement is based on the two files supplied in this conversation.
3. Do not change multilingual_service.py.
4. Start the backend from the rewind_ai root:
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
5. Swagger: http://127.0.0.1:8000/docs
   POST /api/videos/{video_id}/search-v8
   Example query: 바닷속에서 수영하는 돌고래

Frontend integration:
  Change POST URL from /api/videos/${selectedVideo.id}/search-ko
  to /api/videos/${selectedVideo.id}/search-v8
  Read response.segments as before. Optionally display response.message
  when response.total_results === 0.

Threshold 0.26 is exploratory and has NOT been tested on independent videos.
Results above threshold can still be unrelated (e.g. snowy train false positive).
