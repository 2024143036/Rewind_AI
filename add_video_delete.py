"""Rewind AI2 V8: add multi-select video deletion without replacing original project files.
Run from project root: python add_video_delete.py
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
DB = ROOT / 'backend' / 'database.py'
API = ROOT / 'backend' / 'main.py'
APP = ROOT / 'frontend' / 'src' / 'App_V8.jsx'
CSS = ROOT / 'frontend' / 'src' / 'App.css'
files = (DB, API, APP, CSS)
missing = [str(p) for p in files if not p.is_file()]
if missing:
    raise SystemExit('필수 파일을 찾지 못했습니다:\n' + '\n'.join(missing))

DB_CODE = '''

# Rewind AI2: delete a video's database record.
def delete_video_record(video_id: str) -> None:
    with conn() as connection:
        connection.execute('DELETE FROM videos WHERE id = ?', (video_id,))
'''

API_CODE = '''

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
'''

APP_STATE = '''  const [deleteSelection, setDeleteSelection] = useState([]);
  const [deleting, setDeleting] = useState(false);
'''
APP_FUNCTION = '''
  // Rewind AI2: remove only videos selected via checkboxes.
  async function deleteSelectedVideos() {
    if (deleting || deleteSelection.length === 0) return;
    const targets = videos.filter(v => deleteSelection.includes(v.id));
    const busy = targets.filter(v => v.status === 'pending' || v.status === 'processing');
    if (busy.length) {
      setError('분석 중인 영상은 삭제할 수 없습니다.');
      return;
    }
    if (!window.confirm(`선택한 영상 ${targets.length}개를 삭제할까요?\\n영상 파일과 분석 데이터도 삭제되며 복구할 수 없습니다.`)) return;

    setDeleting(true);
    setError('');
    const successful = [];
    const failed = [];
    for (const video of targets) {
      try {
        const response = await fetch(`${API}/api/videos/${video.id}`, { method: 'DELETE' });
        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          throw new Error(typeof payload.detail === 'string' ? payload.detail : `HTTP ${response.status}`);
        }
        successful.push(video.id);
      } catch (err) {
        failed.push(`${video.original_name}: ${err.message}`);
      }
    }
    if (successful.includes(selectedId)) {
      setSelectedId('');
      setActiveSegment(null);
      setResults([]);
      setSearched(false);
      setSearchMessage('');
    }
    setDeleteSelection(previous => previous.filter(id => !successful.includes(id)));
    setDeleting(false);
    await loadVideos();
    if (failed.length) setError(`삭제 실패: ${failed.join(' / ')}`);
    else setUploadMessage(`${successful.length}개 영상 삭제 완료`);
  }
'''
APP_LIST = '''          {videos.length > 0 && (
            <div className="delete-toolbar">
              <label className="delete-select-all">
                <input
                  type="checkbox"
                  checked={videos.length > 0 && deleteSelection.length === videos.length}
                  onChange={e => setDeleteSelection(e.target.checked ? videos.map(v => v.id) : [])}
                  disabled={deleting}
                />
                전체 선택
              </label>
              <button type="button" className="delete-button"
                disabled={deleting || deleteSelection.length === 0}
                onClick={deleteSelectedVideos}>
                {deleting ? '삭제 중...' : `선택 삭제 (${deleteSelection.length})`}
              </button>
            </div>
          )}

'''
CSS_CODE = '''
/* Rewind AI2: multi-select video deletion */
.delete-toolbar { display:flex; justify-content:space-between; align-items:center; gap:12px; margin:12px 0; }
.delete-select-all { display:inline-flex; align-items:center; gap:8px; cursor:pointer; font-size:14px; }
.delete-select-all input, .video-delete-check input { width:17px; height:17px; accent-color:#60a5fa; cursor:pointer; }
.delete-button { background:#b91c1c; color:white; }
.delete-button:hover:not(:disabled) { background:#dc2626; }
.video-select-row { display:flex; gap:10px; align-items:center; width:100%; }
.video-select-row .video-item { flex:1; min-width:0; }
.video-delete-check { flex:0 0 24px; display:flex; align-items:center; justify-content:center; }
'''

contents = {p: p.read_text(encoding='utf-8') for p in files}
if 'delete_video_record(video_id: str)' in contents[DB] or 'deleteSelectedVideos()' in contents[APP]:
    raise SystemExit('이미 삭제 기능이 적용된 파일입니다. 중복 적용을 중단합니다.')

# Ensure original code shape is as expected before modifying anything.
for label, present in [
    ('db conn()', 'def conn():' in contents[DB]),
    ('backend API', '@app.get("/api/videos")' in contents[API]),
    ('backend video imports', 'from backend.video_service import (' in contents[API]),
    ('React selected state', 'const [selectedId, setSelectedId] = useState("");' in contents[APP]),
    ('React loadVideos', '  async function loadVideos() {' in contents[APP]),
    ('React list', '              {videos.map((video) => (' in contents[APP]),
    ('React list end', '              ))}' in contents[APP]),
    ('CORS config', 'allow_methods=["GET", "POST"]' in contents[API]),
]:
    if not present:
        raise SystemExit(f'파일 형식이 예상과 다릅니다: {label}. 파일은 수정하지 않았습니다.')

contents[DB] += DB_CODE
contents[API] += API_CODE
contents[API] = contents[API].replace('allow_methods=["GET", "POST"]', 'allow_methods=["GET", "POST", "DELETE"]', 1)
contents[APP] = contents[APP].replace('  const [selectedId, setSelectedId] = useState("");', '  const [selectedId, setSelectedId] = useState("");\n' + APP_STATE, 1)
contents[APP] = contents[APP].replace('  async function loadVideos() {', APP_FUNCTION + '\n  async function loadVideos() {', 1)
contents[APP] = contents[APP].replace('          {videos.length === 0 ? (', APP_LIST + '          {videos.length === 0 ? (', 1)
start = contents[APP].index('              {videos.map((video) => (')
end = contents[APP].index('              ))}', start) + len('              ))}')
segment = contents[APP][start:end]
segment = segment.replace('              {videos.map((video) => (\n                <button', '              {videos.map((video) => (\n                <div className="video-select-row" key={video.id}>\n                  <label className="video-delete-check" title="삭제할 영상 선택">\n                    <input type="checkbox" checked={deleteSelection.includes(video.id)}\n                      disabled={deleting}\n                      onChange={e => setDeleteSelection(prev => e.target.checked ? [...prev, video.id] : prev.filter(id => id !== video.id))} />\n                  </label>\n                <button', 1)
segment = segment.replace('              ))}', '                </div>\n              ))}', 1)
# End segment slice ends with the same map closure, ensure it is present.
if not segment.endswith('                </div>\n              ))}'):
    raise SystemExit('영상 목록 JSX를 교체할 수 없습니다. 파일은 수정하지 않았습니다.')
contents[APP] = contents[APP][:start] + segment + contents[APP][end:]
contents[CSS] += CSS_CODE

for path in files:
    backup = path.with_name(path.name + '.before_delete.bak')
    if not backup.exists():
        shutil.copy2(path, backup)
for path, data in contents.items():
    path.write_text(data, encoding='utf-8')
print('완료: 영상 다중 선택 및 삭제 기능을 추가했습니다.')
print('수정: backend/database.py, backend/main.py, frontend/src/App_V8.jsx, frontend/src/App.css')
print('기존 파일의 .before_delete.bak 백업도 만들었습니다.')
print('백엔드와 프론트엔드를 각각 재시작하세요.')
