
import sqlite3
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent
DATABASE=ROOT/'data/videos.sqlite3'
DATABASE.parent.mkdir(parents=True,exist_ok=True)

def conn():
    connection=sqlite3.connect(DATABASE, timeout=30)
    connection.row_factory=sqlite3.Row
    connection.execute('''CREATE TABLE IF NOT EXISTS videos (
        id TEXT PRIMARY KEY, original_name TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', duration REAL NOT NULL DEFAULT 0,
        frame_count INTEGER NOT NULL DEFAULT 0, error_message TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL)''')
    return connection

def add_video(video_id,name):
    with conn() as c:
        c.execute('INSERT INTO videos(id,original_name,created_at) VALUES(?,?,?)',
                  (video_id,name,datetime.now(timezone.utc).isoformat()))

def get_video(video_id):
    with conn() as c:
        row=c.execute('SELECT * FROM videos WHERE id=?',(video_id,)).fetchone()
        return dict(row) if row else None

def list_videos():
    with conn() as c:
        return [dict(r) for r in c.execute('SELECT * FROM videos ORDER BY created_at DESC')]

def update_video(video_id,**kwargs):
    if not kwargs:return
    allowed={'status','duration','frame_count','error_message'}
    if any(k not in allowed for k in kwargs):raise ValueError('invalid field')
    with conn() as c:
        c.execute('UPDATE videos SET '+','.join(k+'=?' for k in kwargs)+' WHERE id=?',(*kwargs.values(),video_id))


# Rewind AI2: delete a video's database record.
def delete_video_record(video_id: str) -> None:
    with conn() as connection:
        connection.execute('DELETE FROM videos WHERE id = ?', (video_id,))
