import { useEffect, useMemo, useRef, useState } from "react";
import "./ReviewPage.css";

const API = "http://127.0.0.1:8000";

function formatTime(value) {
  const seconds = Math.max(0, Math.floor(Number(value) || 0));
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function getStatus(item) {
  if (!item) return "";
  if (item.review_status) return item.review_status;
  if (item.verified_present === "1") return "present";
  if (item.verified_present === "0") return "absent";
  return "";
}

export default function ReviewPage() {
  const [data, setData] = useState(null);
  const [position, setPosition] = useState(0);
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [clipMode, setClipMode] = useState(false);
  const [filter, setFilter] = useState("all");
  const videoRef = useRef(null);

  useEffect(() => {
    fetch(`${API}/api/review`)
      .then(async (res) => {
        if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
        return res.json();
      })
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  const items = data?.items || [];
  const filtered = useMemo(() => items.filter((item) => {
    if (filter === "all") return true;
    if (filter === "unreviewed") return getStatus(item) === "";
    if (filter === "hold") return getStatus(item) === "hold";
    return getStatus(item) === filter;
  }), [items, filter]);
  const item = filtered[position];
  const finished = items.filter((x) => ["present", "absent"].includes(getStatus(x))).length;
  const holdCount = items.filter((x) => getStatus(x) === "hold").length;
  const start = Number(item?.start) || 0;
  const end = Number(item?.end) || start + 5;

  useEffect(() => {
    setNotes(item?.notes || "");
    setMessage("");
    setClipMode(false);
    if (videoRef.current && item) {
      videoRef.current.pause();
      videoRef.current.currentTime = start;
    }
  }, [item?.index, start]);

  async function save(decision) {
    if (!item || busy) return;
    setBusy(true);
    setError("");
    try {
      const res = await fetch(`${API}/api/review/label`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index: item.index, decision, notes }),
      });
      if (!res.ok) throw new Error((await res.json()).detail || `HTTP ${res.status}`);
      setData((old) => ({
        ...old,
        items: old.items.map((x) => x.index === item.index ? {
          ...x,
          notes,
          review_status: decision,
          verified_present: decision === "present" ? "1" : decision === "absent" ? "0" : "",
        } : x),
      }));
      setMessage("CSV에 저장 완료");
      // Move to the next item if possible. For filtered lists, items may disappear after labeling.
      if (position >= filtered.length - 1 && filter === "all") setPosition(position);
    } catch (err) {
      setError(`저장 실패: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  function playSegment() {
    const video = videoRef.current;
    if (!video || !item) return;
    video.currentTime = start;
    setClipMode(true);
    video.play().catch(() => setError("재생할 수 없습니다. 영상 로딩 상태를 확인하세요."));
  }

  function playAll() {
    const video = videoRef.current;
    if (!video) return;
    setClipMode(false);
    video.play().catch(() => setError("재생할 수 없습니다."));
  }

  function onTimeUpdate() {
    if (clipMode && videoRef.current && videoRef.current.currentTime >= Math.max(end, start + 0.3)) {
      videoRef.current.pause();
      setClipMode(false);
    }
  }

  function move(delta) {
    setPosition((p) => Math.max(0, Math.min(filtered.length - 1, p + delta)));
  }

  return (
    <main className="review-page">
      <header className="review-header">
        <div>
          <a href="/" className="review-back">← Rewind AI 돌아가기</a>
          <h1>V8 영상 검색 정답 검수</h1>
          <p>장면이 <b>영상 전체 5분 안에</b> 존재하는지 판단해 주세요. 구간은 AI가 제안한 위치입니다.</p>
        </div>
        <a className="review-download" href={`${API}/api/review/download`}>검수 CSV 다운로드 ↓</a>
      </header>

      {error && <p className="review-error">{error}</p>}
      {!data && !error && <p>CSV를 불러오는 중...</p>}

      {data && <>
        <div className="review-summary">
          <span>영상: <strong>{data.video_name}</strong></span>
          <span>확정: <strong>{finished} / {items.length}</strong></span>
          <span>보류: <strong>{holdCount}</strong></span>
          <progress value={finished} max={items.length || 1} />
        </div>

        <div className="review-toolbar">
          <label>보기: <select value={filter} onChange={(e) => { setFilter(e.target.value); setPosition(0); }}>
            <option value="all">전체</option>
            <option value="unreviewed">미검수</option>
            <option value="hold">보류</option>
            <option value="present">존재</option>
            <option value="absent">없음</option>
          </select></label>
          <span>{filtered.length ? position + 1 : 0} / {filtered.length}개</span>
        </div>

        {!item ? <div className="review-panel">해당 조건의 검색어가 없습니다.</div> : <div className="review-layout">
          <section className="review-panel">
            <div className="review-eyebrow">검색어 #{item.index + 1} · {getStatus(item) || "미검수"}</div>
            <h2>{item.query}</h2>
            <div className="review-metrics">
              <span>AI 추천 구간: <b>{formatTime(start)} ~ {formatTime(end)}</b></span>
              <span>최고 유사도: <b>{item.max_score}</b></span>
              <span>초기 가설: <b>{item.expected_present === "1" ? "있음" : "없음"}</b></span>
            </div>
            <div className="review-buttons">
              <button className="review-present" disabled={busy} onClick={() => save("present")}>✓ 존재 (1)</button>
              <button className="review-absent" disabled={busy} onClick={() => save("absent")}>✕ 없음 (0)</button>
              <button className="review-hold" disabled={busy} onClick={() => save("hold")}>? 보류</button>
            </div>
            <label className="review-notes">검수 메모
              <textarea rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="예: 눈 덮인 숲은 있지만 기차는 없음" />
            </label>
            <p className="review-help">판정 버튼을 누르면 메모도 함께 CSV에 저장됩니다. 이미 판정한 항목은 다시 바꿀 수 있습니다.</p>
            {message && <p className="review-success">{message}</p>}
            <div className="review-navigation">
              <button disabled={position <= 0} onClick={() => move(-1)}>← 이전</button>
              <button disabled={position >= filtered.length - 1} onClick={() => move(1)}>다음 →</button>
            </div>
          </section>

          <section className="review-panel review-player-panel">
            <video
              ref={videoRef}
              key={data.video_id}
              src={`${API}/api/videos/${data.video_id}/stream`}
              controls
              preload="metadata"
              onTimeUpdate={onTimeUpdate}
              onLoadedMetadata={() => { if (videoRef.current) videoRef.current.currentTime = start; }}
            />
            <div className="review-player-actions">
              <button onClick={playSegment}>▶ 추천 구간 재생</button>
              <button onClick={playAll}>▶ 전체 영상 재생</button>
              <button onClick={() => { setClipMode(false); if (videoRef.current) { videoRef.current.pause(); videoRef.current.currentTime = start; } }}>↺ 시작 위치로</button>
            </div>
            <p className="review-help">관련 장면이 추천 구간이 아닌 다른 위치에 있을 수 있으므로, 필요하면 전체 영상을 확인하세요.</p>
          </section>
        </div>}
      </>}
    </main>
  );
}
