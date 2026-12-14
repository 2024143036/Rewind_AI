import React, { useEffect, useMemo, useState } from "react";
import "./SceneDetectionPanel.css";

const API = "http://127.0.0.1:8000";
const fmt = (value) => {
  const n = Math.max(0, Number(value) || 0);
  return `${String(Math.floor(n / 60)).padStart(2, "0")}:${(n % 60).toFixed(2).padStart(5, "0")}`;
};
const round2 = (x) => Math.round(x * 100) / 100;
const sortTimes = (times) => [...times].sort((a, b) => a - b);

// One prediction and one ground-truth timestamp can form at most one match.
// Choose the minimum-distance admissible pairs first; no double counting.
function evaluate(detected, truth, tolerance) {
  // Time-ordered dynamic programming: maximize matched cuts first,
  // then minimize total absolute timestamp error among equally sized matches.
  const pred = detected.map((time, index) => ({ time, index })).sort((a,b) => a.time-b.time);
  const gt = truth.map((time, index) => ({ time, index })).sort((a,b) => a.time-b.time);
  const n = pred.length, m = gt.length;
  const dp = Array.from({length:n+1}, () => Array(m+1));
  for (let i=n; i>=0; i--) for (let j=m; j>=0; j--) {
    if (i===n || j===m) {dp[i][j] = {count:0,error:0,action:null};continue;}
    let best={...dp[i+1][j],action:"skipPred"};
    const skipped=dp[i][j+1];
    if (skipped.count>best.count || (skipped.count===best.count && skipped.error<best.error))
      best={...skipped,action:"skipTruth"};
    const distance=Math.abs(pred[i].time-gt[j].time);
    if (distance<=tolerance+1e-9) {
      const next=dp[i+1][j+1];
      const matched={count:next.count+1,error:next.error+distance,action:"match"};
      if (matched.count>best.count || (matched.count===best.count && matched.error<=best.error)) best=matched;
    }
    dp[i][j]=best;
  }
  const usedPred=new Set(), usedTruth=new Set(), matches=[];
  let i=0,j=0;
  while (i<n && j<m) {
    const action=dp[i][j].action;
    if (action==="match") {
      usedPred.add(pred[i].index);usedTruth.add(gt[j].index);
      matches.push({pi:pred[i].index,ti:gt[j].index,distance:Math.abs(pred[i].time-gt[j].time)});
      i++;j++;
    } else if (action==="skipPred") i++;
    else j++;
  }
  const tp = matches.length;
  const fp = detected.length - tp;
  const fn = truth.length - tp;
  const precision = tp + fp ? tp / (tp + fp) : null;
  const recall = tp + fn ? tp / (tp + fn) : null;
  const f1 = precision === null || recall === null || precision + recall === 0
    ? (precision === 0 && recall === 0 ? 0 : null)
    : 2 * precision * recall / (precision + recall);
  return { tp, fp, fn, precision, recall, f1, matches,
    misses: truth.filter((_, i) => !usedTruth.has(i)),
    falseAlarms: detected.filter((_, i) => !usedPred.has(i)) };
}

export default function SceneDetectionPanel({ selectedVideo, videoRef }) {
  const [mode, setMode] = useState("center");
  const [threshold, setThreshold] = useState(0.65);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [truth, setTruth] = useState([]);
  const [manualTime, setManualTime] = useState("");
  const [tolerance, setTolerance] = useState(0.5);
  const [note, setNote] = useState("");

  useEffect(() => {
    setResult(null); setError(""); setManualTime(""); setNote("");
    if (!selectedVideo?.id) { setTruth([]); return; }
    try {
      const data = JSON.parse(localStorage.getItem(`rewind-scene-truth:${selectedVideo.id}`) || "[]");
      setTruth(Array.isArray(data) ? sortTimes(data.filter(x => typeof x === "number" && Number.isFinite(x))) : []);
    } catch { setTruth([]); }
  }, [selectedVideo?.id]);

  function updateTruth(next) {
    const cleaned = sortTimes(next);
    setTruth(cleaned);
    try { localStorage.setItem(`rewind-scene-truth:${selectedVideo.id}`, JSON.stringify(cleaned)); }
    catch { setNote("브라우저 저장이 제한되어 현재 화면에서만 유지됩니다."); }
  }

  function addTruth(value) {
    const duration = Number(result?.duration || selectedVideo?.duration || videoRef.current?.duration || 0);
    const v = Number(value);
    if (!Number.isFinite(v) || value === "" || v <= 0 || (duration > 0 && v >= duration)) {
      setNote(`0초보다 크고 영상 종료 전인 시점을 입력해 주세요${duration ? ` (길이 ${fmt(duration)})` : ""}.`);
      return;
    }
    const rounded = round2(v);
    if (truth.some(t => Math.abs(t - rounded) < 0.1)) {
      setNote("이미 가까운 정답 시점이 등록되어 있어요."); return;
    }
    updateTruth([...truth, rounded]);
    setManualTime(""); setNote(`${fmt(rounded)} 정답 전환점을 기록했어요.`);
  }

  async function analyze() {
    if (!selectedVideo || selectedVideo.status !== "completed") return;
    setLoading(true); setError(""); setResult(null);
    try {
      const url = `${API}/api/videos/${selectedVideo.id}/scene-detection?mode=${mode}&threshold=${threshold}`;
      const response = await fetch(url);
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
      setResult(body);
    } catch (err) { setError(err.message); }
    finally { setLoading(false); }
  }

  function playAt(t) {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = Number(t);
    video.play().catch(() => setError("재생을 시작할 수 없습니다."));
    video.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  const cuts = useMemo(() => result ? (result.cuts || []).map(c => Number(c.time)).filter(Number.isFinite) : [], [result]);
  const score = useMemo(() => result && truth.length ? evaluate(cuts, truth, tolerance) : null, [cuts, truth, tolerance, result]);
  const percent = x => x === null ? "—" : `${(x * 100).toFixed(1)}%`;

  return <section className="panel scene-panel">
    <h2>장면 전환 자동 탐지</h2>
    <p className="hint">선택한 영상의 장면 전환 시점을 자동으로 찾아서 재생합니다. 기존 AI 검색 기능과 별도로 작동합니다.</p>
    <div className="scene-controls">
      <label>분석 영역
        <select value={mode} onChange={e => { setMode(e.target.value); setResult(null); }}>
          <option value="center">중앙 영역 (세로 영상용)</option>
          <option value="full">전체 화면</option>
        </select>
      </label>
      <label>차이 기준: {threshold.toFixed(2)}
        <input type="range" min="0.15" max="1.2" step="0.05" value={threshold}
          onChange={e => { setThreshold(Number(e.target.value)); setResult(null); }}/>
      </label>
      <button type="button" onClick={analyze} disabled={loading || selectedVideo?.status !== "completed"}>
        {loading ? "분석 중..." : "장면 전환 분석"}
      </button>
    </div>
    {error && <p className="scene-error">{error}</p>}
    {result && <>
      <p className="scene-summary">탐지된 전환 <strong>{result.total_cuts}개</strong> · 생성된 구간 <strong>{result.scenes.length}개</strong></p>
      <div className="scene-timeline" aria-label="장면 전환 타임라인">
        {result.cuts.map((cut, i) => <button type="button" key={`${i}-${cut.time}`}
          className="scene-marker" title={`${fmt(cut.time)}로 이동`}
          style={{ left: `${100 * cut.time / result.duration}%` }} onClick={() => playAt(cut.time)}/>) }
      </div>
      <div className="scene-list">
        {result.scenes.map(scene => <button type="button" key={scene.index}
          className="scene-item" onClick={() => playAt(scene.start)}>
          <strong>장면 {scene.index}</strong><span>{fmt(scene.start)} ~ {fmt(scene.end)}</span><span className="scene-play">재생</span>
        </button>)}
      </div>
      <p className="hint">※ 자동 추정된 구간이며 실제 정답과 다를 수 있습니다. 중앙 영역 분석은 화면 가장자리의 전환을 놓칠 수 있습니다.</p>
    </>}

    <div className="scene-evaluation">
      <h3>장면 전환 정확도 평가</h3>
      <p className="hint">영상에서 실제로 장면이 바뀌는 시점으로 이동한 뒤 <strong>현재 재생 위치를 정답으로 기록</strong>을 누르세요. 영상의 모든 전환점을 기록해야 Recall과 F1 평가가 의미 있습니다.</p>
      <div className="scene-eval-controls">
        <button type="button" disabled={!selectedVideo || selectedVideo.status !== "completed"}
          onClick={() => addTruth(videoRef.current?.currentTime ?? "")}>
          현재 재생 위치를 정답으로 기록
        </button>
        <label>초 단위 직접 입력
          <input type="number" min="0.01" step="0.01" placeholder="예: 47.20" value={manualTime}
            onChange={e => setManualTime(e.target.value)}/>
        </label>
        <button type="button" className="scene-neutral" disabled={!selectedVideo} onClick={() => addTruth(manualTime)}>추가</button>
        <label>허용 오차
          <select value={tolerance} onChange={e => setTolerance(Number(e.target.value))}>
            <option value={0.2}>±0.2초</option><option value={0.5}>±0.5초</option><option value={1}>±1.0초</option>
          </select>
        </label>
      </div>
      {note && <p className="hint" role="status">{note}</p>}
      <p className="scene-summary">기록된 정답 전환점: <strong>{truth.length}개</strong></p>
      <div className="scene-truth-list">
        {truth.length === 0 ? <p className="hint">아직 정답 전환점이 없습니다.</p> : truth.map(t =>
          <div className="scene-truth-item" key={t}>
            <button type="button" className="scene-neutral" onClick={() => playAt(t)}>{fmt(t)} 재생</button>
            <button type="button" className="scene-neutral" onClick={() => updateTruth(truth.filter(x => x !== t))}>삭제</button>
          </div>)}
      </div>
      {truth.length > 0 && <button type="button" className="scene-neutral" onClick={() => {
        if (window.confirm("이 영상의 정답 전환점을 모두 삭제할까요?")) { updateTruth([]); setNote("정답 전환점이 삭제됐습니다."); }
      }}>정답 전체 삭제</button>}
      {!result && <p className="hint">AI의 장면 전환 분석을 실행하면 평가 결과가 표시됩니다.</p>}
      {result && truth.length === 0 && <p className="hint">정답 시점을 1개 이상 기록하면 평가를 시작할 수 있어요.</p>}
      {score && <>
        <div className="scene-score-grid">
          <div><small>정탐지 TP</small><strong>{score.tp}</strong></div>
          <div><small>오검출 FP</small><strong>{score.fp}</strong></div>
          <div><small>미검출 FN</small><strong>{score.fn}</strong></div>
          <div><small>Precision</small><strong>{percent(score.precision)}</strong></div>
          <div><small>Recall</small><strong>{percent(score.recall)}</strong></div>
          <div><small>F1-score</small><strong>{percent(score.f1)}</strong></div>
        </div>
        <p className="hint">매칭 기준 ±{tolerance.toFixed(1)}초, 전환점 하나당 최대 한 번만 정답 처리. 탐지가 0개일 때 Precision은 정의되지 않습니다.</p>
        {score.misses.length > 0 && <p className="scene-eval-detail">미검출 정답 시점: {score.misses.map(fmt).join(", ")}</p>}
        {score.falseAlarms.length > 0 && <p className="scene-eval-detail">오검출 후보 시점: {score.falseAlarms.map(fmt).join(", ")}</p>}
      </>}
      <p className="hint">정답 시점은 이 브라우저에 영상별로 저장됩니다. 브라우저 저장 데이터를 삭제하면 사라질 수 있습니다.</p>
    </div>
  </section>;
}
