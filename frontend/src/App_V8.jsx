import SceneDetectionPanel from "./SceneDetectionPanel";

import React, { useState, useEffect, useRef } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

function formatTime(value) {
  const seconds = Math.floor(Number(value) || 0);
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;

  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function statusLabel(status) {
  const labels = {
    pending: "분석 대기",
    processing: "분석 중",
    completed: "분석 완료",
    failed: "분석 실패",
  };

  return labels[status] || status;
}

export default function App() {
  const videoRef = useRef(null);
  const fileRef = useRef(null);

  const [videos, setVideos] = useState([]);
  const [selectedId, setSelectedId] = useState("");
  const [deleteSelection, setDeleteSelection] = useState([]);
  const [deleting, setDeleting] = useState(false);

  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [loadingList, setLoadingList] = useState(false);

  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState([]);
  const [searched, setSearched] = useState(false);
  const [searchMessage, setSearchMessage] = useState("");
  const [activeSegment, setActiveSegment] = useState(null);
  const [error, setError] = useState("");

  const selectedVideo = videos.find(
    (video) => video.id === selectedId
  );

  // ==========================================
  // 1. 업로드 영상 목록 조회
  // ==========================================


  // Rewind AI2: remove only videos selected via checkboxes.
  async function deleteSelectedVideos() {
    if (deleting || deleteSelection.length === 0) return;
    const targets = videos.filter(v => deleteSelection.includes(v.id));
    const busy = targets.filter(v => v.status === 'pending' || v.status === 'processing');
    if (busy.length) {
      setError('분석 중인 영상은 삭제할 수 없습니다.');
      return;
    }
    if (!window.confirm(`선택한 영상 ${targets.length}개를 삭제할까요?\n영상 파일과 분석 데이터도 삭제되며 복구할 수 없습니다.`)) return;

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

  async function loadVideos() {
    try {
      const response = await fetch(`${API}/api/videos`);

      if (!response.ok) {
        throw new Error("영상 목록 조회 실패");
      }

      const data = await response.json();
      setVideos(data);

      setSelectedId((previous) => {
        if (previous && data.some((v) => v.id === previous)) {
          return previous;
        }

        const completed = data.find(
          (v) => v.status === "completed"
        );

        return completed?.id || "";
      });

    } catch (err) {
      setError(`영상 목록을 불러오지 못했습니다: ${err.message}`);
    }
  }

  useEffect(() => {
    loadVideos();

    // 처리 상태를 3초마다 갱신
    const interval = setInterval(loadVideos, 3000);

    return () => clearInterval(interval);
  }, []);

  // ==========================================
  // 2. 영상 선택
  // ==========================================

  function selectVideo(video) {
    if (video.status !== "completed") {
      return;
    }

    if (video.id === selectedId) {
      return;
    }

    setSelectedId(video.id);
    setResults([]);
    setSearched(false);
    setSearchMessage("");
    setActiveSegment(null);
    setError("");
  }

  // ==========================================
  // 3. 영상 업로드
  // ==========================================

  async function handleUpload(event) {
    event.preventDefault();

    if (!file) {
      setError("업로드할 MP4 영상을 선택해주세요.");
      return;
    }

    if (!file.name.toLowerCase().endsWith(".mp4")) {
      setError("MP4 파일만 업로드할 수 있습니다.");
      return;
    }

    const MAX_SIZE = 500 * 1024 * 1024;

    if (file.size > MAX_SIZE) {
      setError("500MB 이하 영상을 선택해주세요.");
      return;
    }

    setUploading(true);
    setError("");
    setUploadMessage("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(
        `${API}/api/videos/upload`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "영상 업로드에 실패했습니다."
        );
      }

      setUploadMessage(
        `${file.name} 업로드 완료! AI 분석이 시작됩니다.`
      );

      setFile(null);

      if (fileRef.current) {
        fileRef.current.value = "";
      }

      await loadVideos();

    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  // ==========================================
  // 4. 선택한 영상 검색
  // ==========================================

  async function handleSearch(event) {
    event.preventDefault();

    if (!selectedVideo || selectedVideo.status !== "completed") {
      setError("분석 완료된 영상을 먼저 선택해주세요.");
      return;
    }

    if (!query.trim()) {
      setError("검색어를 입력해주세요.");
      return;
    }

    setSearching(true);
    setError("");
    setResults([]);
    setSearched(false);
    setSearchMessage("");
    setActiveSegment(null);

    try {
      const response = await fetch(
        `${API}/api/videos/${selectedVideo.id}/search-v8`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            query: query.trim(),
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "AI 검색 실패");
      }

      setResults(data.segments || []);
      setSearchMessage(
        data.message || (data.total_results === 0
          ? "관련 장면을 찾지 못했습니다. 다른 표현으로 검색해 보세요."
          : "")
      );
      setSearched(true);

    } catch (err) {
      setError(err.message);
      setSearchMessage("");
    } finally {
      setSearching(false);
    }
  }

  // ==========================================
  // 5. 검색 결과 구간 재생
  // ==========================================

  function playSegment(segment) {
    const video = videoRef.current;

    if (!video) return;

    setError("");
    setActiveSegment(segment);

    video.currentTime = segment.start;

    video.play().catch(() => {
      setError("영상 자동 재생에 실패했습니다.");
    });
  }

  function handleTimeUpdate() {
    const video = videoRef.current;

    if (
      video &&
      activeSegment &&
      video.currentTime >= activeSegment.end
    ) {
      video.pause();
      setActiveSegment(null);
    }
  }

  // ==========================================
  // 6. React 화면
  // ==========================================

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <h1>Rewind AI</h1>
          <p>자연어 기반 AI 영상 장면 검색 서비스</p>
        </div>
      </header>

      <main className="container">

        {/* 영상 업로드 */}
        <section className="panel">
          <h2>영상 업로드</h2>
          <p className="hint">
            MP4 파일을 업로드하면 AI가 자동으로 영상을 분석합니다.
            현재는 5분 이하 영상을 지원합니다.
          </p>

          <form onSubmit={handleUpload} className="upload-form">
            <input
              ref={fileRef}
              type="file"
              accept=".mp4,video/mp4"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
              }}
            />

            <button type="submit" disabled={uploading}>
              {uploading ? "업로드 중..." : "영상 업로드"}
            </button>
          </form>

          {uploadMessage && (
            <p className="success">{uploadMessage}</p>
          )}
        </section>

        {/* 영상 목록 */}
        <section className="panel">
          <div className="section-heading">
            <h2>내 영상 목록</h2>
            <button
              type="button"
              className="secondary-button"
              onClick={loadVideos}
              disabled={loadingList}
            >
              새로고침
            </button>
          </div>

          {videos.length > 0 && (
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

          {videos.length === 0 ? (
            <p className="hint">
              아직 업로드된 영상이 없습니다.
            </p>
          ) : (
            <div className="video-list">
              {videos.map((video) => (
                <div className="video-select-row" key={video.id}>
                  <label className="video-delete-check" title="삭제할 영상 선택">
                    <input type="checkbox" checked={deleteSelection.includes(video.id)}
                      disabled={deleting}
                      onChange={e => setDeleteSelection(prev => e.target.checked ? [...prev, video.id] : prev.filter(id => id !== video.id))} />
                  </label>
                <button
                  type="button"
                  key={video.id}
                  disabled={video.status !== "completed"}
                  onClick={() => selectVideo(video)}
                  className={
                    "video-item " +
                    (video.id === selectedId ? "selected" : "")
                  }
                >
                  <div className="video-item-main">
                    <strong>{video.original_name}</strong>
                    <span className="video-meta">
                      {video.duration > 0
                        ? formatTime(video.duration)
                        : "길이 확인 중"}
                      {" · "}
                      {video.frame_count}장 분석
                    </span>
                  </div>

                  <span className={`status ${video.status}`}>
                    {statusLabel(video.status)}
                  </span>

                  {video.status === "failed" && (
                    <small className="video-error">
                      {video.error_message}
                    </small>
                  )}
                </button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 영상 플레이어 */}
        <section className="panel">
          <h2>영상 플레이어</h2>

          {selectedVideo?.status === "completed" ? (
            <>
              <video
                key={selectedVideo.id}
                ref={videoRef}
                controls
                preload="metadata"
                src={`${API}/api/videos/${selectedVideo.id}/stream`}
                onTimeUpdate={handleTimeUpdate}
                onSeeked={() => {
                  const video = videoRef.current;

                  if (
                    video &&
                    activeSegment &&
                    (
                      video.currentTime < activeSegment.start ||
                      video.currentTime > activeSegment.end
                    )
                  ) {
                    setActiveSegment(null);
                  }
                }}
              />

              <p className="hint">
                선택된 영상: {selectedVideo.original_name}
              </p>
            </>
          ) : (
            <div className="empty-player">
              분석 완료된 영상을 선택해주세요.
            </div>
          )}
        </section>

        {/* REWIND_SCENE_DETECTION_WEB_ADDON */}
        <SceneDetectionPanel selectedVideo={selectedVideo} videoRef={videoRef} />

        {/* AI 검색 */}
        <section className="panel">
          <h2>AI 장면 검색</h2>

          <form className="search-form" onSubmit={handleSearch}>
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="찾고 싶은 장면을 한국어로 입력하세요"
              disabled={!selectedVideo || searching}
            />

            <button
              type="submit"
              disabled={
                !selectedVideo ||
                selectedVideo.status !== "completed" ||
                searching
              }
            >
              {searching ? "AI 검색 중..." : "AI 검색"}
            </button>
          </form>

          <p className="hint">
            예시: people walking in a subway station
          </p>
        </section>

        {error && <div className="error-box">{error}</div>}

        {/* 검색 결과 */}
        <section className="panel">
          <h2>검색 결과</h2>

          {searching && (
            <p className="hint">
              AI가 영상에서 관련 구간을 찾고 있습니다.
            </p>
          )}

          {!searching && !searched && (
            <p className="hint">
              영상을 선택하고 장면을 검색해주세요.
            </p>
          )}

          {!searching && searched && results.length === 0 && (
            <p className="hint">
              {searchMessage || "검색된 후보 구간이 없습니다."}
            </p>
          )}

          {results.map((segment) => (
            <button
              type="button"
              key={`${selectedId}-${segment.rank}`}
              className={
                "result-card " +
                (
                  activeSegment?.rank === segment.rank
                    ? "active"
                    : ""
                )
              }
              onClick={() => playSegment(segment)}
            >
              <div className="result-header">
                <strong>검색 결과 {segment.rank}위</strong>
                <span>
                  {formatTime(segment.start)}
                  {" ~ "}
                  {formatTime(segment.end)}
                </span>
              </div>

              <div className="result-info">
                <span>
                  구간 길이: {segment.duration.toFixed(2)}초
                </span>
                <span>
                  CLIP 유사도: {segment.peak_score.toFixed(4)}
                </span>
              </div>

              <small>
                클릭하면 해당 구간부터 재생합니다.
              </small>
            </button>
          ))}

          <p className="hint">
            ※ 검색 구간은 CLIP 유사도를 기반으로 추정한
            후보 구간이며, 정확한 사건 탐지 결과는 아닙니다.
          </p>
        </section>

      </main>

      <footer>
        Rewind AI · AI Video Search Prototype V8
      </footer>
    </div>
  );
}
