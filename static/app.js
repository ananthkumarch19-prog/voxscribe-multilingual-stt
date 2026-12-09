/**
 * VoxScribe Frontend Controller
 * - Real-time 16kHz PCM audio streaming over WebSocket (AudioWorklet + ScriptProcessor fallback)
 * - Live waveform visualizer + partial/final multilingual transcript rendering
 * - Full CRUD dashboard against FastAPI + relational DB
 * - Open-source neural TTS playback (with browser SpeechSynthesis fallback)
 */

const state = {
  isRecording: false,
  ws: null,
  audioCtx: null,
  mediaStream: null,
  workletNode: null,
  fallbackProcessor: null,
  timerInterval: null,
  recordStartedAt: 0,
  liveSegments: [],
  detectedLangs: new Set(),
  rmsHistory: new Array(60).fill(0),
  pinnedOnly: false,
  searchDebounce: null,
  currentEngine: "faster-whisper",
  closeAfterFlushTimer: null,
};

const els = {
  sttStatusBadge: document.getElementById("sttStatusBadge"),
  dbStatusBadge: document.getElementById("dbStatusBadge"),
  sessionStateBadge: document.getElementById("sessionStateBadge"),
  statTotalCount: document.getElementById("statTotalCount"),
  statTotalWords: document.getElementById("statTotalWords"),
  statTotalDuration: document.getElementById("statTotalDuration"),
  statLanguages: document.getElementById("statLanguages"),
  languageModeSelect: document.getElementById("languageModeSelect"),
  recordBtn: document.getElementById("recordBtn"),
  uploadBtn: document.getElementById("uploadBtn"),
  audioFileInput: document.getElementById("audioFileInput"),
  clearLiveBtn: document.getElementById("clearLiveBtn"),
  micMetaLabel: document.getElementById("micMetaLabel"),
  liveTimer: document.getElementById("liveTimer"),
  waveformCanvas: document.getElementById("waveformCanvas"),
  liveSegments: document.getElementById("liveSegments"),
  partialBox: document.getElementById("partialBox"),
  liveTranscriptInput: document.getElementById("liveTranscriptInput"),
  liveTitleInput: document.getElementById("liveTitleInput"),
  liveNotesInput: document.getElementById("liveNotesInput"),
  saveLiveBtn: document.getElementById("saveLiveBtn"),
  ttsLiveBtn: document.getElementById("ttsLiveBtn"),
  ttsVoiceSelect: document.getElementById("ttsVoiceSelect"),
  ttsAudioPlayer: document.getElementById("ttsAudioPlayer"),
  historyCountBadge: document.getElementById("historyCountBadge"),
  searchInput: document.getElementById("searchInput"),
  filterLanguageSelect: document.getElementById("filterLanguageSelect"),
  filterPinnedBtn: document.getElementById("filterPinnedBtn"),
  refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
  historyList: document.getElementById("historyList"),
  openNewModalBtn: document.getElementById("openNewModalBtn"),
  crudModalBackdrop: document.getElementById("crudModalBackdrop"),
  crudModalTitle: document.getElementById("crudModalTitle"),
  crudModalForm: document.getElementById("crudModalForm"),
  closeModalBtn: document.getElementById("closeModalBtn"),
  cancelModalBtn: document.getElementById("cancelModalBtn"),
  modalRecordId: document.getElementById("modalRecordId"),
  modalTitleInput: document.getElementById("modalTitleInput"),
  modalLanguageModeInput: document.getElementById("modalLanguageModeInput"),
  modalDetectedLangsInput: document.getElementById("modalDetectedLangsInput"),
  modalTextInput: document.getElementById("modalTextInput"),
  modalNotesInput: document.getElementById("modalNotesInput"),
  toastContainer: document.getElementById("toastContainer"),
};

function showToast(message, isError = false) {
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " error" : ""}`;
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 3600);
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${rem}s`;
}

function formatClock(ms) {
  const totalSec = Math.floor(ms / 1000);
  const m = String(Math.floor(totalSec / 60)).padStart(2, "0");
  const s = String(totalSec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function drawWaveform(rms = 0) {
  state.rmsHistory.push(Math.min(1, rms * 5.5));
  if (state.rmsHistory.length > 60) state.rmsHistory.shift();

  const canvas = els.waveformCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const barCount = state.rmsHistory.length;
  const barWidth = w / barCount;

  for (let i = 0; i < barCount; i++) {
    const val = state.rmsHistory[i];
    const barHeight = Math.max(4, val * (h - 10));
    const x = i * barWidth + 2;
    const y = (h - barHeight) / 2;
    ctx.fillStyle = state.isRecording ? "#22d3ee" : "#475569";
    ctx.fillRect(x, y, Math.max(2, barWidth - 4), barHeight);
  }
}

async function fetchStatus() {
  try {
    const [healthRes, speechRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/speech/status"),
    ]);
    const health = await healthRes.json();
    const speech = await speechRes.json();

    const stt = health.stt_engine || {};
    state.currentEngine = `faster-whisper-${stt.model_size || "base"}`;

    els.sttStatusBadge.className = `badge ${stt.model_loaded ? "ok" : "warn"}`;
    els.sttStatusBadge.innerHTML = `<span class="dot"></span> STT: ${escapeHtml(stt.model_size || "base")} (${stt.model_loaded ? "Loaded" : "Lazy Ready"})`;

    els.dbStatusBadge.className = "badge ok";
    els.dbStatusBadge.innerHTML = `<span class="dot"></span> DB: ${escapeHtml(health.database_backend || "sqlite")}`;

    if (speech.tts && Array.isArray(speech.tts.voices)) {
      els.ttsVoiceSelect.innerHTML = speech.tts.voices
        .map((v) => `<option value="${escapeHtml(v.id)}">${escapeHtml(v.label)}</option>`)
        .join("");
    }
  } catch (err) {
    els.sttStatusBadge.className = "badge warn";
    els.sttStatusBadge.textContent = "STT: Offline";
  }
}

async function fetchStats() {
  try {
    const res = await fetch("/api/transcriptions/stats");
    const stats = await res.json();
    els.statTotalCount.textContent = stats.total_transcriptions ?? 0;
    els.statTotalWords.textContent = stats.total_words ?? 0;
    els.statTotalDuration.textContent = formatDuration(stats.total_duration_seconds);
    const langEntries = Object.entries(stats.languages || {});
    els.statLanguages.textContent = langEntries.length
      ? langEntries.map(([k, v]) => `${k.toUpperCase()} (${v})`).join(", ")
      : "—";
  } catch (err) {
    console.error("Failed to fetch stats", err);
  }
}

async function fetchTranscriptions() {
  const params = new URLSearchParams();
  const search = els.searchInput.value.trim();
  const language = els.filterLanguageSelect.value;

  if (search) params.set("search", search);
  if (language && language !== "all") params.set("language", language);
  if (state.pinnedOnly) params.set("pinned_only", "true");

  try {
    const res = await fetch(`/api/transcriptions?${params.toString()}`);
    const data = await res.json();
    renderHistory(data.items || [], data.total || 0);
  } catch (err) {
    els.historyList.innerHTML = `<div class="placeholder-hint">Failed to load transcription history.</div>`;
  }
}

function renderHistory(items, total) {
  els.historyCountBadge.textContent = `${total} ${total === 1 ? "item" : "items"}`;
  if (!items.length) {
    els.historyList.innerHTML = `<div class="placeholder-hint">No saved transcriptions match your filter yet.</div>`;
    return;
  }

  els.historyList.innerHTML = items
    .map((item) => {
      const langs = (item.detected_languages || item.language_mode || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const langBadges = langs
        .map((l) => `<span class="badge lang">${escapeHtml(l)}</span>`)
        .join("");
      const createdDate = item.created_at ? new Date(item.created_at).toLocaleString() : "";
      return `
        <article class="history-card ${item.is_pinned ? "pinned" : ""}" data-id="${item.id}">
          <div class="history-top">
            <div class="history-title">${item.is_pinned ? "★ " : ""}${escapeHtml(item.title)}</div>
            <div>${langBadges}</div>
          </div>
          <div class="history-meta">
            <span>${item.word_count} words</span>
            <span>·</span>
            <span>${formatDuration(item.duration_seconds)}</span>
            <span>·</span>
            <span>${escapeHtml(item.engine)}</span>
            <span>·</span>
            <span>${escapeHtml(createdDate)}</span>
          </div>
          <div class="history-text">${escapeHtml(item.text)}</div>
          ${item.notes ? `<div class="history-notes">Note: ${escapeHtml(item.notes)}</div>` : ""}
          <div class="history-actions">
            <button class="btn btn-sm btn-accent" data-action="tts" data-id="${item.id}">Listen</button>
            <button class="btn btn-sm" data-action="edit" data-id="${item.id}">Edit</button>
            <button class="btn btn-sm" data-action="pin" data-id="${item.id}" data-pinned="${item.is_pinned}">
              ${item.is_pinned ? "Unpin" : "Pin"}
            </button>
            <button class="btn btn-sm" data-action="export-txt" data-id="${item.id}">TXT</button>
            <button class="btn btn-sm" data-action="export-srt" data-id="${item.id}">SRT</button>
            <button class="btn btn-sm btn-danger" data-action="delete" data-id="${item.id}">Delete</button>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderLiveSegments() {
  if (!state.liveSegments.length) {
    els.liveSegments.innerHTML = `
      <div class="placeholder-hint">
        Click <strong>Start Speaking</strong> and speak naturally in Hindi, English, or a mix of both.<br />
        Words appear here in real time and can be saved directly to the database.
      </div>
    `;
    return;
  }

  els.liveSegments.innerHTML = state.liveSegments
    .map(
      (seg) => `
      <div class="seg-item">
        <div class="seg-meta">
          <span class="badge lang">${escapeHtml(seg.language || "auto")}</span>
          <span>${seg.start_time.toFixed(1)}s – ${seg.end_time.toFixed(1)}s</span>
          ${seg.confidence ? `<span>conf: ${Math.round(seg.confidence * 100)}%</span>` : ""}
        </div>
        <div class="seg-text">${escapeHtml(seg.text)}</div>
      </div>
    `
    )
    .join("");
  els.liveSegments.scrollTop = els.liveSegments.scrollHeight;
}

function syncTranscriptTextarea() {
  els.liveTranscriptInput.value = state.liveSegments.map((s) => s.text).join(" ").trim();
}

function setSessionState(label, variant = "") {
  els.sessionStateBadge.textContent = label;
  els.sessionStateBadge.className = `badge ${variant}`.trim();
}

async function startRecording() {
  if (state.isRecording) return;

  try {
    setSessionState("Connecting...", "warn");
    els.recordBtn.disabled = true;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    state.mediaStream = stream;

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const langMode = els.languageModeSelect.value;
    const wsUrl = `${proto}//${location.host}/ws/transcribe?language_mode=${encodeURIComponent(langMode)}`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = async () => {
      state.isRecording = true;
      state.recordStartedAt = Date.now();
      els.recordBtn.disabled = false;
      els.recordBtn.textContent = "Stop Speaking";
      els.recordBtn.classList.add("recording");
      setSessionState("Listening (Live)", "ok");

      state.timerInterval = setInterval(() => {
        els.liveTimer.textContent = formatClock(Date.now() - state.recordStartedAt);
      }, 250);

      await setupAudioPipeline(stream, ws);
    };

    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.type === "status") {
        setSessionState(msg.message || "Loading model...", "warn");
      } else if (msg.type === "ready") {
        setSessionState(state.isRecording ? "Listening (Live)" : "Idle", state.isRecording ? "ok" : "");
        fetchStatus();
      } else if (msg.type === "partial") {
        els.partialBox.textContent = `${msg.text} ...`;
        els.partialBox.classList.add("visible");
      } else if (msg.type === "final") {
        els.partialBox.classList.remove("visible");
        els.partialBox.textContent = "";
        if (msg.language) state.detectedLangs.add(msg.language);
        if (msg.engine) state.currentEngine = msg.engine;
        state.liveSegments.push({
          speaker: "Speaker",
          text: msg.text,
          language: msg.language || "",
          start_time: msg.start_time || 0,
          end_time: msg.end_time || 0,
          confidence: msg.confidence ?? null,
        });
        renderLiveSegments();
        syncTranscriptTextarea();
      } else if (msg.type === "flushed") {
        setSessionState("Idle");
        if (state.closeAfterFlushTimer) {
          clearTimeout(state.closeAfterFlushTimer);
          state.closeAfterFlushTimer = null;
        }
        if (ws.readyState === WebSocket.OPEN) {
          ws.close();
        }
      } else if (msg.type === "error") {
        showToast(msg.message || "Transcription error", true);
      }
    };

    ws.onerror = () => {
      showToast("WebSocket connection error", true);
      stopRecording(false);
    };

    ws.onclose = () => {
      if (state.isRecording) {
        stopRecording(false);
      }
    };
  } catch (err) {
    els.recordBtn.disabled = false;
    setSessionState("Idle");
    showToast(`Microphone error: ${err.message}`, true);
  }
}

async function setupAudioPipeline(stream, ws) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const audioCtx = new AudioCtx();
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }
  state.audioCtx = audioCtx;
  const source = audioCtx.createMediaStreamSource(stream);
  els.micMetaLabel.textContent = `Mic active (${audioCtx.sampleRate}Hz -> 16kHz PCM)`;

  if (audioCtx.audioWorklet) {
    await audioCtx.audioWorklet.addModule("/static/pcm-processor.js");
    const workletNode = new AudioWorkletNode(audioCtx, "pcm16-processor", {
      processorOptions: { targetSampleRate: 16000 },
    });
    workletNode.port.onmessage = (e) => {
      const { pcm, rms } = e.data;
      drawWaveform(rms);
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(pcm);
      }
    };
    source.connect(workletNode);
    workletNode.connect(audioCtx.destination);
    state.workletNode = workletNode;
  } else {
    // Fallback for browsers without AudioWorklet
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      const ratio = audioCtx.sampleRate / 16000;
      const outLen = Math.floor(input.length / ratio);
      const out = new Int16Array(outLen);
      let sumSq = 0;
      for (let i = 0; i < outLen; i++) {
        const s = input[Math.floor(i * ratio)];
        sumSq += s * s;
        const clamped = Math.max(-1, Math.min(1, s));
        out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      }
      drawWaveform(Math.sqrt(sumSq / outLen));
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(out.buffer);
      }
    };
    source.connect(processor);
    processor.connect(audioCtx.destination);
    state.fallbackProcessor = processor;
  }
}

async function stopRecording(flushRemote = true) {
  if (!state.isRecording && !state.ws) return;
  state.isRecording = false;
  els.recordBtn.textContent = "Start Speaking";
  els.recordBtn.classList.remove("recording");
  els.recordBtn.disabled = false;
  setSessionState("Idle");
  els.micMetaLabel.textContent = "Microphone ready (16kHz PCM WebSocket)";

  if (state.timerInterval) {
    clearInterval(state.timerInterval);
    state.timerInterval = null;
  }

  if (state.workletNode) {
    state.workletNode.disconnect();
    state.workletNode = null;
  }
  if (state.fallbackProcessor) {
    state.fallbackProcessor.disconnect();
    state.fallbackProcessor = null;
  }
  if (state.audioCtx) {
    await state.audioCtx.close().catch(() => {});
    state.audioCtx = null;
  }
  if (state.mediaStream) {
    state.mediaStream.getTracks().forEach((t) => t.stop());
    state.mediaStream = null;
  }

  const ws = state.ws;
  state.ws = null;
  if (ws && ws.readyState === WebSocket.OPEN) {
    if (flushRemote) {
      setSessionState("Finalizing...", "warn");
      ws.send(JSON.stringify({ type: "flush" }));
      state.closeAfterFlushTimer = setTimeout(() => {
        setSessionState("Idle");
        if (ws.readyState === WebSocket.OPEN) ws.close();
      }, 15000);
    } else {
      ws.close();
    }
  }
  drawWaveform(0);
}

async function handleAudioUpload(file) {
  if (!file) return;
  setSessionState("Transcribing file...", "warn");
  const formData = new FormData();
  formData.append("file", file);
  formData.append("language_mode", els.languageModeSelect.value);

  try {
    const res = await fetch("/api/transcribe/file", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload transcription failed");

    if (data.language) state.detectedLangs.add(data.language);
    if (data.engine) state.currentEngine = data.engine;

    const segs = (data.segments || []).map((s) => ({
      speaker: "Speaker",
      text: s.text,
      language: s.language || data.language || "",
      start_time: s.start || 0,
      end_time: s.end || 0,
      confidence: s.confidence ?? null,
    }));

    if (segs.length) {
      state.liveSegments.push(...segs);
    } else if (data.text) {
      state.liveSegments.push({
        speaker: "Speaker",
        text: data.text,
        language: data.language || "",
        start_time: 0,
        end_time: 0,
        confidence: data.confidence ?? null,
      });
    }

    renderLiveSegments();
    syncTranscriptTextarea();
    if (!els.liveTitleInput.value.trim()) {
      els.liveTitleInput.value = file.name.replace(/\.[^.]+$/, "");
    }
    showToast(`Transcribed ${file.name}`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    setSessionState("Idle");
    els.audioFileInput.value = "";
  }
}

async function saveLiveTranscript() {
  const text = els.liveTranscriptInput.value.trim();
  if (!text) {
    showToast("Speak or enter some text before saving.", true);
    return;
  }

  const lastEnd = state.liveSegments.length
    ? state.liveSegments[state.liveSegments.length - 1].end_time
    : 0;
  const elapsedSec = state.recordStartedAt && lastEnd === 0
    ? Math.max(0, (Date.now() - state.recordStartedAt) / 1000)
    : lastEnd;

  const payload = {
    title: els.liveTitleInput.value.trim() || null,
    text,
    language_mode: els.languageModeSelect.value,
    detected_languages: Array.from(state.detectedLangs).join(", "),
    duration_seconds: Number(elapsedSec.toFixed(2)),
    engine: state.currentEngine,
    notes: els.liveNotesInput.value.trim(),
    segments: state.liveSegments,
  };

  try {
    const res = await fetch("/api/transcriptions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to save transcription");

    showToast("Saved transcription to database!");
    clearLiveSession();
    await Promise.all([fetchTranscriptions(), fetchStats()]);
  } catch (err) {
    showToast(err.message, true);
  }
}

function clearLiveSession() {
  state.liveSegments = [];
  state.detectedLangs.clear();
  state.recordStartedAt = 0;
  els.liveTimer.textContent = "00:00";
  els.partialBox.textContent = "";
  els.partialBox.classList.remove("visible");
  els.liveTranscriptInput.value = "";
  els.liveTitleInput.value = "";
  els.liveNotesInput.value = "";
  renderLiveSegments();
}

async function playTTS(text) {
  const cleaned = (text || "").trim();
  if (!cleaned) {
    showToast("Nothing to read aloud.", true);
    return;
  }

  try {
    const res = await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleaned,
        voice: els.ttsVoiceSelect.value || "auto",
      }),
    });
    if (!res.ok) throw new Error("Server TTS unavailable");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    els.ttsAudioPlayer.src = url;
    await els.ttsAudioPlayer.play();
    const usedVoice = res.headers.get("X-TTS-Voice") || "neural";
    showToast(`Playing TTS (${usedVoice})`);
  } catch (_err) {
    // Graceful browser Web Speech API fallback
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(cleaned);
      utter.lang = /[\u0900-\u097F]/.test(cleaned) ? "hi-IN" : "en-IN";
      window.speechSynthesis.speak(utter);
      showToast("Playing via browser SpeechSynthesis fallback");
    } else {
      showToast("Text-to-Speech failed", true);
    }
  }
}

function openCrudModal(record = null) {
  if (record) {
    els.crudModalTitle.textContent = "Edit Transcription";
    els.modalRecordId.value = String(record.id);
    els.modalTitleInput.value = record.title || "";
    els.modalLanguageModeInput.value = record.language_mode || "hi-en";
    els.modalDetectedLangsInput.value = record.detected_languages || "";
    els.modalTextInput.value = record.text || "";
    els.modalNotesInput.value = record.notes || "";
  } else {
    els.crudModalTitle.textContent = "New Transcription Note";
    els.modalRecordId.value = "";
    els.modalTitleInput.value = "";
    els.modalLanguageModeInput.value = "hi-en";
    els.modalDetectedLangsInput.value = "";
    els.modalTextInput.value = "";
    els.modalNotesInput.value = "";
  }
  els.crudModalBackdrop.classList.add("open");
}

function closeCrudModal() {
  els.crudModalBackdrop.classList.remove("open");
}

async function handleModalSubmit(e) {
  e.preventDefault();
  const id = els.modalRecordId.value.trim();
  const payload = {
    title: els.modalTitleInput.value.trim(),
    language_mode: els.modalLanguageModeInput.value,
    detected_languages: els.modalDetectedLangsInput.value.trim(),
    text: els.modalTextInput.value.trim(),
    notes: els.modalNotesInput.value.trim(),
  };

  try {
    const res = await fetch(id ? `/api/transcriptions/${id}` : "/api/transcriptions", {
      method: id ? "PATCH" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Save failed");
    closeCrudModal();
    showToast(id ? "Transcription updated" : "Transcription created");
    await Promise.all([fetchTranscriptions(), fetchStats()]);
  } catch (err) {
    showToast(err.message, true);
  }
}

async function handleHistoryAction(e) {
  const btn = e.target.closest("button[data-action]");
  if (!btn) return;

  const action = btn.dataset.action;
  const id = btn.dataset.id;

  if (action === "delete") {
    if (!confirm("Delete this transcription permanently?")) return;
    const res = await fetch(`/api/transcriptions/${id}`, { method: "DELETE" });
    if (res.ok) {
      showToast("Transcription deleted");
      await Promise.all([fetchTranscriptions(), fetchStats()]);
    } else {
      showToast("Failed to delete transcription", true);
    }
  } else if (action === "pin") {
    const currentlyPinned = btn.dataset.pinned === "true";
    const res = await fetch(`/api/transcriptions/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_pinned: !currentlyPinned }),
    });
    if (res.ok) {
      await Promise.all([fetchTranscriptions(), fetchStats()]);
    }
  } else if (action === "edit") {
    const res = await fetch(`/api/transcriptions/${id}`);
    if (res.ok) {
      const record = await res.json();
      openCrudModal(record);
    }
  } else if (action === "tts") {
    const res = await fetch(`/api/transcriptions/${id}`);
    if (res.ok) {
      const record = await res.json();
      await playTTS(record.text);
    }
  } else if (action === "export-txt") {
    window.open(`/api/transcriptions/${id}/export?fmt=txt`, "_blank");
  } else if (action === "export-srt") {
    window.open(`/api/transcriptions/${id}/export?fmt=srt`, "_blank");
  }
}

// Event Wiring
els.recordBtn.addEventListener("click", () => {
  if (state.isRecording) stopRecording(true);
  else startRecording();
});

els.languageModeSelect.addEventListener("change", () => {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({ type: "config", language_mode: els.languageModeSelect.value })
    );
  }
});

els.uploadBtn.addEventListener("click", () => els.audioFileInput.click());
els.audioFileInput.addEventListener("change", (e) => handleAudioUpload(e.target.files[0]));
els.clearLiveBtn.addEventListener("click", clearLiveSession);
els.saveLiveBtn.addEventListener("click", saveLiveTranscript);
els.ttsLiveBtn.addEventListener("click", () => playTTS(els.liveTranscriptInput.value));

els.searchInput.addEventListener("input", () => {
  clearTimeout(state.searchDebounce);
  state.searchDebounce = setTimeout(fetchTranscriptions, 250);
});
els.filterLanguageSelect.addEventListener("change", fetchTranscriptions);
els.filterPinnedBtn.addEventListener("click", () => {
  state.pinnedOnly = !state.pinnedOnly;
  els.filterPinnedBtn.dataset.active = String(state.pinnedOnly);
  els.filterPinnedBtn.classList.toggle("btn-primary", state.pinnedOnly);
  fetchTranscriptions();
});
els.refreshHistoryBtn.addEventListener("click", () => {
  fetchTranscriptions();
  fetchStats();
});
els.historyList.addEventListener("click", handleHistoryAction);

els.openNewModalBtn.addEventListener("click", () => openCrudModal(null));
els.closeModalBtn.addEventListener("click", closeCrudModal);
els.cancelModalBtn.addEventListener("click", closeCrudModal);
els.crudModalBackdrop.addEventListener("click", (e) => {
  if (e.target === els.crudModalBackdrop) closeCrudModal();
});
els.crudModalForm.addEventListener("submit", handleModalSubmit);

// Initial Boot
drawWaveform(0);
fetchStatus();
fetchStats();
fetchTranscriptions();
