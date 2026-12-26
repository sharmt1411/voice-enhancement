(() => {
  const state = {
    activeTab: "presets",
    presets: [],
    modes: {},
    voices: {},
    selectedPresetId: null,
    uploadedFile: null,
    uploadedRefFile: null,
    recordedBlob: null,
    chunkMs: 256,
    history: [],
    activeRunId: null,
    mediaRecorder: null,
    recChunks: [],
    recTimer: null,
    recStartTs: 0,
    audioCtx: null,
    audioCache: new Map(), // url -> { blobUrl, arrayBuffer }
  };

  const el = {
    presetList: document.getElementById("presetList"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    selectedFileName: document.getElementById("selectedFileName"),
    customRefBox: document.getElementById("customRefBox"),
    refDropzone: document.getElementById("refDropzone"),
    refFileInput: document.getElementById("refFileInput"),
    selectedRefName: document.getElementById("selectedRefName"),
    recordBtn: document.getElementById("recordBtn"),
    recordBtnText: document.getElementById("recordBtnText"),
    recordStatus: document.getElementById("recordStatus"),
    recordPreview: document.getElementById("recordPreview"),
    voiceSelect: document.getElementById("voiceSelect"),
    voiceDesc: document.getElementById("voiceDesc"),
    modeSelect: document.getElementById("modeSelect"),
    modeDesc: document.getElementById("modeDesc"),
    chunkPills: document.getElementById("chunkPills"),
    convertBtn: document.getElementById("convertBtn"),
    convertBtnText: document.getElementById("convertBtnText"),
    errorBanner: document.getElementById("errorBanner"),
    stageTitle: document.getElementById("stageTitle"),
    stageSub: document.getElementById("stageSub"),
    emptyStage: document.getElementById("emptyStage"),
    tracksContainer: document.getElementById("tracksContainer"),
    waveIn: document.getElementById("waveIn"),
    waveOut: document.getElementById("waveOut"),
    audioIn: document.getElementById("audioIn"),
    audioOut: document.getElementById("audioOut"),
    audioRef: document.getElementById("audioRef"),
    refTrackCard: document.getElementById("refTrackCard"),
    outBadge: document.getElementById("outBadge"),
    playAbBtn: document.getElementById("playAbBtn"),
    downloadBtn: document.getElementById("downloadBtn"),
    historyPanel: document.getElementById("historyPanel"),
    historyList: document.getElementById("historyList"),
    mRtf: document.getElementById("mRtf"),
    mRtfHint: document.getElementById("mRtfHint"),
    mChunkMs: document.getElementById("mChunkMs"),
    mChunkTarget: document.getElementById("mChunkTarget"),
    mAudioS: document.getElementById("mAudioS"),
    mLookahead: document.getElementById("mLookahead"),
    mSampleDiff: document.getElementById("mSampleDiff"),
  };

  function showError(msg) {
    if (!msg) {
      el.errorBanner.textContent = "";
      el.errorBanner.classList.remove("visible");
      return;
    }
    el.errorBanner.textContent = msg;
    el.errorBanner.classList.add("visible");
  }

  function setChunkMs(ms) {
    state.chunkMs = ms;
    el.chunkPills.querySelectorAll(".chunk-pill").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.ms) === ms);
    });
  }

  // Tabs
  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.getElementById("panePresets").classList.toggle("active", tab === "presets");
      document.getElementById("paneUpload").classList.toggle("active", tab === "upload");
      document.getElementById("paneRecord").classList.toggle("active", tab === "record");
      showError("");
    });
  });

  // Chunk pills
  el.chunkPills.querySelectorAll(".chunk-pill").forEach((btn) => {
    btn.addEventListener("click", () => setChunkMs(Number(btn.dataset.ms)));
  });

  // Voice change
  if (el.voiceSelect) {
    el.voiceSelect.addEventListener("change", () => {
      const val = el.voiceSelect.value;
      const meta = state.voices[val];
      if (meta && el.voiceDesc) {
        el.voiceDesc.textContent = meta.desc;
      }
      if (el.customRefBox) {
        el.customRefBox.style.display = val === "custom_ref" ? "block" : "none";
      }
    });
  }

  function handleRefFileSelect(file) {
    state.uploadedRefFile = file;
    const kb = (file.size / 1024).toFixed(1);
    if (el.selectedRefName) {
      el.selectedRefName.textContent = `已选参考音色: ${file.name} (${kb} KB)`;
    }
    showError("");
  }

  if (el.refDropzone && el.refFileInput) {
    el.refDropzone.addEventListener("click", () => el.refFileInput.click());
    el.refDropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.refDropzone.classList.add("dragover");
    });
    el.refDropzone.addEventListener("dragleave", () => el.refDropzone.classList.remove("dragover"));
    el.refDropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.refDropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleRefFileSelect(e.dataTransfer.files[0]);
      }
    });
    el.refFileInput.addEventListener("change", () => {
      if (el.refFileInput.files && el.refFileInput.files[0]) {
        handleRefFileSelect(el.refFileInput.files[0]);
      }
    });
  }

  // Mode change
  el.modeSelect.addEventListener("change", () => {
    const meta = state.modes[el.modeSelect.value];
    if (meta) {
      el.modeDesc.textContent = meta.desc;
      if (meta.default_chunk_ms) setChunkMs(meta.default_chunk_ms);
    }
  });

  // File upload
  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  });
  el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
  el.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  });
  el.fileInput.addEventListener("change", () => {
    if (el.fileInput.files && el.fileInput.files[0]) {
      handleFileSelect(el.fileInput.files[0]);
    }
  });

  function handleFileSelect(file) {
    state.uploadedFile = file;
    const kb = (file.size / 1024).toFixed(1);
    el.selectedFileName.textContent = `已选择: ${file.name} (${kb} KB)`;
    showError("");
  }

  // Microphone recorder
  el.recordBtn.addEventListener("click", async () => {
    if (state.mediaRecorder && state.mediaRecorder.state === "recording") {
      state.mediaRecorder.stop();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("当前浏览器环境不支持麦克风录音，请使用“内置样例”或“上传音频”。");
      return;
    }
    try {
      showError("");
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      state.mediaRecorder = mr;
      state.recChunks = [];
      mr.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.recChunks.push(e.data);
      };
      mr.onstop = () => {
        clearInterval(state.recTimer);
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(state.recChunks, { type: mr.mimeType || "audio/webm" });
        state.recordedBlob = blob;
        el.recordBtn.classList.remove("recording");
        el.recordBtnText.textContent = "重新录制气声";
        const sec = ((Date.now() - state.recStartTs) / 1000).toFixed(1);
        el.recordStatus.textContent = `录音完成 (${sec}s)，可点击下方按钮转换`;
        el.recordPreview.src = URL.createObjectURL(blob);
        el.recordPreview.style.display = "block";
      };
      mr.start();
      state.recStartTs = Date.now();
      el.recordBtn.classList.add("recording");
      el.recordBtnText.textContent = "停止录音";
      el.recordStatus.textContent = "正在录音 0.0s ...";
      state.recTimer = setInterval(() => {
        const sec = ((Date.now() - state.recStartTs) / 1000).toFixed(1);
        el.recordStatus.textContent = `正在录音 ${sec}s ...`;
      }, 100);
    } catch (err) {
      showError("无法访问麦克风：" + err.message);
    }
  });

  // Fetch audio once into a cached in-memory Blob URL (avoids browser Range/cache stalls over tunnels)
  async function fetchCachedAudio(audioUrl) {
    const cached = state.audioCache.get(audioUrl);
    if (cached) return cached;

    let lastErr = null;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const res = await fetch(audioUrl, { cache: "no-store" });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        if (!buf || buf.byteLength < 44) {
          throw new Error("返回的音频数据不完整");
        }
        const contentType = res.headers.get("content-type") || "audio/wav";
        const blobUrl = URL.createObjectURL(new Blob([buf], { type: contentType }));
        const entry = { blobUrl, arrayBuffer: buf };
        state.audioCache.set(audioUrl, entry);
        // Keep cache bounded
        if (state.audioCache.size > 24) {
          const oldestKey = state.audioCache.keys().next().value;
          const oldest = state.audioCache.get(oldestKey);
          if (oldest && oldest.blobUrl) URL.revokeObjectURL(oldest.blobUrl);
          state.audioCache.delete(oldestKey);
        }
        return entry;
      } catch (err) {
        lastErr = err;
        if (attempt === 0) await new Promise((r) => setTimeout(r, 250));
      }
    }
    throw lastErr || new Error("音频加载失败");
  }

  function resetAudioElement(audioEl) {
    audioEl.pause();
    audioEl.ontimeupdate = null;
    audioEl.onended = null;
    audioEl.removeAttribute("src");
    audioEl.load();
  }

  function clearCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 640;
    const h = canvas.clientHeight || 82;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    canvas.onclick = null;
  }

  async function renderWaveformFromBuffer(canvas, arrayBuffer, color, audioEl, runId) {
    try {
      if (!state.audioCtx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        state.audioCtx = new Ctx();
      }
      const decoded = await state.audioCtx.decodeAudioData(arrayBuffer.slice(0));
      if (state.activeRunId !== runId) return;
      const data = decoded.getChannelData(0);

      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 640;
      const h = canvas.clientHeight || 82;
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      const ctx = canvas.getContext("2d");

      const bars = Math.max(80, Math.floor(w / 2.5));
      const step = Math.max(1, Math.floor(data.length / bars));
      const peaks = new Float32Array(bars);
      let maxPk = 0.01;
      for (let i = 0; i < bars; i++) {
        let pk = 0;
        const start = i * step;
        const end = Math.min(data.length, start + step);
        for (let j = start; j < end; j++) {
          const v = Math.abs(data[j]);
          if (v > pk) pk = v;
        }
        peaks[i] = pk;
        if (pk > maxPk) maxPk = pk;
      }

      const render = (progress = 0) => {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const mid = h / 2;
        const barW = w / bars;

        // Center baseline
        ctx.strokeStyle = "#ece9e2";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, mid);
        ctx.lineTo(w, mid);
        ctx.stroke();

        for (let i = 0; i < bars; i++) {
          const norm = peaks[i] / maxPk;
          const bh = Math.max(2, norm * (h * 0.84));
          const x = i * barW;
          const isPlayed = progress > 0 && i / bars <= progress;
          ctx.fillStyle = isPlayed ? color : `${color}88`;
          ctx.fillRect(x, mid - bh / 2, Math.max(1.4, barW - 1), bh);
        }

        if (progress > 0 && progress < 1) {
          const px = progress * w;
          ctx.strokeStyle = "#1a1a1e";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(px, 0);
          ctx.lineTo(px, h);
          ctx.stroke();
        }
      };

      render(0);

      canvas.onclick = (ev) => {
        if (!audioEl.duration || !isFinite(audioEl.duration)) return;
        const rect = canvas.getBoundingClientRect();
        const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
        audioEl.currentTime = ratio * audioEl.duration;
        render(ratio);
      };

      audioEl.ontimeupdate = () => {
        if (!audioEl.duration || !isFinite(audioEl.duration)) return;
        render(audioEl.currentTime / audioEl.duration);
      };
      audioEl.onended = () => render(0);
    } catch (e) {
      // Ignore waveform decode failure; native Blob audio controls still work
    }
  }

  async function loadTrack(runId, audioUrl, audioEl, canvas, color, onBlobReady) {
    try {
      const entry = await fetchCachedAudio(audioUrl);
      if (state.activeRunId !== runId) return;
      audioEl.pause();
      audioEl.src = entry.blobUrl;
      audioEl.load();
      if (onBlobReady) onBlobReady(entry.blobUrl);
      if (canvas) {
        await renderWaveformFromBuffer(canvas, entry.arrayBuffer, color, audioEl, runId);
      }
    } catch (err) {
      if (state.activeRunId !== runId) return;
      // Fallback to direct URL if Blob fetch failed
      audioEl.src = audioUrl;
      audioEl.load();
      showError(`音频加载受阻，已尝试直连回退：${err.message || err}`);
    }
  }

  function renderRun(run) {
    const runId = run.run_id;
    state.activeRunId = runId;
    const m = run.metrics;

    el.mRtf.textContent = m.rtf.toFixed(3);
    el.mRtf.className = "metric-value " + (m.realtime_ok ? "ok" : "warn");
    el.mRtfHint.textContent = m.realtime_ok ? "满足实时 (< 1.0)" : "高于实时 (≥ 1.0)";
    el.mChunkMs.textContent = `${m.avg_chunk_ms.toFixed(1)} ms`;
    el.mChunkTarget.textContent = `步长 ${m.chunk_ms} ms`;
    el.mAudioS.textContent = `${m.audio_s.toFixed(2)} s`;
    el.mLookahead.textContent = `${m.algo_lookahead_ms.toFixed(0)} ms`;
    el.mSampleDiff.textContent = `${m.sample_diff} smp`;

    el.stageTitle.textContent = run.source_name;
    const vText = m.voice_label || m.voice || "studio_female";
    el.stageSub.textContent = `${vText} · ${m.mode_label} · 总耗时 ${(m.wall_ms / 1000).toFixed(2)} s`;
    el.outBadge.textContent = `voice=${m.voice || "studio_female"} · mode=${m.mode} · chunk=${m.chunk_ms}ms · RTF=${m.rtf.toFixed(3)}`;

    el.emptyStage.style.display = "none";
    el.tracksContainer.style.display = "block";
    el.playAbBtn.disabled = false;

    resetAudioElement(el.audioIn);
    resetAudioElement(el.audioOut);
    resetAudioElement(el.audioRef);
    clearCanvas(el.waveIn);
    clearCanvas(el.waveOut);

    el.downloadBtn.href = `${run.output_url}?download=1`;
    el.downloadBtn.download = `larynx_${m.voice || "v8"}_${m.mode}_${run.run_id}.wav`;
    el.downloadBtn.style.display = "inline-block";

    loadTrack(runId, run.input_url, el.audioIn, el.waveIn, "#c84b31");
    loadTrack(runId, run.output_url, el.audioOut, el.waveOut, "#0d7377", (blobUrl) => {
      el.downloadBtn.href = blobUrl;
    });

    if (run.reference_url) {
      el.refTrackCard.style.display = "block";
      loadTrack(runId, run.reference_url, el.audioRef, null, null);
    } else {
      el.refTrackCard.style.display = "none";
    }

    renderHistory();
  }

  function renderHistory() {
    if (state.history.length === 0) {
      el.historyPanel.style.display = "none";
      return;
    }
    el.historyPanel.style.display = "block";
    el.historyList.innerHTML = "";
    state.history.forEach((run) => {
      const row = document.createElement("div");
      row.className = "history-row" + (run.run_id === state.activeRunId ? " active" : "");
      const vTag = run.metrics.voice_short || run.metrics.voice || "studio_female";
      row.innerHTML = `
        <div class="history-main">${run.source_name}</div>
        <div class="history-meta">${vTag} · ${run.metrics.engine_version || ""} · ${run.metrics.chunk_ms}ms · RTF ${run.metrics.rtf.toFixed(3)} · ${run.metrics.audio_s.toFixed(2)}s</div>
      `;
      row.addEventListener("click", () => renderRun(run));
      el.historyList.appendChild(row);
    });
  }

  // A -> B sequential playback
  el.playAbBtn.addEventListener("click", () => {
    el.audioOut.pause();
    el.audioRef.pause();
    el.audioIn.currentTime = 0;
    el.audioOut.currentTime = 0;
    const onInEnd = () => {
      el.audioIn.removeEventListener("ended", onInEnd);
      el.audioOut.play().catch(() => {});
    };
    el.audioIn.addEventListener("ended", onInEnd);
    el.audioIn.play().catch(() => {});
  });

  // Convert
  el.convertBtn.addEventListener("click", async () => {
    showError("");
    const voiceVal = el.voiceSelect ? el.voiceSelect.value : "studio_female";
    const form = new FormData();
    form.append("mode", el.modeSelect.value);
    form.append("voice", voiceVal);
    form.append("chunk_ms", String(state.chunkMs));

    if (voiceVal === "custom_ref") {
      if (!state.uploadedRefFile) {
        showError("已选择“自定义参考音频”，请先上传一段 3–10 秒干净原声用于克隆目标音色。");
        return;
      }
      form.append("ref_file", state.uploadedRefFile, state.uploadedRefFile.name);
    }

    if (state.activeTab === "presets") {
      if (!state.selectedPresetId) {
        showError("请先选择一个内置测试样例。");
        return;
      }
      form.append("preset_id", state.selectedPresetId);
    } else if (state.activeTab === "upload") {
      if (!state.uploadedFile) {
        showError("请先上传一个音频文件。");
        return;
      }
      form.append("file", state.uploadedFile, state.uploadedFile.name);
    } else {
      if (!state.recordedBlob) {
        showError("请先使用麦克风录制一段气声。");
        return;
      }
      form.append("file", state.recordedBlob, "mic_recording.webm");
    }

    el.convertBtn.disabled = true;
    el.convertBtn.classList.add("loading");
    el.convertBtnText.textContent = "正在流式推理（首次加载模型需数秒）...";

    try {
      let res;
      if (state.activeTab === "presets" && voiceVal !== "custom_ref") {
        const qs = new URLSearchParams({
          preset_id: state.selectedPresetId,
          mode: el.modeSelect.value,
          voice: voiceVal,
          chunk_ms: String(state.chunkMs),
        });
        res = await fetch(`/api/convert_preset?${qs.toString()}`);
      } else {
        res = await fetch("/api/convert", { method: "POST", body: form });
      }
      const rawText = await res.text();
      let data = null;
      try {
        data = JSON.parse(rawText);
      } catch (_) {
        throw new Error(`服务返回异常 (HTTP ${res.status}): ${rawText.slice(0, 120)}`);
      }
      if (!res.ok) {
        throw new Error((data && data.detail) || `转换失败 (HTTP ${res.status})`);
      }
      state.history.unshift(data);
      if (state.history.length > 8) state.history.pop();
      renderRun(data);
    } catch (err) {
      showError(err.message || "请求失败，请检查后端服务状态。");
    } finally {
      el.convertBtn.disabled = false;
      el.convertBtn.classList.remove("loading");
      el.convertBtnText.textContent = "开始逐块流式转换";
    }
  });

  // Load presets on startup
  async function init() {
    try {
      const res = await fetch("/api/presets");
      const data = await res.json();
      state.presets = data.presets || [];
      state.modes = data.modes || {};
      state.voices = data.voices || {};

      el.presetList.innerHTML = "";
      state.presets.forEach((p, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "preset-item" + (idx === 0 ? " selected" : "");
        btn.dataset.id = p.id;
        btn.innerHTML = `
          <div class="preset-top">
            <span class="preset-title">${p.title}</span>
            <span class="preset-tag">${p.tag}</span>
          </div>
          <div class="preset-sub">${p.subtitle}</div>
        `;
        btn.addEventListener("click", () => {
          state.selectedPresetId = p.id;
          el.presetList.querySelectorAll(".preset-item").forEach((b) => {
            b.classList.toggle("selected", b.dataset.id === p.id);
          });
          showError("");
        });
        el.presetList.appendChild(btn);
      });
      if (state.presets.length > 0) {
        state.selectedPresetId = state.presets[0].id;
      }
    } catch (err) {
      el.presetList.innerHTML = `<div class="preset-sub">无法连接后端服务：${err.message}</div>`;
    }
  }

  init();
})();
