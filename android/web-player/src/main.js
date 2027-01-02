import "./style.css";
import { AudioPlayerEngine } from "./audio.js";
import { ExsurgeRenderer, VerovioRenderer } from "./renderers.js";
import { StandaloneDemoSession } from "./demo.js";

const el = {
  title: document.getElementById("score-title"),
  meta: document.getElementById("score-meta"),
  btnViewModern: document.getElementById("btn-view-modern"),
  btnViewChant: document.getElementById("btn-view-chant"),
  btnEditToggle: document.getElementById("btn-edit-toggle"),
  standaloneControls: document.getElementById("standalone-controls"),
  btnDemoSwitch: document.getElementById("btn-demo-switch"),
  btnThemeToggle: document.getElementById("btn-theme-toggle"),
  tracksWrap: document.getElementById("tracks-wrap"),
  btnTracks: document.getElementById("btn-tracks"),
  tracksLabel: document.getElementById("tracks-label"),
  tracksPanel: document.getElementById("tracks-panel"),
  tracksList: document.getElementById("tracks-list"),
  tracksFooter: document.getElementById("tracks-footer"),
  btnUnmuteAll: document.getElementById("btn-unmute-all"),
  viewport: document.getElementById("score-viewport"),
  verovioContainer: document.getElementById("verovio-container"),
  exsurgeContainer: document.getElementById("exsurge-container"),
  emptyState: document.getElementById("empty-state"),
  srStatus: document.getElementById("sr-status"),
  editPanel: document.getElementById("edit-panel"),
  editLabel: document.getElementById("edit-selection-label"),
  btnEditClose: document.getElementById("btn-edit-close"),
  lyricInput: document.getElementById("lyric-input"),
  btnPlay: document.getElementById("btn-play"),
  btnStop: document.getElementById("btn-stop"),
  scrubber: document.getElementById("scrubber"),
  timeDisplay: document.getElementById("time-display"),
  tempoSelect: document.getElementById("tempo-select"),
  audioBadge: document.getElementById("audio-badge"),
};

const state = {
  payload: null,
  viewMode: "modern", // "modern" | "chant"
  selectedEventId: null,
  editOpen: false,
  mutedVoices: new Set(),
  soloVoice: null,
  chordsMuted: false,
  followRepeats: true,
  isDark: null,
  rafId: null,
  scrubbing: false,
  lastAutoScrollMs: 0,
};

const verovioRenderer = new VerovioRenderer(el.verovioContainer);
const exsurgeRenderer = new ExsurgeRenderer(el.exsurgeContainer);
const demoSession = new StandaloneDemoSession();

const audio = new AudioPlayerEngine({
  onEnded: () => {
    syncTransportUi();
    getActiveRenderer().setPlayingIds([], { autoScroll: false });
    el.scrubber.value = "0";
    updateTimeLabel(0, audio.durationMs);
  },
  onEngineChange: (label) => {
    el.audioBadge.textContent = label;
  },
});

function announce(msg) {
  el.srStatus.textContent = msg;
}

function getActiveRenderer() {
  return state.viewMode === "chant" ? exsurgeRenderer : verovioRenderer;
}

function parsePayload(payloadOrJsonStr) {
  if (typeof payloadOrJsonStr === "string") {
    return JSON.parse(payloadOrJsonStr);
  }
  return payloadOrJsonStr;
}

function formatMs(ms) {
  const totalSec = Math.max(0, Math.floor((ms || 0) / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

function updateTimeLabel(curMs, durMs) {
  el.timeDisplay.textContent = `${formatMs(curMs)} / ${formatMs(durMs)}`;
}

function getVoice0NoteIds(payload) {
  if (!payload?.events) return [];
  return Object.values(payload.events)
    .filter((ev) => ev.voice === 0 && ev.kind === "note")
    .sort((a, b) => a.measure - b.measure || a.event - b.event)
    .map((ev) => ev.id);
}

function getActiveTimemap() {
  const p = state.payload;
  if (!p) return [];
  if (!state.followRepeats && Array.isArray(p.timemap_no_repeats)) {
    return p.timemap_no_repeats;
  }
  return Array.isArray(p.timemap) ? p.timemap : [];
}

function getAudioPayloadForCurrentMode(payload) {
  if (!payload) return payload;
  if (!state.followRepeats && payload.midi_b64_no_repeats) {
    return {
      ...payload,
      midi_b64: payload.midi_b64_no_repeats,
      timemap: payload.timemap_no_repeats || payload.timemap,
      chord_timemap: payload.chord_timemap_no_repeats || payload.chord_timemap,
    };
  }
  return payload;
}

function renderVoiceChips() {
  const voices = state.payload?.voices || [];
  const hasChords = Boolean(state.payload?.has_chords && state.payload?.chord_channel != null);
  const hasRepeats = Boolean(state.payload?.has_repeats);
  if (voices.length <= 1 && !hasChords && !hasRepeats) {
    el.tracksWrap.hidden = true;
    el.tracksList.replaceChildren();
    el.tracksFooter.hidden = true;
    return;
  }
  el.tracksWrap.hidden = false;

  const totalTracks = voices.length + (hasChords ? 1 : 0);
  const mutedCount = state.mutedVoices.size + (hasChords && state.chordsMuted ? 1 : 0);
  const activeCount = totalTracks - mutedCount;
  const baseLabel = voices.length > 1 ? "Voices" : "Tracks";
  el.tracksLabel.textContent = mutedCount > 0 ? `${baseLabel} ${activeCount}/${totalTracks}` : baseLabel;
  el.btnTracks.classList.toggle("has-muted", mutedCount > 0 || (hasRepeats && !state.followRepeats));
  el.tracksFooter.hidden = mutedCount === 0;

  const frag = document.createDocumentFragment();
  for (const v of voices) {
    const row = document.createElement("div");
    row.className = "track-row";

    const isMuted = state.mutedVoices.has(v.index);
    const isSolo = state.soloVoice === v.index;
    const labelText = (v.label || "").trim() || (voices.length === 1 ? "Melody" : `Voice ${v.index + 1}`);
    const displayLabel = labelText.charAt(0).toUpperCase() + labelText.slice(1);

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "track-toggle";
    btn.classList.toggle("is-muted", isMuted);
    btn.classList.toggle("is-solo", isSolo);
    btn.textContent = displayLabel;
    btn.setAttribute("aria-pressed", String(!isMuted));
    btn.addEventListener("click", () => toggleMuteVoice(v.index));
    row.appendChild(btn);

    if (voices.length > 1) {
      const soloBtn = document.createElement("button");
      soloBtn.type = "button";
      soloBtn.className = "track-solo-btn";
      soloBtn.textContent = "Solo";
      soloBtn.setAttribute("aria-pressed", String(isSolo));
      soloBtn.setAttribute("aria-label", `Solo ${displayLabel}`);
      soloBtn.addEventListener("click", () => toggleSoloVoice(v.index));
      row.appendChild(soloBtn);
    }

    frag.appendChild(row);
  }

  if (hasChords) {
    const hr = document.createElement("hr");
    hr.className = "tracks-divider";
    hr.setAttribute("aria-hidden", "true");
    frag.appendChild(hr);

    const row = document.createElement("div");
    row.className = "track-row";
    const cbtn = document.createElement("button");
    cbtn.type = "button";
    cbtn.className = "track-toggle";
    cbtn.classList.toggle("is-muted", state.chordsMuted);
    cbtn.textContent = "Chords";
    cbtn.setAttribute("aria-pressed", String(!state.chordsMuted));
    cbtn.addEventListener("click", () => {
      state.chordsMuted = !state.chordsMuted;
      renderVoiceChips();
      syncAudioVoiceMutes();
    });
    row.appendChild(cbtn);
    frag.appendChild(row);
  }

  if (hasRepeats) {
    const hr = document.createElement("hr");
    hr.className = "tracks-divider";
    hr.setAttribute("aria-hidden", "true");
    frag.appendChild(hr);

    const row = document.createElement("div");
    row.className = "track-row";
    const rbtn = document.createElement("button");
    rbtn.type = "button";
    rbtn.className = "track-toggle";
    rbtn.classList.toggle("is-muted", !state.followRepeats);
    rbtn.textContent = "Follow repeats";
    rbtn.setAttribute("aria-pressed", String(state.followRepeats));
    rbtn.addEventListener("click", () => {
      state.followRepeats = !state.followRepeats;
      const wasPlaying = audio.isPlaying;
      audio.stop();
      audio.loadScore(getAudioPayloadForCurrentMode(state.payload), { preserveTime: false });
      syncAudioVoiceMutes();
      updateScrubberFromTime(0);
      getActiveRenderer().setPlayingIds([], { autoScroll: false });
      renderVoiceChips();
      if (wasPlaying) {
        audio.play().then(syncTransportUi);
      } else {
        syncTransportUi();
      }
    });
    row.appendChild(rbtn);
    frag.appendChild(row);
  }

  el.tracksList.replaceChildren(frag);
}

function positionTracksPanelFallback() {
  if (CSS.supports("position-area", "block-end")) return;
  const r = el.btnTracks.getBoundingClientRect();
  const panelW = Math.min(240, window.innerWidth - 16);
  const left = Math.max(8, Math.min(r.right - panelW, window.innerWidth - panelW - 8));
  el.tracksPanel.style.left = `${Math.round(left)}px`;
  el.tracksPanel.style.top = `${Math.round(r.bottom + 4)}px`;
}

function syncAudioVoiceMutes() {
  const voices = state.payload?.voices || [];
  for (const v of voices) {
    audio.setChannelMuted(v.channel, state.mutedVoices.has(v.index));
  }
  if (state.payload?.has_chords && state.payload?.chord_channel != null) {
    audio.setChannelMuted(state.payload.chord_channel, state.chordsMuted);
  }
  if (state.viewMode === "modern") {
    verovioRenderer.applyVoiceMutes(state.mutedVoices);
  }
}

function toggleMuteVoice(voiceIdx) {
  state.soloVoice = null;
  if (state.mutedVoices.has(voiceIdx)) {
    state.mutedVoices.delete(voiceIdx);
  } else {
    state.mutedVoices.add(voiceIdx);
  }
  renderVoiceChips();
  syncAudioVoiceMutes();
}

function toggleSoloVoice(voiceIdx) {
  const voices = state.payload?.voices || [];
  if (state.soloVoice === voiceIdx) {
    state.soloVoice = null;
    state.mutedVoices.clear();
  } else {
    state.soloVoice = voiceIdx;
    state.mutedVoices.clear();
    for (const v of voices) {
      if (v.index !== voiceIdx) state.mutedVoices.add(v.index);
    }
  }
  renderVoiceChips();
  syncAudioVoiceMutes();
}

function updateHeaderMeta() {
  const p = state.payload;
  if (!p) {
    el.title.textContent = "No score loaded";
    el.meta.textContent = "";
    return;
  }
  el.title.textContent = p.title || "Untitled";
  el.title.title = p.title || "Untitled";
  const parts = [];
  if (p.key) parts.push(p.key);
  if (p.meter) parts.push(p.meter);
  parts.push(p.notation === "chant" ? "Chant" : `${p.voices?.length || 1}v`);
  el.meta.textContent = parts.join(" · ");
}

function updateEditSelectionInfo() {
  const id = state.selectedEventId;
  const ev = id ? state.payload?.events?.[id] : null;
  if (!ev) {
    el.editLabel.textContent = "Tap a note to edit";
    el.lyricInput.value = "";
    for (const b of el.editPanel.querySelectorAll(".dur-btn, [data-op='toggle-dot']")) {
      b.setAttribute("aria-pressed", "false");
    }
    return;
  }
  const pitchText = ev.kind === "note" ? ev.pitch : "Rest";
  const chordTag = ev.chord ? ` · [${ev.chord}]` : "";
  el.editLabel.textContent = `${ev.voice_label || "Voice"} · m.${ev.measure + 1} · ${pitchText} (${ev.duration})${chordTag}`;
  el.lyricInput.value = ev.lyrics?.[0] || "";
  for (const b of el.editPanel.querySelectorAll(".dur-btn")) {
    b.setAttribute("aria-pressed", String(b.dataset.dur === ev.duration));
  }
  const dotBtn = el.editPanel.querySelector('[data-op="toggle-dot"]');
  if (dotBtn) dotBtn.setAttribute("aria-pressed", String((ev.dots || 0) > 0));
}

function selectNote(eventId, { seek = false, openEdit = false, notifyKotlin = true } = {}) {
  state.selectedEventId = eventId;
  verovioRenderer.setSelected(eventId);
  exsurgeRenderer.setSelected(eventId);
  updateEditSelectionInfo();

  if (openEdit) {
    setEditOpen(true);
  }

  const ev = eventId ? state.payload?.events?.[eventId] : null;
  if (notifyKotlin && eventId) {
    const bboxJson = JSON.stringify(ev?.source?.bbox ?? null);
    try {
      window.AndroidBridge?.onNoteSelected?.(eventId, bboxJson);
    } catch (err) {
      console.warn("AndroidBridge.onNoteSelected error:", err);
    }
  }

  if (seek && eventId) {
    const row = getActiveTimemap().find((r) => r.id === eventId);
    if (row) {
      audio.seekMs(row.start_ms);
      updateScrubberFromTime(row.start_ms);
      if (!audio.isPlaying && ev?.midi != null) {
        const ch = state.payload?.voices?.[ev.voice]?.channel ?? 0;
        audio.auditionNote(ev.midi, ch);
      }
    }
  }
}

function setEditOpen(open) {
  state.editOpen = Boolean(open);
  el.editPanel.hidden = !state.editOpen;
  el.btnEditToggle.setAttribute("aria-pressed", String(state.editOpen));
  updateEditSelectionInfo();
}

function dispatchEdit(op) {
  if (!state.payload) return;
  const json = JSON.stringify(op);
  if (window.AndroidBridge?.applyEdit) {
    try {
      window.AndroidBridge.applyEdit(json);
    } catch (err) {
      console.error("AndroidBridge.applyEdit failed:", err);
    }
    return;
  }
  // Standalone browser fallback mutation
  const updated = demoSession.applyEdit(op);
  updateScore(updated);
  const ev = state.selectedEventId ? updated.events?.[state.selectedEventId] : null;
  if (ev?.midi != null && !audio.isPlaying && op.op !== "set_lyric") {
    const ch = updated.voices?.[ev.voice]?.channel ?? 0;
    audio.auditionNote(ev.midi, ch);
  }
}

async function renderCurrentView({ preserveScroll = false } = {}) {
  const p = state.payload;
  if (!p) {
    el.emptyState.hidden = false;
    el.verovioContainer.hidden = true;
    el.exsurgeContainer.hidden = true;
    return;
  }
  el.emptyState.hidden = true;
  const scrollTop = preserveScroll ? el.viewport.scrollTop : 0;
  const width = Math.max(300, el.viewport.clientWidth - 20);

  const isChant = state.viewMode === "chant";
  el.btnViewModern.setAttribute("aria-pressed", String(!isChant));
  el.btnViewChant.setAttribute("aria-pressed", String(isChant));
  el.verovioContainer.hidden = isChant;
  el.exsurgeContainer.hidden = !isChant;

  const handlers = {
    containerWidth: width,
    onTapNote: (id) => selectNote(id, { seek: true }),
    onHoldNote: (id) => selectNote(id, { seek: false, openEdit: true }),
  };

  if (isChant) {
    await exsurgeRenderer.render(p.gabc, {
      ...handlers,
      voice0NoteIds: getVoice0NoteIds(p),
    });
    exsurgeRenderer.setSelected(state.selectedEventId);
  } else {
    await verovioRenderer.render(p.musicxml, handlers);
    verovioRenderer.applyVoiceMutes(state.mutedVoices);
    verovioRenderer.setSelected(state.selectedEventId);
  }

  if (preserveScroll) {
    el.viewport.scrollTop = scrollTop;
  }
}

function syncTempoSelect(bpm) {
  const val = String(Math.round(bpm || 100));
  let matched = false;
  for (const opt of el.tempoSelect.options) {
    if (opt.value === val) {
      opt.selected = true;
      matched = true;
      break;
    }
  }
  if (!matched) {
    const opt = new Option(`${val}♩`, val, true, true);
    el.tempoSelect.add(opt);
  }
}

async function loadScore(payloadOrJsonStr) {
  const payload = parsePayload(payloadOrJsonStr);
  audio.stop();
  state.payload = payload;
  state.mutedVoices.clear();
  state.soloVoice = null;
  state.selectedEventId = null;
  state.viewMode = payload.notation === "chant" ? "chant" : "modern";

  updateHeaderMeta();
  renderVoiceChips();
  syncTempoSelect(payload.tempo_bpm || 100);
  audio.loadScore(getAudioPayloadForCurrentMode(payload), { preserveTime: false });
  syncAudioVoiceMutes();
  updateScrubberFromTime(0);
  updateEditSelectionInfo();
  await renderCurrentView({ preserveScroll: false });
  announce(`Loaded ${payload.title || "score"}`);
}

async function updateScore(payloadOrJsonStr) {
  const payload = parsePayload(payloadOrJsonStr);
  state.payload = payload;
  updateHeaderMeta();
  renderVoiceChips();
  audio.loadScore(getAudioPayloadForCurrentMode(payload), { preserveTime: true });
  syncAudioVoiceMutes();

  if (state.selectedEventId && !payload.events?.[state.selectedEventId]) {
    state.selectedEventId = null;
  }
  updateEditSelectionInfo();
  await renderCurrentView({ preserveScroll: true });
}

function setTheme(isDark) {
  state.isDark = Boolean(isDark);
  const root = document.documentElement;
  root.dataset.theme = state.isDark ? "dark" : "light";
  el.btnThemeToggle?.setAttribute("aria-pressed", String(state.isDark));
}

function updateScrubberFromTime(ms) {
  const dur = audio.durationMs || 0;
  if (!state.scrubbing) {
    el.scrubber.value = dur > 0 ? String(Math.round((ms / dur) * 1000)) : "0";
  }
  updateTimeLabel(ms, dur);
}

function syncTransportUi() {
  el.btnPlay.textContent = audio.isPlaying ? "⏸" : "▶";
  el.btnPlay.setAttribute("aria-label", audio.isPlaying ? "Pause" : "Play");
  if (audio.isPlaying && !state.rafId) {
    startPlaybackLoop();
  } else if (!audio.isPlaying && state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
}

function startPlaybackLoop() {
  const frame = () => {
    if (!audio.isPlaying) {
      state.rafId = null;
      return;
    }
    const nowMs = audio.getCurrentTimeMs();
    updateScrubberFromTime(nowMs);

    const activeIds = [];
    const tmap = getActiveTimemap();
    for (const row of tmap) {
      if (row.kind !== "note") continue;
      if (state.mutedVoices.has(row.voice)) continue;
      if (row.start_ms <= nowMs && nowMs <= row.end_ms) {
        activeIds.push(row.id);
      }
    }

    const nowPerf = performance.now();
    const shouldScroll = nowPerf - state.lastAutoScrollMs > 450;
    if (shouldScroll && activeIds.length > 0) {
      state.lastAutoScrollMs = nowPerf;
    }
    getActiveRenderer().setPlayingIds(activeIds, { autoScroll: shouldScroll });

    state.rafId = requestAnimationFrame(frame);
  };
  state.rafId = requestAnimationFrame(frame);
}

function wireUiEvents() {
  el.btnViewModern.addEventListener("click", () => {
    if (state.viewMode === "modern") return;
    state.viewMode = "modern";
    renderCurrentView({ preserveScroll: false });
  });

  el.btnViewChant.addEventListener("click", () => {
    if (state.viewMode === "chant") return;
    state.viewMode = "chant";
    renderCurrentView({ preserveScroll: false });
  });

  el.btnEditToggle.addEventListener("click", () => setEditOpen(!state.editOpen));
  el.btnEditClose.addEventListener("click", () => setEditOpen(false));

  // Long-press on the score title requests the native Rename Score dialog
  let titleHoldTimer = null;
  const clearTitleHold = () => {
    if (titleHoldTimer !== null) {
      clearTimeout(titleHoldTimer);
      titleHoldTimer = null;
    }
  };
  el.title.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    clearTitleHold();
    titleHoldTimer = window.setTimeout(() => {
      titleHoldTimer = null;
      try {
        window.AndroidBridge?.onRequestRename?.();
      } catch (err) {
        console.warn("AndroidBridge.onRequestRename error:", err);
      }
    }, 450);
  });
  el.title.addEventListener("pointerup", clearTitleHold);
  el.title.addEventListener("pointercancel", clearTitleHold);
  el.title.addEventListener("pointerleave", clearTitleHold);

  // Voices & Chords popover dropdown (native Popover API + fallback for older WebViews)
  const supportsPopover = Object.hasOwn(HTMLElement.prototype, "popover");
  if (supportsPopover) {
    el.tracksPanel.addEventListener("toggle", (e) => {
      const open = e.newState === "open";
      el.btnTracks.setAttribute("aria-expanded", String(open));
      if (open) positionTracksPanelFallback();
    });
  } else {
    el.btnTracks.addEventListener("click", (e) => {
      e.stopPropagation();
      const next = !el.tracksPanel.classList.contains("is-open");
      el.tracksPanel.classList.toggle("is-open", next);
      el.btnTracks.setAttribute("aria-expanded", String(next));
      if (next) positionTracksPanelFallback();
    });
    document.addEventListener("click", (e) => {
      if (!el.tracksWrap.contains(e.target)) {
        el.tracksPanel.classList.remove("is-open");
        el.btnTracks.setAttribute("aria-expanded", "false");
      }
    });
  }

  el.btnUnmuteAll.addEventListener("click", () => {
    state.mutedVoices.clear();
    state.soloVoice = null;
    state.chordsMuted = false;
    renderVoiceChips();
    syncAudioVoiceMutes();
  });

  // Follow system color-scheme changes automatically when no explicit override was set
  const darkMql = window.matchMedia?.("(prefers-color-scheme: dark)");
  darkMql?.addEventListener?.("change", (ev) => {
    if (state.isDark === null) {
      document.documentElement.dataset.theme = ev.matches ? "dark" : "light";
    }
  });

  el.btnPlay.addEventListener("click", async () => {
    if (audio.isPlaying) {
      audio.pause();
    } else {
      await audio.play();
    }
    syncTransportUi();
  });

  el.btnStop.addEventListener("click", () => {
    audio.stop();
    syncTransportUi();
    updateScrubberFromTime(0);
    getActiveRenderer().setPlayingIds([], { autoScroll: false });
  });

  el.scrubber.addEventListener("input", () => {
    state.scrubbing = true;
    const frac = Number(el.scrubber.value) / 1000;
    const targetMs = frac * (audio.durationMs || 0);
    updateTimeLabel(targetMs, audio.durationMs);
  });

  el.scrubber.addEventListener("change", () => {
    const frac = Number(el.scrubber.value) / 1000;
    const targetMs = frac * (audio.durationMs || 0);
    audio.seekMs(targetMs);
    state.scrubbing = false;
    updateTimeLabel(targetMs, audio.durationMs);
  });

  el.tempoSelect.addEventListener("change", () => {
    const bpm = Number(el.tempoSelect.value);
    audio.setTempoBpm(bpm);
  });

  el.editPanel.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-op]");
    if (!btn) return;
    const opName = btn.dataset.op;
    const eid = state.selectedEventId;
    if (!eid) {
      announce("Tap a note first to edit");
      return;
    }
    switch (opName) {
      case "pitch-up":
        dispatchEdit({ op: "nudge_pitch", event_id: eid, diatonic_steps: 1 });
        break;
      case "pitch-down":
        dispatchEdit({ op: "nudge_pitch", event_id: eid, diatonic_steps: -1 });
        break;
      case "acc-sharp":
        dispatchEdit({ op: "set_accidental", event_id: eid, alter: 1 });
        break;
      case "acc-natural":
        dispatchEdit({ op: "set_accidental", event_id: eid, alter: 0 });
        break;
      case "acc-flat":
        dispatchEdit({ op: "set_accidental", event_id: eid, alter: -1 });
        break;
      case "dur":
        dispatchEdit({ op: "set_duration", event_id: eid, duration: btn.dataset.dur });
        break;
      case "toggle-dot":
        dispatchEdit({ op: "toggle_dot", event_id: eid });
        break;
      case "set-lyric":
        dispatchEdit({ op: "set_lyric", event_id: eid, text: el.lyricInput.value });
        break;
      case "insert-after":
        dispatchEdit({
          op: "insert_note",
          after_event_id: eid,
          pitch: state.payload?.events?.[eid]?.pitch || "G4",
          duration: state.payload?.events?.[eid]?.duration || "1/4",
        });
        break;
      case "delete-event":
        dispatchEdit({ op: "delete_event", event_id: eid });
        break;
    }
  });

  el.lyricInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && state.selectedEventId) {
      dispatchEdit({ op: "set_lyric", event_id: state.selectedEventId, text: el.lyricInput.value });
    }
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if (!state.payload) return;
    clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => renderCurrentView({ preserveScroll: true }), 180);
  });

  if (!window.AndroidBridge) {
    el.standaloneControls.hidden = false;
    el.btnDemoSwitch.addEventListener("click", () => {
      const next = demoSession.activeKey === "satb" ? "chant" : "satb";
      el.btnDemoSwitch.textContent = next === "satb" ? "Demo: SATB" : "Demo: Chant";
      loadScore(demoSession.getPayload(next));
    });
    el.btnThemeToggle.addEventListener("click", () => {
      const currentlyDark =
        state.isDark !== null
          ? state.isDark
          : window.matchMedia("(prefers-color-scheme: dark)").matches;
      setTheme(!currentlyDark);
    });
  }
}

window.MusicApp = {
  loadScore,
  updateScore,
  setTheme,
  selectNote: (id) => selectNote(id, { seek: true, notifyKotlin: false }),
  togglePlay: () => el.btnPlay.click(),
  stop: () => el.btnStop.click(),
  getState: () => ({
    title: state.payload?.title || null,
    notation: state.payload?.notation || null,
    viewMode: state.viewMode,
    selectedEventId: state.selectedEventId,
    mutedVoices: [...state.mutedVoices],
    audioMode: audio.mode,
    isPlaying: audio.isPlaying,
  }),
};

async function bootstrap() {
  wireUiEvents();

  try {
    await verovioRenderer.init();
  } catch (err) {
    console.error("Verovio init failed:", err);
  }

  // Warm up SpessaSynth / WebAudio in background; never block UI readiness
  audio.init().catch(() => {});

  if (!window.AndroidBridge) {
    await loadScore(demoSession.getPayload("satb"));
  } else {
    el.emptyState.hidden = false;
    try {
      window.AndroidBridge.onReady?.();
    } catch (err) {
      console.warn("AndroidBridge.onReady error:", err);
    }
  }
}

bootstrap();
