import { Sequencer, WorkletSynthesizer } from "spessasynth_lib";

function base64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes.buffer;
}

function coalesceTiedNotes(timemap) {
  const byVoice = new Map();
  for (const row of timemap || []) {
    if (row.kind !== "note" || row.midi == null) continue;
    const key = row.voice ?? 0;
    if (!byVoice.has(key)) byVoice.set(key, []);
    byVoice.get(key).push(row);
  }
  const spans = [];
  for (const [, list] of byVoice) {
    list.sort((a, b) => a.start_ms - b.start_ms);
    let active = null;
    for (const row of list) {
      if (active && row.tie_stop && row.midi === active.midi && Math.abs(row.start_ms - active.end_ms) <= 5) {
        active.end_ms = Math.max(active.end_ms, row.end_ms);
        if (!row.tie_start) {
          spans.push(active);
          active = null;
        }
        continue;
      }
      if (active) spans.push(active);
      const item = {
        id: row.id,
        channel: row.channel ?? 0,
        midi: row.midi,
        start_ms: row.start_ms,
        end_ms: row.end_ms,
      };
      if (row.tie_start) {
        active = item;
      } else {
        spans.push(item);
      }
    }
    if (active) spans.push(active);
  }
  spans.sort((a, b) => a.start_ms - b.start_ms);
  return spans;
}

function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

/**
 * Polyphonic WebAudio choir/organ synthesizer fallback when AudioWorklet or SF3 is unavailable.
 */
class WebAudioPolyFallback {
  constructor(onEnded) {
    this.onEnded = onEnded;
    this.ctx = null;
    this.master = null;
    this.spans = [];
    this.durationMs = 0;
    this.playing = false;
    this.posMs = 0;
    this.lastPerf = 0;
    this.rate = 1.0;
    this.mutedChannels = new Set();
    this.scheduledIds = new Set();
    this.activeNodes = new Set();
    this.timer = null;
  }

  _ensureCtx() {
    if (!this.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      this.ctx = new Ctx();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.45;
      this.master.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  load(timemap, durationMs, chordTimemap = []) {
    const wasPlaying = this.playing;
    const prevPos = this.getCurrentTimeMs();
    this._stopAllVoices();
    const noteSpans = coalesceTiedNotes(timemap);
    const chordSpans = (chordTimemap || []).map((c, idx) => ({
      id: `chord-${idx}`,
      channel: c.channel ?? 1,
      midi: c.midi,
      start_ms: c.start_ms,
      end_ms: c.end_ms,
    }));
    this.spans = noteSpans.concat(chordSpans).sort((a, b) => a.start_ms - b.start_ms);
    this.durationMs = Math.max(
      durationMs || 0,
      this.spans.reduce((mx, s) => Math.max(mx, s.end_ms), 0)
    );
    this.posMs = Math.min(prevPos, this.durationMs);
    this.scheduledIds.clear();
    if (wasPlaying) {
      this.lastPerf = performance.now();
    }
  }

  setRate(rate) {
    if (this.playing) {
      this.posMs = this.getCurrentTimeMs();
      this.lastPerf = performance.now();
    }
    this.rate = Math.max(0.25, rate || 1.0);
  }

  setChannelMuted(channel, muted) {
    if (muted) {
      this.mutedChannels.add(channel);
      for (const node of [...this.activeNodes]) {
        if (node.channel === channel) {
          try {
            node.stopNow();
          } catch {
            // ignore
          }
        }
      }
    } else {
      this.mutedChannels.delete(channel);
    }
  }

  getCurrentTimeMs() {
    if (!this.playing) return this.posMs;
    const elapsed = (performance.now() - this.lastPerf) * this.rate;
    return Math.min(this.durationMs, this.posMs + elapsed);
  }

  seek(ms) {
    this._stopAllVoices();
    this.posMs = Math.max(0, Math.min(this.durationMs, ms));
    this.lastPerf = performance.now();
    this.scheduledIds.clear();
  }

  async play() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (this.posMs >= this.durationMs - 10) {
      this.posMs = 0;
    }
    this.playing = true;
    this.lastPerf = performance.now();
    this.scheduledIds.clear();
    if (!this.timer) {
      this.timer = window.setInterval(() => this._tick(), 35);
    }
    this._tick();
  }

  pause() {
    if (!this.playing) return;
    this.posMs = this.getCurrentTimeMs();
    this.playing = false;
    this._stopAllVoices();
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  stop() {
    this.pause();
    this.posMs = 0;
    this.scheduledIds.clear();
  }

  auditionMidi(midi, channel = 0, durationSec = 0.25) {
    const ctx = this._ensureCtx();
    if (!ctx || midi == null) return;
    if (ctx.state === "suspended") {
      ctx.resume().catch(() => {});
    }
    this._scheduleVoice(ctx.currentTime + 0.01, durationSec, midi, channel, 0.22);
  }

  _tick() {
    if (!this.playing || !this.ctx) return;
    const nowMs = this.getCurrentTimeMs();
    const lookaheadMs = 140 * this.rate;
    const horizon = nowMs + lookaheadMs;
    const ctxNow = this.ctx.currentTime;

    for (const sp of this.spans) {
      if (this.scheduledIds.has(sp.id)) continue;
      if (sp.end_ms <= nowMs) {
        this.scheduledIds.add(sp.id);
        continue;
      }
      if (sp.start_ms > horizon) break;
      this.scheduledIds.add(sp.id);
      if (this.mutedChannels.has(sp.channel)) continue;

      const delaySec = Math.max(0, (sp.start_ms - nowMs) / (1000 * this.rate));
      const durSec = Math.max(0.05, (sp.end_ms - Math.max(sp.start_ms, nowMs)) / (1000 * this.rate));
      this._scheduleVoice(ctxNow + delaySec, durSec, sp.midi, sp.channel, 0.16);
    }

    if (nowMs >= this.durationMs && this.durationMs > 0) {
      this.stop();
      this.onEnded?.();
    }
  }

  _scheduleVoice(startAt, durSec, midi, channel, peakGain) {
    const ctx = this.ctx;
    if (!ctx || !this.master) return;
    const freq = midiToFreq(midi);

    const osc1 = ctx.createOscillator();
    osc1.type = "triangle";
    osc1.frequency.setValueAtTime(freq, startAt);

    const osc2 = ctx.createOscillator();
    osc2.type = "sine";
    osc2.frequency.setValueAtTime(freq * 2, startAt);

    const osc3 = ctx.createOscillator();
    osc3.type = "sawtooth";
    osc3.frequency.setValueAtTime(freq * 1.002, startAt);

    const g1 = ctx.createGain();
    g1.gain.value = 0.65;
    const g2 = ctx.createGain();
    g2.gain.value = 0.2;
    const g3 = ctx.createGain();
    g3.gain.value = 0.12;

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(Math.min(2600, freq * 3.2 + 450), startAt);

    const env = ctx.createGain();
    const atk = Math.min(0.045, durSec * 0.25);
    const rel = Math.min(0.08, durSec * 0.3);
    const sustainEnd = Math.max(startAt + atk, startAt + durSec - rel);
    const stopAt = sustainEnd + rel + 0.02;

    env.gain.setValueAtTime(0.0001, startAt);
    env.gain.linearRampToValueAtTime(peakGain, startAt + atk);
    env.gain.setValueAtTime(peakGain * 0.86, sustainEnd);
    env.gain.exponentialRampToValueAtTime(0.0001, stopAt);

    osc1.connect(g1).connect(filter);
    osc2.connect(g2).connect(filter);
    osc3.connect(g3).connect(filter);
    filter.connect(env).connect(this.master);

    osc1.start(startAt);
    osc2.start(startAt);
    osc3.start(startAt);
    osc1.stop(stopAt);
    osc2.stop(stopAt);
    osc3.stop(stopAt);

    const handle = {
      channel,
      stopNow: () => {
        const t = ctx.currentTime;
        env.gain.cancelScheduledValues(t);
        env.gain.setTargetAtTime(0.0001, t, 0.015);
        try {
          osc1.stop(t + 0.04);
          osc2.stop(t + 0.04);
          osc3.stop(t + 0.04);
        } catch {
          // already stopped
        }
        this.activeNodes.delete(handle);
      },
    };
    this.activeNodes.add(handle);
    osc1.onended = () => this.activeNodes.delete(handle);
  }

  _stopAllVoices() {
    for (const h of [...this.activeNodes]) {
      try {
        h.stopNow();
      } catch {
        // ignore
      }
    }
    this.activeNodes.clear();
  }
}

export class AudioPlayerEngine {
  constructor({ onEnded, onEngineChange } = {}) {
    this.onEnded = onEnded;
    this.onEngineChange = onEngineChange;
    this.mode = "initializing"; // "spessasynth" | "webaudio"
    this.ctx = null;
    this.synth = null;
    this.seq = null;
    this.fallback = new WebAudioPolyFallback(() => {
      this.isPlaying = false;
      this.onEnded?.();
    });
    this.isPlaying = false;
    this.baseTempoBpm = 100.0;
    this.targetTempoBpm = 100.0;
    this.durationMs = 0;
    this.mutedChannels = new Set();
    this._currentMidiB64 = null;
    this._currentTitle = "Score";
    this._initPromise = null;
  }

  async init() {
    if (this._initPromise) return this._initPromise;
    this._initPromise = this._doInit();
    return this._initPromise;
  }

  async _doInit() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx || typeof Ctx.prototype === "undefined" || !("audioWorklet" in BaseAudioContext.prototype)) {
        throw new Error("AudioWorklet unsupported");
      }
      const ctx = new Ctx();
      await ctx.audioWorklet.addModule("./assets/spessasynth_processor.min.js");
      const sfResp = await fetch("./assets/soundfont.sf3");
      if (!sfResp.ok) {
        throw new Error(`SoundFont fetch failed: ${sfResp.status}`);
      }
      const sfBuf = await sfResp.arrayBuffer();
      const synth = new WorkletSynthesizer(ctx);
      await synth.soundBankManager.addSoundBank(sfBuf, "main");
      await synth.isReady;
      synth.connect(ctx.destination);

      const seq = new Sequencer(synth, {
        skipToFirstNoteOn: false,
        initialPlaybackRate: this.targetTempoBpm / this.baseTempoBpm,
      });
      seq.loopCount = 0;
      seq.autoNextSong = false;
      seq.eventHandler.addEvent("songEnded", "webplayer-ended", () => {
        this.isPlaying = false;
        this.onEnded?.();
      });
      seq.eventHandler.addEvent("songChange", "webplayer-song-change", () => {
        this._applyChannelMutes();
      });

      this.ctx = ctx;
      this.synth = synth;
      this.seq = seq;
      this.mode = "spessasynth";
      this.onEngineChange?.("SF3");

      // If a score was already loaded before SpessaSynth finished initializing, load it now.
      if (this._currentMidiB64) {
        this._loadMidiIntoSeq(this._currentMidiB64, this._currentTitle);
      }
    } catch (err) {
      console.warn("SpessaSynth unavailable, using WebAudio polyphonic fallback:", err);
      this.mode = "webaudio";
      this.onEngineChange?.("WebAudio");
    }
    return this.mode;
  }

  _loadMidiIntoSeq(midiB64, title) {
    if (!this.seq || !midiB64) return;
    const buf = base64ToArrayBuffer(midiB64);
    this.seq.loadNewSongList([{ binary: buf, fileName: title || "Score" }]);
    this.seq.playbackRate = this.targetTempoBpm / this.baseTempoBpm;
    this._applyChannelMutes();
  }

  loadScore(payload, { preserveTime = false } = {}) {
    this._currentMidiB64 = payload.midi_b64 || null;
    this._currentTitle = payload.title || "Score";
    this.baseTempoBpm = Number(payload.tempo_bpm || 100.0);
    if (!preserveTime) {
      this.targetTempoBpm = this.baseTempoBpm;
    }

    const timemap = Array.isArray(payload.timemap) ? payload.timemap : [];
    const maxMs = timemap.reduce((mx, row) => Math.max(mx, Number(row.end_ms || 0)), 0);
    this.durationMs = maxMs;

    this.fallback.load(timemap, maxMs, payload.chord_timemap || []);
    this.fallback.setRate(this.targetTempoBpm / this.baseTempoBpm);

    if (this.mode === "spessasynth" && this.seq && this._currentMidiB64) {
      const prevTimeSec = preserveTime ? this.getCurrentTimeMs() / 1000 : 0;
      const wasPlaying = this.isPlaying;
      this._loadMidiIntoSeq(this._currentMidiB64, this._currentTitle);
      if (preserveTime && prevTimeSec > 0) {
        this.seq.currentTime = Math.min(prevTimeSec, maxMs / 1000);
      }
      if (wasPlaying) {
        this.seq.play();
      }
    }
  }

  setTempoBpm(bpm) {
    const val = Math.max(30, Math.min(240, Number(bpm) || 100));
    this.targetTempoBpm = val;
    const rate = val / this.baseTempoBpm;
    if (this.seq) {
      this.seq.playbackRate = rate;
    }
    this.fallback.setRate(rate);
  }

  setChannelMuted(channel, muted) {
    if (muted) this.mutedChannels.add(channel);
    else this.mutedChannels.delete(channel);
    this._applyChannelMutes();
  }

  _applyChannelMutes() {
    if (this.synth?.midiChannels) {
      for (let ch = 0; ch < 16; ch++) {
        const mc = this.synth.midiChannels[ch];
        if (mc && typeof mc.setSystemParameter === "function") {
          mc.setSystemParameter("isMuted", this.mutedChannels.has(ch));
        }
      }
    }
    for (let ch = 0; ch < 16; ch++) {
      this.fallback.setChannelMuted(ch, this.mutedChannels.has(ch));
    }
  }

  async play() {
    await this.init();
    if (this.mode === "spessasynth" && this.ctx && this.seq) {
      if (this.ctx.state === "suspended") {
        await this.ctx.resume();
      }
      if (this.seq.isFinished || this.getCurrentTimeMs() >= this.durationMs - 15) {
        this.seq.currentTime = 0;
      }
      this._applyChannelMutes();
      this.seq.play();
      this.isPlaying = true;
      return;
    }
    await this.fallback.play();
    this.isPlaying = true;
  }

  pause() {
    this.isPlaying = false;
    if (this.mode === "spessasynth" && this.seq) {
      this.seq.pause();
    }
    this.fallback.pause();
  }

  stop() {
    this.isPlaying = false;
    if (this.mode === "spessasynth" && this.seq) {
      this.seq.pause();
      this.seq.currentTime = 0;
    }
    this.fallback.stop();
  }

  seekMs(ms) {
    const clamped = Math.max(0, Math.min(this.durationMs || 0, ms));
    if (this.mode === "spessasynth" && this.seq) {
      this.seq.currentTime = clamped / 1000;
    }
    this.fallback.seek(clamped);
  }

  getCurrentTimeMs() {
    if (this.mode === "spessasynth" && this.seq) {
      const t = Number(this.seq.currentHighResolutionTime ?? this.seq.currentTime ?? 0) * 1000;
      return Number.isFinite(t) ? Math.max(0, t) : 0;
    }
    return this.fallback.getCurrentTimeMs();
  }

  auditionNote(midi, channel = 0) {
    if (midi == null) return;
    if (this.mode === "spessasynth" && this.ctx && this.synth) {
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      this.synth.programChange(channel, 52);
      this.synth.noteOn(channel, midi, 82);
      window.setTimeout(() => {
        try {
          this.synth.noteOff(channel, midi);
        } catch {
          // ignore
        }
      }, 240);
      return;
    }
    this.fallback.auditionMidi(midi, channel, 0.24);
  }
}
