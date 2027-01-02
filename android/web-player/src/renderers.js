import createVerovioModule from "verovio/wasm";
import { VerovioToolkit } from "verovio/esm";
import {
  ChantContext,
  ChantScore,
  Gabc,
  noteIndexFromPointer,
} from "@vagdur/exsurge";

const EVENT_ID_RE = /^v(\d+)-m(\d+)-e(\d+)$/;

function attachTapAndHold(el, { onTap, onLongPress }) {
  let timer = null;
  let longPressed = false;
  let startX = 0;
  let startY = 0;

  el.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    longPressed = false;
    startX = e.clientX;
    startY = e.clientY;
    timer = window.setTimeout(() => {
      longPressed = true;
      onLongPress?.();
    }, 450);
  });

  const cancel = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };

  el.addEventListener("pointermove", (e) => {
    if (timer === null) return;
    if (Math.hypot(e.clientX - startX, e.clientY - startY) > 10) {
      cancel();
    }
  });

  el.addEventListener("pointercancel", cancel);
  el.addEventListener("pointerup", () => {
    const didHold = longPressed;
    cancel();
    if (!didHold) {
      onTap?.();
    }
  });
}

export class VerovioRenderer {
  constructor(container) {
    this.container = container;
    this.vrvModule = null;
    this.toolkit = null;
    this._initPromise = null;
    this._currentXml = "";
  }

  async init() {
    if (this._initPromise) return this._initPromise;
    this._initPromise = createVerovioModule().then((mod) => {
      this.vrvModule = mod;
      this.toolkit = new VerovioToolkit(mod);
      return this.toolkit;
    });
    return this._initPromise;
  }

  async render(musicxml, { containerWidth, onTapNote, onHoldNote } = {}) {
    await this.init();
    if (!musicxml) {
      this.container.replaceChildren();
      return;
    }

    const widthPx = Math.max(300, Math.min(960, Math.floor(containerWidth || 380)));
    const scale = widthPx < 440 ? 38 : widthPx < 680 ? 42 : 46;
    const pageWidth = Math.round((widthPx * 100) / scale);

    this.toolkit.setOptions({
      adjustPageWidth: true,
      adjustPageHeight: true,
      scale,
      pageWidth,
      pageHeight: 2970,
      pageMarginTop: 12,
      pageMarginBottom: 12,
      pageMarginLeft: 12,
      pageMarginRight: 12,
      header: "none",
      footer: "none",
      breaks: "auto",
      spacingStaff: 6,
      spacingSystem: 4,
      spacingLinear: 0.26,
      lyricSize: 3.8,
      lyricWordSpace: 2.8,
      lyricTopMinMargin: 1.5,
      lyricNoStartHyphen: true,
      justifyVertically: false,
    });

    this._currentXml = musicxml;
    this.toolkit.loadData(musicxml);
    const pageCount = Math.max(1, this.toolkit.getPageCount());

    const frag = document.createDocumentFragment();
    for (let p = 1; p <= pageCount; p++) {
      const svgStr = this.toolkit.renderToSVG(p, false);
      const wrap = document.createElement("div");
      wrap.className = "verovio-page";
      wrap.innerHTML = svgStr;
      frag.appendChild(wrap);
    }
    this.container.replaceChildren(frag);

    const targets = this.container.querySelectorAll("g.note[id], g.rest[id]");
    for (const el of targets) {
      const id = el.getAttribute("id") || "";
      if (!EVENT_ID_RE.test(id)) continue;
      el.setAttribute("data-event-id", id);
      attachTapAndHold(el, {
        onTap: () => onTapNote?.(id),
        onLongPress: () => onHoldNote?.(id),
      });
    }
  }

  applyVoiceMutes(mutedVoices) {
    const muted = mutedVoices || new Set();

    // 1. Dim individual notes/rests belonging to muted voices
    const events = this.container.querySelectorAll("[data-event-id]");
    const staffVoices = new Map(); // staff element -> Set<voiceIdx>

    for (const el of events) {
      const id = el.getAttribute("data-event-id") || "";
      const m = EVENT_ID_RE.exec(id);
      if (!m) continue;
      const vi = Number(m[1]);
      el.classList.toggle("voice-muted", muted.has(vi));

      const staffEl = el.closest("g.staff");
      if (staffEl) {
        if (!staffVoices.has(staffEl)) staffVoices.set(staffEl, new Set());
        staffVoices.get(staffEl).add(vi);
      }
    }

    // 2. Dim whole staff (clef/lines/beams) when every voice on that staff is muted
    for (const [staffEl, voicesOnStaff] of staffVoices) {
      const allMuted = voicesOnStaff.size > 0 && [...voicesOnStaff].every((vi) => muted.has(vi));
      staffEl.classList.toggle("voice-muted", allMuted);
    }
  }

  setSelected(eventId) {
    for (const prev of this.container.querySelectorAll(".is-selected")) {
      prev.classList.remove("is-selected");
    }
    if (!eventId) return;
    const target = this.container.querySelector(`[data-event-id="${CSS.escape(eventId)}"]`);
    if (target) target.classList.add("is-selected");
  }

  setPlayingIds(activeIds, { autoScroll = true } = {}) {
    const activeSet = new Set(activeIds || []);
    for (const prev of this.container.querySelectorAll(".is-playing")) {
      const id = prev.getAttribute("data-event-id") || "";
      if (!activeSet.has(id)) {
        prev.classList.remove("is-playing");
      }
    }
    let firstEl = null;
    for (const id of activeSet) {
      const el = this.container.querySelector(`[data-event-id="${CSS.escape(id)}"]`);
      if (el) {
        el.classList.add("is-playing");
        if (!firstEl) firstEl = el;
      }
    }
    if (autoScroll && firstEl) {
      firstEl.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
    }
  }
}

export class ExsurgeRenderer {
  constructor(container) {
    this.container = container;
    this.ctxt = null;
    this.score = null;
    this.voice0NoteIds = [];
    this.noteIdToIdx = new Map();
    this._renderToken = 0;
  }

  _ensureContext() {
    if (!this.ctxt) {
      this.ctxt = new ChantContext();
      this.ctxt.lyricTextStyle = "serif";
      this.ctxt.lyricTextColor = "currentColor";
      this.ctxt.staffLineColor = "currentColor";
      this.ctxt.neumeLineColor = "currentColor";
      this.ctxt.dividerLineColor = "currentColor";
      this.ctxt.autoColor = false;
    }
    return this.ctxt;
  }

  async render(gabcSource, { containerWidth, voice0NoteIds, onTapNote, onHoldNote } = {}) {
    const token = ++this._renderToken;
    this.voice0NoteIds = Array.isArray(voice0NoteIds) ? voice0NoteIds : [];
    this.noteIdToIdx = new Map(this.voice0NoteIds.map((id, idx) => [id, idx]));

    if (!gabcSource) {
      this.container.replaceChildren();
      return;
    }

    const ctxt = this._ensureContext();
    const widthPx = Math.max(300, Math.min(920, Math.floor(containerWidth || 380)));

    await new Promise((resolve) => {
      try {
        const mappings = Gabc.createMappingsFromSource(ctxt, gabcSource);
        const score = new ChantScore(ctxt, mappings, true);
        this.score = score;
        score.performLayoutAsync(
          ctxt,
          () => {
            if (token !== this._renderToken) return resolve();
            score.layoutChantLines(
              ctxt,
              widthPx,
              () => {
                if (token !== this._renderToken) return resolve();
                const svg = score.createSvgNode(ctxt);
                this.container.replaceChildren(svg);
                this._wireChantSvg(svg, score, { onTapNote, onHoldNote });
                resolve();
              }
            );
          },
          (err) => {
            console.warn("Exsurge layout warning:", err);
            resolve();
          }
        );
      } catch (err) {
        console.warn("Exsurge parse error:", err);
        this.container.replaceChildren();
        resolve();
      }
    });
  }

  _wireChantSvg(svg, score, { onTapNote, onHoldNote }) {
    // Exsurge assigns 1-based SVG IDs (`note-${source.noteIndex + 1}`), while score.notes
    // and voice0NoteIds are 0-based — add 1 so playback highlighting stays in exact sync.
    for (let i = 0; i < (score.notes?.length || 0); i++) {
      const evId = this.voice0NoteIds[i];
      const svgIdx = (score.notes[i]?.noteIndex ?? i) + 1;
      const node = svg.querySelector(`#note-${svgIdx}`);
      if (node && evId) {
        node.setAttribute("data-event-id", evId);
      }
    }

    let timer = null;
    let holdFired = false;
    let downPos = null;

    const resolveId = (e) => {
      const direct = e.target?.closest?.("[data-event-id]");
      if (direct) return direct.getAttribute("data-event-id");
      const noteIdx = noteIndexFromPointer(e, score, [], 28);
      if (noteIdx != null && this.voice0NoteIds[noteIdx]) {
        return this.voice0NoteIds[noteIdx];
      }
      return null;
    };

    svg.addEventListener("pointerdown", (e) => {
      const id = resolveId(e);
      if (!id) return;
      holdFired = false;
      downPos = { x: e.clientX, y: e.clientY, id };
      timer = window.setTimeout(() => {
        holdFired = true;
        onHoldNote?.(id);
      }, 450);
    });

    svg.addEventListener("pointermove", (e) => {
      if (!timer || !downPos) return;
      if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 10) {
        clearTimeout(timer);
        timer = null;
      }
    });

    svg.addEventListener("pointercancel", () => {
      if (timer) clearTimeout(timer);
      timer = null;
    });

    svg.addEventListener("pointerup", (e) => {
      const wasHold = holdFired;
      if (timer) clearTimeout(timer);
      timer = null;
      if (wasHold) return;
      const id = resolveId(e);
      if (id) onTapNote?.(id);
    });
  }

  setSelected(eventId) {
    for (const prev of this.container.querySelectorAll(".is-selected")) {
      prev.classList.remove("is-selected");
    }
    if (!eventId) return;
    const target = this.container.querySelector(`[data-event-id="${CSS.escape(eventId)}"]`);
    if (target) target.classList.add("is-selected");
  }

  setPlayingIds(activeIds, { autoScroll = true } = {}) {
    const activeSet = new Set(activeIds || []);
    for (const prev of this.container.querySelectorAll(".is-playing")) {
      const id = prev.getAttribute("data-event-id") || "";
      if (!activeSet.has(id)) {
        prev.classList.remove("is-playing");
      }
    }
    let firstEl = null;
    for (const id of activeSet) {
      const el = this.container.querySelector(`[data-event-id="${CSS.escape(id)}"]`);
      if (el) {
        el.classList.add("is-playing");
        if (!firstEl) firstEl = el;
      }
    }
    if (autoScroll && firstEl) {
      firstEl.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
    }
  }
}
