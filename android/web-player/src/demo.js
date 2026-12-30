/**
 * Self-contained standalone demo scores (SATB Chorale + Gregorian Chant) and
 * local MusicXML/GABC/MIDI/timemap builder so the web-player is 100% testable
 * in any desktop/mobile browser without AndroidBridge.
 */

const STEP_TO_SEMITONE = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
const STEPS = ["C", "D", "E", "F", "G", "A", "B"];
const ALTER_TO_TYPE = { "-1": "b", "0": "n", "1": "#" };
const DUR_TYPES = {
  "1/1": { type: "whole", dots: 0 },
  "3/2": { type: "whole", dots: 1 },
  "1/2": { type: "half", dots: 0 },
  "3/4": { type: "half", dots: 1 },
  "1/4": { type: "quarter", dots: 0 },
  "3/8": { type: "quarter", dots: 1 },
  "1/8": { type: "eighth", dots: 0 },
  "3/16": { type: "eighth", dots: 1 },
  "1/16": { type: "16th", dots: 0 },
};

function parseFrac(str) {
  const [n, d] = String(str).split("/").map(Number);
  return n / (d || 1);
}

function pitchToMidi(step, octave, alter = 0) {
  return 12 * (octave + 1) + STEP_TO_SEMITONE[step] + alter;
}

function parsePitchName(name) {
  const m = /^([A-G])(#|b)?(\d)$/.exec(name);
  if (!m) return { step: "C", alter: 0, octave: 4 };
  const alter = m[2] === "#" ? 1 : m[2] === "b" ? -1 : 0;
  return { step: m[1], alter, octave: Number(m[3]) };
}

function formatPitchName(step, octave, alter) {
  const acc = alter > 0 ? "#" : alter < 0 ? "b" : "";
  return `${step}${acc}${octave}`;
}

function buildMidiBase64FromVoices(voices, tempoBpm, title) {
  const ppqn = 480;
  const vlq = (v) => {
    let val = Math.max(0, Math.floor(v));
    const out = [val & 0x7f];
    val >>= 7;
    while (val > 0) {
      out.push((val & 0x7f) | 0x80);
      val >>= 7;
    }
    return out.reverse();
  };
  const wrapTrack = (evs) => {
    evs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const body = [];
    let prev = 0;
    for (const [tick, , raw] of evs) {
      body.push(...vlq(tick - prev), ...raw);
      prev = tick;
    }
    body.push(0x00, 0xff, 0x2f, 0x00);
    const len = body.length;
    return [
      0x4d, 0x54, 0x72, 0x6b,
      (len >> 24) & 0xff, (len >> 16) & 0xff, (len >> 8) & 0xff, len & 0xff,
      ...body,
    ];
  };

  const usPerQ = Math.round(60_000_000 / tempoBpm);
  const titleBytes = Array.from(new TextEncoder().encode(title || "Demo"));
  const conductor = [
    [0, 0, [0xff, 0x03, ...vlq(titleBytes.length), ...titleBytes]],
    [0, 1, [0xff, 0x51, 0x03, (usPerQ >> 16) & 0xff, (usPerQ >> 8) & 0xff, usPerQ & 0xff]],
  ];
  const tracks = [wrapTrack(conductor)];

  voices.forEach((v, vi) => {
    const ch = vi >= 9 ? vi + 1 : vi;
    const evs = [[0, 0, [0xc0 | ch, 52]]];
    let curWhole = 0;
    for (const m of v.measures) {
      for (const ev of m.events) {
        const dur = parseFrac(ev.duration);
        const t0 = Math.round(curWhole * 4 * ppqn);
        const t1 = Math.round((curWhole + dur) * 4 * ppqn);
        curWhole += dur;
        if (ev.kind === "note" && ev.pitch) {
          const p = parsePitchName(ev.pitch);
          const midi = pitchToMidi(p.step, p.octave, p.alter);
          evs.push([t0, 2, [0x90 | ch, midi, 86]]);
          evs.push([Math.max(t0 + 1, t1), 1, [0x80 | ch, midi, 0]]);
        }
      }
    }
    tracks.push(wrapTrack(evs));
  });

  const nTracks = tracks.length;
  const header = [
    0x4d, 0x54, 0x68, 0x64,
    0, 0, 0, 6,
    0, 1,
    (nTracks >> 8) & 0xff, nTracks & 0xff,
    (ppqn >> 8) & 0xff, ppqn & 0xff,
  ];
  const bytes = new Uint8Array([...header, ...tracks.flat()]);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function buildPayloadFromModel(model) {
  const divs = 16;
  const msPerWhole = (4 * 60_000) / model.tempo_bpm;
  const voicesMeta = model.voices.map((v, vi) => ({
    index: vi,
    id: v.id,
    label: v.label,
    channel: vi >= 9 ? vi + 1 : vi,
  }));

  const partList = model.voices
    .map((v, vi) => {
      const ch = (vi >= 9 ? vi + 1 : vi) + 1;
      return `<score-part id="P${vi + 1}"><part-name>${v.label}</part-name><midi-instrument id="P${vi + 1}-I1"><midi-channel>${ch}</midi-channel><midi-program>53</midi-program></midi-instrument></score-part>`;
    })
    .join("");

  const partsXml = model.voices
    .map((v, vi) => {
      const measuresXml = v.measures
        .map((m, mi) => {
          const attrs =
            mi === 0
              ? `<attributes><divisions>${divs}</divisions><key><fifths>${model.key_fifths}</fifths></key>${
                  model.meter
                    ? `<time><beats>${model.meter[0]}</beats><beat-type>${model.meter[1]}</beat-type></time>`
                    : ""
                }<clef><sign>${v.clefSign}</sign><line>${v.clefLine}</line>${
                  v.clefOctave ? `<clef-octave-change>${v.clefOctave}</clef-octave-change>` : ""
                }</clef></attributes>`
              : "";
          const notesXml = m.events
            .map((ev, ei) => {
              const id = `v${vi}-m${mi}-e${ei}`;
              const dur = parseFrac(ev.duration);
              const ticks = Math.round(dur * 4 * divs);
              const dt = DUR_TYPES[ev.duration] || { type: "quarter", dots: ev.dots || 0 };
              const dotsXml = "<dot/>".repeat(ev.dots ?? dt.dots);
              if (ev.kind === "rest") {
                return `<note id="${id}"><rest/><duration>${ticks}</duration><type>${dt.type}</type>${dotsXml}</note>`;
              }
              const p = parsePitchName(ev.pitch);
              const altEl = p.alter ? `<alter>${p.alter}</alter>` : "";
              const lyric = ev.lyrics?.[0]
                ? `<lyric number="1"><syllabic>${ev.lyrics[0].endsWith("-") ? "begin" : "single"}</syllabic><text>${ev.lyrics[0].replace(/-$/, "")}</text></lyric>`
                : "";
              return `<note id="${id}"><pitch><step>${p.step}</step>${altEl}<octave>${p.octave}</octave></pitch><duration>${ticks}</duration><type>${dt.type}</type>${dotsXml}${lyric}</note>`;
            })
            .join("");
          return `<measure number="${mi + 1}">${attrs}${notesXml}</measure>`;
        })
        .join("");
      return `<part id="P${vi + 1}">${measuresXml}</part>`;
    })
    .join("");

  const musicxml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>${model.title}</work-title></work>
  <part-list>${partList}</part-list>
  ${partsXml}
</score-partwise>`;

  const timemap = [];
  const events = {};
  model.voices.forEach((v, vi) => {
    const ch = vi >= 9 ? vi + 1 : vi;
    let cur = 0;
    v.measures.forEach((m, mi) => {
      m.events.forEach((ev, ei) => {
        const id = `v${vi}-m${mi}-e${ei}`;
        const dur = parseFrac(ev.duration);
        const startMs = Math.round(cur * msPerWhole * 100) / 100;
        const endMs = Math.round((cur + dur) * msPerWhole * 100) / 100;
        cur += dur;
        const p = ev.kind === "note" ? parsePitchName(ev.pitch) : null;
        const midi = p ? pitchToMidi(p.step, p.octave, p.alter) : null;
        timemap.push({
          id,
          voice: vi,
          channel: ch,
          kind: ev.kind,
          midi,
          start_ms: startMs,
          end_ms: endMs,
          tie_start: false,
          tie_stop: false,
        });
        events[id] = {
          id,
          voice: vi,
          voice_label: v.label,
          measure: mi,
          event: ei,
          kind: ev.kind,
          pitch: ev.pitch || null,
          midi,
          duration: ev.duration,
          dots: ev.dots || 0,
          accidental: ev.accidental || null,
          confidence: 0.98,
          lyrics: ev.lyrics || [],
          source: { page: 1, bbox: [80 + ei * 60, 120 + vi * 70, 105 + ei * 60, 145 + vi * 70] },
        };
      });
    });
  });
  timemap.sort((a, b) => a.start_ms - b.start_ms || a.voice - b.voice);

  const gabc = model.gabcBuilder ? model.gabcBuilder(model) : buildGabcFromVoice(model);

  return {
    notation: model.notation,
    title: model.title,
    tempo_bpm: model.tempo_bpm,
    meter: model.meter ? `${model.meter[0]}/${model.meter[1]}` : null,
    key: model.key_label,
    voices: voicesMeta,
    musicxml,
    abc: "",
    gabc,
    midi_b64: buildMidiBase64FromVoices(model.voices, model.tempo_bpm, model.title),
    timemap,
    events,
    diagnostics: [],
  };
}

function buildGabcFromVoice(model) {
  const letters = "abcdefghijklm";
  const v0 = model.voices[0];
  const tokens = ["(c4)"];
  for (const m of v0.measures) {
    for (const ev of m.events) {
      if (ev.kind !== "note" || !ev.pitch) continue;
      const p = parsePitchName(ev.pitch);
      const diat = p.octave * 7 + STEPS.indexOf(p.step);
      const pos = diat - 29; // center near c4
      const l = letters[Math.max(0, Math.min(letters.length - 1, pos + 3))];
      const syl = (ev.lyrics?.[0] || "").replace(/-$/, "");
      tokens.push(`${syl}(${l})`);
    }
    tokens.push("(:)");
  }
  return `name: ${model.title};\n%%\n${tokens.join(" ")}\n`;
}

export class StandaloneDemoSession {
  constructor() {
    this.models = {
      satb: {
        notation: "modern",
        title: "Lobet den Herrn (SATB Demo)",
        tempo_bpm: 100,
        key_fifths: 1,
        key_label: "G",
        meter: [4, 4],
        voices: [
          {
            id: "S",
            label: "Soprano",
            clefSign: "G",
            clefLine: 2,
            measures: [
              {
                events: [
                  { kind: "note", pitch: "G4", duration: "1/4", dots: 0, lyrics: ["Lo-"] },
                  { kind: "note", pitch: "A4", duration: "1/4", dots: 0, lyrics: ["bet"] },
                  { kind: "note", pitch: "B4", duration: "1/2", dots: 0, lyrics: ["den"] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "D5", duration: "1/4", dots: 0, lyrics: ["Herrn,"] },
                  { kind: "note", pitch: "C5", duration: "1/4", dots: 0, lyrics: ["al-"] },
                  { kind: "note", pitch: "B4", duration: "1/4", dots: 0, lyrics: ["le"] },
                  { kind: "note", pitch: "A4", duration: "1/4", dots: 0, lyrics: ["Völ-"] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "G4", duration: "1/1", dots: 0, lyrics: ["ker!"] },
                ],
              },
            ],
          },
          {
            id: "A",
            label: "Alto",
            clefSign: "G",
            clefLine: 2,
            measures: [
              {
                events: [
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "F#4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "G4", duration: "1/2", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "G4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "E4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "G4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "F#4", duration: "1/4", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "D4", duration: "1/1", dots: 0, lyrics: [] },
                ],
              },
            ],
          },
          {
            id: "T",
            label: "Tenor",
            clefSign: "G",
            clefLine: 2,
            clefOctave: -1,
            measures: [
              {
                events: [
                  { kind: "note", pitch: "B3", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D4", duration: "1/2", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "B3", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "A3", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "B3", duration: "1/1", dots: 0, lyrics: [] },
                ],
              },
            ],
          },
          {
            id: "B",
            label: "Bass",
            clefSign: "F",
            clefLine: 4,
            measures: [
              {
                events: [
                  { kind: "note", pitch: "G2", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D3", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "G3", duration: "1/2", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "G2", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "A2", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D3", duration: "1/4", dots: 0, lyrics: [] },
                  { kind: "note", pitch: "D3", duration: "1/4", dots: 0, lyrics: [] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "G2", duration: "1/1", dots: 0, lyrics: [] },
                ],
              },
            ],
          },
        ],
      },
      chant: {
        notation: "chant",
        title: "Salve Regina (Gregorian Demo)",
        tempo_bpm: 100,
        key_fifths: 0,
        key_label: "C",
        meter: null,
        voices: [
          {
            id: "1",
            label: "Cantus",
            clefSign: "G",
            clefLine: 2,
            measures: [
              {
                events: [
                  { kind: "note", pitch: "C4", duration: "1/4", dots: 0, lyrics: ["Sal-"] },
                  { kind: "note", pitch: "E4", duration: "1/4", dots: 0, lyrics: ["ve"] },
                  { kind: "note", pitch: "G4", duration: "1/4", dots: 0, lyrics: ["Re-"] },
                  { kind: "note", pitch: "A4", duration: "1/4", dots: 0, lyrics: ["gi-"] },
                  { kind: "note", pitch: "G4", duration: "1/2", dots: 0, lyrics: ["na,"] },
                ],
              },
              {
                events: [
                  { kind: "note", pitch: "G4", duration: "1/4", dots: 0, lyrics: ["ma-"] },
                  { kind: "note", pitch: "F4", duration: "1/4", dots: 0, lyrics: ["ter"] },
                  { kind: "note", pitch: "E4", duration: "1/4", dots: 0, lyrics: ["mi-"] },
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: ["se-"] },
                  { kind: "note", pitch: "E4", duration: "1/4", dots: 0, lyrics: ["ri-"] },
                  { kind: "note", pitch: "D4", duration: "1/4", dots: 0, lyrics: ["cor-"] },
                  { kind: "note", pitch: "C4", duration: "1/2", dots: 0, lyrics: ["di-"] },
                  { kind: "note", pitch: "C4", duration: "1/2", dots: 0, lyrics: ["ae."] },
                ],
              },
            ],
          },
        ],
      },
    };
    this.activeKey = "satb";
  }

  getPayload(key = this.activeKey) {
    this.activeKey = key;
    return buildPayloadFromModel(this.models[this.activeKey]);
  }

  applyEdit(op) {
    const model = this.models[this.activeKey];
    if (op.op === "set_tempo") {
      model.tempo_bpm = Number(op.tempo_bpm || 100);
      return buildPayloadFromModel(model);
    }
    if (op.op === "insert_note") {
      const m = /^v(\d+)-m(\d+)-e(\d+)$/.exec(op.after_event_id || "");
      if (m) {
        const vi = Number(m[1]);
        const mi = Number(m[2]);
        const ei = Number(m[3]);
        model.voices[vi].measures[mi].events.splice(ei + 1, 0, {
          kind: "note",
          pitch: op.pitch || "G4",
          duration: op.duration || "1/4",
          dots: 0,
          lyrics: [],
        });
      }
      return buildPayloadFromModel(model);
    }
    const m = /^v(\d+)-m(\d+)-e(\d+)$/.exec(op.event_id || "");
    if (!m) return buildPayloadFromModel(model);
    const vi = Number(m[1]);
    const mi = Number(m[2]);
    const ei = Number(m[3]);
    const evList = model.voices[vi].measures[mi].events;
    const ev = evList[ei];
    if (!ev) return buildPayloadFromModel(model);

    if (op.op === "nudge_pitch" && ev.kind === "note") {
      const p = parsePitchName(ev.pitch);
      const diat = p.octave * 7 + STEPS.indexOf(p.step) + Number(op.diatonic_steps || 0);
      const newStep = STEPS[((diat % 7) + 7) % 7];
      const newOct = Math.floor(diat / 7);
      ev.pitch = formatPitchName(newStep, newOct, 0);
    } else if (op.op === "set_accidental" && ev.kind === "note") {
      const p = parsePitchName(ev.pitch);
      const alt = Number(op.alter ?? 0);
      ev.pitch = formatPitchName(p.step, p.octave, alt);
      ev.accidental = ALTER_TO_TYPE[String(alt)] || null;
    } else if (op.op === "set_duration") {
      ev.duration = op.duration;
      ev.dots = op.duration.startsWith("3/") ? 1 : 0;
    } else if (op.op === "toggle_dot") {
      if (ev.dots >= 1) {
        const [n, d] = ev.duration.split("/").map(Number);
        ev.duration = `${(n * 2) / 3}/${d}`;
        ev.dots = 0;
      } else {
        const [n, d] = ev.duration.split("/").map(Number);
        ev.duration = `${(n * 3) / 2}/${d}`;
        ev.dots = 1;
      }
    } else if (op.op === "set_lyric") {
      ev.lyrics = [String(op.text || "")];
    } else if (op.op === "delete_event") {
      evList.splice(ei, 1);
    }
    return buildPayloadFromModel(model);
  }
}
