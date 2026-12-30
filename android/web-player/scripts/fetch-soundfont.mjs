/**
 * Builds compact MIT-licensed offline assets into public/assets/ and src/fonts/:
 * 1. public/assets/soundfont.sf3 (~3.5 MB) merged from FluidR3_v3.1 (MIT License, Frank Wen)
 *    presets: 0 (Grand Piano), 19 (Church Organ), 20 (Reed Organ), 48 (Strings),
 *    52 (Choir Aahs), 53 (Voice Oohs), 73 (Flute).
 * 2. public/assets/spessasynth_processor.min.js (AudioWorklet from spessasynth_lib).
 * 3. src/fonts/ExsurgeChar.otf (Gregorian chant symbols font from @vagdur/exsurge).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { BasicSoundBank, SoundBankLoader } from "spessasynth_core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const publicAssetsDir = path.join(rootDir, "public", "assets");
const srcFontsDir = path.join(rootDir, "src", "fonts");

fs.mkdirSync(publicAssetsDir, { recursive: true });
fs.mkdirSync(srcFontsDir, { recursive: true });

// 1. Copy SpessaSynth AudioWorklet processor
const workletSrc = path.join(
  rootDir,
  "node_modules",
  "spessasynth_lib",
  "dist",
  "spessasynth_processor.min.js"
);
const workletDst = path.join(publicAssetsDir, "spessasynth_processor.min.js");
fs.copyFileSync(workletSrc, workletDst);
console.log(`Copied ${workletDst} (${fs.statSync(workletDst).size} bytes)`);

// 2. Copy ExsurgeChar.otf
const fontSrc = path.join(
  rootDir,
  "node_modules",
  "@vagdur",
  "exsurge",
  "assets",
  "fonts",
  "ExsurgeChar.otf"
);
const fontDst = path.join(srcFontsDir, "ExsurgeChar.otf");
fs.copyFileSync(fontSrc, fontDst);
console.log(`Copied ${fontDst} (${fs.statSync(fontDst).size} bytes)`);

// 3. Build compact MIT FluidR3 SF3 soundfont if missing or --force
const sf3Dst = path.join(publicAssetsDir, "soundfont.sf3");
const force = process.argv.includes("--force");
if (!force && fs.existsSync(sf3Dst) && fs.statSync(sf3Dst).size > 100_000) {
  console.log(`SoundFont already present at ${sf3Dst} (${fs.statSync(sf3Dst).size} bytes)`);
  process.exit(0);
}

const PRESETS = ["000", "019", "020", "048", "052", "053", "073"];
const BASE_URL = "https://soundfonts.pages.dev/FluidR3_v3.1/000";

const banks = [];
for (const prog of PRESETS) {
  const url = `${BASE_URL}/${prog}.sf3`;
  console.log(`Fetching ${url}...`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: ${resp.status} ${resp.statusText}`);
  }
  const buf = await resp.arrayBuffer();
  banks.push(SoundBankLoader.fromArrayBuffer(buf));
}

const merged = BasicSoundBank.mergeSoundBanks(...banks);
merged.soundBankInfo.name = "FluidR3 Compact (Sacred & Choir)";
const sf3Buffer = merged.writeSF3();
fs.writeFileSync(sf3Dst, Buffer.from(sf3Buffer));
console.log(`Wrote ${sf3Dst} (${sf3Buffer.byteLength} bytes)`);
