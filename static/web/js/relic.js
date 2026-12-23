/**
 * Relic — browser control panel for the artifact prop (Sparkle Motion Mini).
 *
 * Phase 1: Web Serial + live range/threshold/brightness push + localStorage + config.h export.
 * Hardware must be plugged into the same laptop running Chrome/Edge.
 */

const BAUD = 115200;
const STORAGE_KEY = "relic-prop-config-v2";

const DEFAULT_CONFIG = {
  totalLeds: 144,
  triggerThreshold: 1.5,
  releaseThreshold: 1.2,
  brightnessPct: 5,
  brightness: {
    orb: 10,
    magma: 15,
    crystal1: 5,
    crystal2: 5,
    fiber: 25,
    emerald: 10,
  },
  orb: [{ start: 45, end: 55 }],
  magma: [
    { start: 85, end: 95 },
    { start: 100, end: 120 },
  ],
  crystal1: [{ start: 65, end: 75 }],
  crystal2: [{ start: 25, end: 35 }],
  fiber: [{ start: 0, end: 5 }],
  emerald: [{ start: 123, end: 143 }],
  hidden: [],
};

/** @type {typeof DEFAULT_CONFIG} */
let config = loadConfig();

const $ = (id) => document.getElementById(id);

const els = {
  connectBtn: $("connectBtn"),
  disconnectBtn: $("disconnectBtn"),
  connPill: $("connPill"),
  serialWarn: $("serialWarn"),
  triggerBtn: $("triggerBtn"),
  resetBtn: $("resetBtn"),
  calBtn: $("calBtn"),
  printBtn: $("printBtn"),
  magX: $("magX"),
  magY: $("magY"),
  magZ: $("magZ"),
  magD: $("magD"),
  magState: $("magState"),
  magPresent: $("magPresent"),
  deltaFill: $("deltaFill"),
  triggerThresh: $("triggerThresh"),
  releaseThresh: $("releaseThresh"),
  boardTrig: $("boardTrig"),
  boardRel: $("boardRel"),
  totalLeds: $("totalLeds"),
  rangeSections: $("rangeSections"),
  serialLog: $("serialLog"),
  saveBtn: $("saveBtn"),
  pushBtn: $("pushBtn"),
  exportBtn: $("exportBtn"),
  resetCfgBtn: $("resetCfgBtn"),
  clearLogBtn: $("clearLogBtn"),
  exportDialog: $("exportDialog"),
  exportText: $("exportText"),
  copyExportBtn: $("copyExportBtn"),
  logoutBtn: $("logoutBtn"),
  progToggleBtn: $("progToggleBtn"),
  progPreviewAllBtn: $("progPreviewAllBtn"),
  progStatusPill: $("progStatusPill"),
  progBody: $("progBody"),
  progSectionPills: $("progSectionPills"),
  progSelBadge: $("progSelBadge"),
  stripGrid: $("stripGrid"),
  progStartInput: $("progStartInput"),
  progEndInput: $("progEndInput"),
  progStartDec: $("progStartDec"),
  progStartInc: $("progStartInc"),
  progEndDec: $("progEndDec"),
  progEndInc: $("progEndInc"),
  progFlipBtn: $("progFlipBtn"),
  progAssignPrimaryBtn: $("progAssignPrimaryBtn"),
  progAssignSecondaryBtn: $("progAssignSecondaryBtn"),
};

/** @type {SerialPort|null} */
let port = null;
let reader = null;
let writer = null;
let readLoopAbort = null;
let livePushTimer = null;
let threshPushTimer = null;
let lastPushedJson = "";
let lastDelta = null;
let lastMagmaPayload = "";
let sawMagmaRestart = false;

function loadConfig() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      const conf = { ...DEFAULT_CONFIG, ...parsed };
      conf.brightness = { ...DEFAULT_CONFIG.brightness, ...(parsed.brightness || {}) };
      // Migrate: if emerald wasn't configured yet, and magma still had 123-143, filter it out
      if (!parsed.emerald && Array.isArray(conf.magma)) {
        conf.magma = conf.magma.filter((r) => !(r.start === 123 && r.end === 143));
      }
      return conf;
    }
  } catch (_) { /* ignore */ }
  return structuredClone(DEFAULT_CONFIG);
}

function persistConfig() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
}

function normalizeBrightness(pct) {
  const n = Number(pct);
  return Number.isFinite(n) && n >= 0 && n <= 100 ? Math.round(n) : 5;
}

function paintBrightnessPills() {
  // Master preset pills
  document.querySelectorAll("#briPills .bri-pill").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.pct) === config.brightnessPct));
  });
  // Per-section pills
  document.querySelectorAll(".section-bri-row .bri-pill").forEach((btn) => {
    const sec = btn.dataset.section;
    const curVal = config.brightness?.[sec] ?? 10;
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.pct) === curVal));
  });
  // Section value display
  for (const sec of ["orb", "magma", "crystal1", "crystal2", "fiber", "emerald"]) {
    const valEl = $(`briVal_${sec}`);
    if (valEl) {
      valEl.textContent = `${config.brightness?.[sec] ?? 10}%`;
    }
  }
}

const SECTION_CMD_MAP = {
  orb: "BO",
  magma: "BM",
  crystal1: "BC",
  crystal2: "BD",
  fiber: "BF",
  emerald: "BE",
};

async function setSectionBrightness(sec, pct) {
  if (!config.brightness) config.brightness = {};
  const validPct = normalizeBrightness(pct);
  config.brightness[sec] = validPct;
  persistConfig();
  paintBrightnessPills();
  const cmd = SECTION_CMD_MAP[sec];
  if (writer && cmd) {
    await writeSerial(`=${cmd}${validPct}\r\n`);
    log(`Brightness → ${sec} set to ${validPct}%`);
  }
}

function lastPixelIndex() {
  const n = Number(els.totalLeds?.value) || config.totalLeds || 144;
  return Math.max(0, Math.floor(n) - 1);
}

function clampIndex(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v < 0) return 0;
  return Math.min(Math.floor(v), lastPixelIndex());
}

function rangesPayload(ranges) {
  return (ranges || []).map((r) => `${clampIndex(r.start)},${clampIndex(r.end)}`).join(";");
}

function liveSnapshot() {
  return {
    triggerThreshold: config.triggerThreshold,
    releaseThreshold: config.releaseThreshold,
    brightnessPct: config.brightnessPct,
    brightness: config.brightness,
    orb: config.orb,
    magma: config.magma,
    crystal1: config.crystal1,
    crystal2: config.crystal2,
    fiber: config.fiber,
    emerald: config.emerald,
    hidden: config.hidden,
  };
}

function log(line, { err = false } = {}) {
  const ts = new Date().toLocaleTimeString();
  const prefix = err ? "[err]" : "";
  els.serialLog.textContent += `${ts} ${prefix}${line}\n`;
  els.serialLog.scrollTop = els.serialLog.scrollHeight;
}

function setConnected(on) {
  els.connPill.textContent = on ? "Linked" : "Unlinked";
  els.connPill.className = on ? "status-chip status-on" : "status-chip status-off";
  els.connectBtn.disabled = on;
  els.disconnectBtn.disabled = !on;
  for (const b of [els.triggerBtn, els.resetBtn, els.calBtn, els.printBtn]) {
    b.disabled = !on;
  }
  updateProgrammerStatusPill();
}

const STATE_CLASS = {
  DORMANT: "state-dormant",
  ACTIVATING: "state-activating",
  ACTIVE: "state-active",
  DEACTIVATING: "state-deactivating",
};

function setOnStone(el, value) {
  if (!el) return;
  el.textContent = `stone: ${value} mT`;
}

function parseCfgLine(line) {
  const trig = line.match(/trigger=([-\d.]+)/i);
  const rel = line.match(/release=([-\d.]+)/i);
  if (trig) setOnStone(els.boardTrig, trig[1]);
  if (rel) setOnStone(els.boardRel, rel[1]);
  if (/fire line restarted/i.test(line)) sawMagmaRestart = true;
  const briMatch = line.match(/B([OMCDFEG])=(\d+)/i);
  if (briMatch) {
    const secMap = { O: "orb", M: "magma", C: "crystal1", D: "crystal2", F: "fiber", E: "emerald", G: "emerald" };
    const sec = secMap[briMatch[1].toUpperCase()];
    if (sec) {
      if (!config.brightness) config.brightness = {};
      config.brightness[sec] = Number(briMatch[2]);
      paintBrightnessPills();
    }
  }
}

function updateDeltaBar(deltaStr) {
  if (!els.deltaFill) return;
  const d = parseFloat(deltaStr);
  if (!Number.isFinite(d)) {
    els.deltaFill.style.width = "0%";
    return;
  }
  const trigger = Number(els.triggerThresh?.value) || config.triggerThreshold || DEFAULT_CONFIG.triggerThreshold;
  const pct = Math.min(100, (d / (trigger * 1.5)) * 100);
  els.deltaFill.style.width = `${pct}%`;
}

function parseMagLine(line) {
  const m = line.match(
    /X=([-\d.]+)\s+Y=([-\d.]+)\s+Z=([-\d.]+)\s+d=([-\d.]+).*state=(\w+).*magnet=(\w+)/i
  );
  if (!m) return;
  els.magX.textContent = m[1];
  els.magY.textContent = m[2];
  els.magZ.textContent = m[3];
  els.magD.textContent = `${m[4]} mT`;
  lastDelta = parseFloat(m[4]);
  updateDeltaBar(m[4]);

  const state = m[5].toUpperCase();
  els.magState.textContent = state;
  els.magState.className = `state-badge ${STATE_CLASS[state] || "state-dormant"}`;

  const near = m[6].toUpperCase() === "YES";
  els.magPresent.textContent = near ? "Yes" : "No";
  els.magPresent.className = near ? "sigil-yes" : "sigil-no";

  const trig = line.match(/\btrig=([-\d.]+)/i);
  const rel = line.match(/\brel=([-\d.]+)/i);
  if (trig) setOnStone(els.boardTrig, trig[1]);
  if (rel) setOnStone(els.boardRel, rel[1]);
}

async function startReadLoop() {
  if (!port?.readable) return;
  readLoopAbort = new AbortController();
  reader = port.readable.getReader();
  const dec = new TextDecoder();
  let buf = "";

  try {
    while (!readLoopAbort.signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split(/\r?\n/);
      buf = parts.pop() || "";
      for (const line of parts) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        log(trimmed);
        if (trimmed.startsWith("[mag]")) parseMagLine(trimmed);
        if (trimmed.startsWith("[cfg]")) parseCfgLine(trimmed);
      }
    }
  } catch (e) {
    if (!readLoopAbort?.signal.aborted) {
      log(e.message || String(e), { err: true });
    }
  } finally {
    try { reader?.releaseLock(); } catch (_) {}
    reader = null;
  }
}

async function writeSerial(text) {
  if (!writer) throw new Error("Not connected");
  if (writer.ready) await writer.ready;
  await writer.write(new TextEncoder().encode(text));
}

async function sendCmd(ch) {
  await writeSerial(ch);
  log(`→ sent '${ch}'`);
}

async function pushThresholds() {
  syncConfigFromForm();
  persistConfig();
  if (lastDelta != null && Number.isFinite(lastDelta)) updateDeltaBar(String(lastDelta));
  if (!writer) {
    log("Thresholds saved here — link the stone to apply");
    return;
  }
  await writeSerial(`=T${config.triggerThreshold}\r\n=R${config.releaseThreshold}\r\n`);
  log(`Thresholds → stone  awaken ${config.triggerThreshold} / sleep ${config.releaseThreshold}`);
}

function scheduleThresholdPush() {
  if (lastDelta != null && Number.isFinite(lastDelta)) updateDeltaBar(String(lastDelta));
  clearTimeout(threshPushTimer);
  threshPushTimer = setTimeout(() => {
    pushThresholds().catch((e) => log(e.message, { err: true }));
  }, 80);
}

async function pushLiveToBoard({ silent = false, force = false, restartMagma = true } = {}) {
  syncConfigFromForm();
  persistConfig();
  const snap = JSON.stringify(liveSnapshot());
  const magmaNow = rangesPayload(config.magma);
  const magmaChanged = magmaNow !== lastMagmaPayload;
  if (!writer) {
    if (!silent) log("Saved in this browser — link the stone to apply live");
    return;
  }
  if (!force && snap === lastPushedJson) {
    if (!silent) log("Stone already has this map");
    return;
  }
  const bri = config.brightness || DEFAULT_CONFIG.brightness;
  const lines = [
    `=T${config.triggerThreshold}`,
    `=R${config.releaseThreshold}`,
    `=BO${bri.orb ?? 10}`,
    `=BM${bri.magma ?? 15}`,
    `=BC${bri.crystal1 ?? 5}`,
    `=BD${bri.crystal2 ?? 5}`,
    `=BF${bri.fiber ?? 25}`,
    `=BE${bri.emerald ?? 10}`,
    `=O${rangesPayload(config.orb)}`,
    `=M${magmaNow}`,
    `=C${rangesPayload(config.crystal1)}`,
    `=D${rangesPayload(config.crystal2)}`,
    `=F${rangesPayload(config.fiber)}`,
    `=E${rangesPayload(config.emerald)}`,
    `=H${rangesPayload(config.hidden)}`,
  ];
  await writeSerial(`${lines.join("\r\n")}\r\n`);
  lastPushedJson = snap;
  lastMagmaPayload = magmaNow;
  if (!silent) {
    log(`Pushed live  Bri: orb=${bri.orb}% magma=${bri.magma}% c1=${bri.crystal1}% c2=${bri.crystal2}% fiber=${bri.fiber}% emerald=${bri.emerald}%  magma ${magmaNow || "(none)"}`);
  }

  if (restartMagma && magmaChanged) {
    sawMagmaRestart = false;
    await new Promise((r) => setTimeout(r, 150));
    if (sawMagmaRestart) {
      log("Fire line restarted — watch the crack run");
    } else {
      log("Retriggering so the new crack can animate…");
      await writeSerial("r");
      await new Promise((r) => setTimeout(r, 2300));
      await writeSerial("t");
    }
  }
}

function scheduleRangePush() {
  clearTimeout(livePushTimer);
  livePushTimer = setTimeout(() => {
    pushLiveToBoard({ force: true, restartMagma: !prog.open }).catch((e) => log(e.message, { err: true }));
    if (prog.open) renderStripGrid();
  }, 400);
}

async function connect() {
  if (!("serial" in navigator)) {
    throw new Error("Web Serial not supported");
  }
  const ports = await navigator.serial.getPorts();
  port = ports[0] || (await navigator.serial.requestPort({}));
  await port.open({ baudRate: BAUD });
  writer = port.writable.getWriter();
  setConnected(true);
  log("Linked to the relic at 115200 baud");
  startReadLoop();
  lastPushedJson = "";
  lastMagmaPayload = "";
  await pushLiveToBoard({ force: true, restartMagma: false });
  if (prog.open || prog.previewAll) {
    await sendProbeNow();
  }
}

async function disconnect() {
  if (writer && (prog.open || prog.previewAll)) {
    try { await writeSerial("=W\r\n"); } catch (_) {}
  }
  readLoopAbort?.abort();
  readLoopAbort = null;
  try { await writer?.close(); } catch (_) {}
  writer = null;
  try { await reader?.cancel(); } catch (_) {}
  reader = null;
  try { await port?.close(); } catch (_) {}
  port = null;
  setConnected(false);
  log("Link broken");
}

function dirLabel(start, end) {
  if (start === end) return "single";
  return start < end ? `${start}→${end}` : `${start}←${end}`;
}

function renderRangeSection(key, title, tag, desc, extraClass, showDirection) {
  const section = document.createElement("div");
  section.className = `range-section ${extraClass || ""}`;
  section.innerHTML = `
    <div class="range-section-head">
      <div>
        <h3>${title}</h3>
        <p class="range-desc">${desc}</p>
      </div>
      <span class="section-tag">${tag}</span>
    </div>
    <div class="range-rows" data-key="${key}"></div>
    <button type="button" class="add-range" data-key="${key}">+ Add segment</button>
  `;

  if (key !== "hidden") {
    const briRow = document.createElement("div");
    briRow.className = "section-bri-row";
    const curPct = config.brightness?.[key] ?? 10;
    briRow.innerHTML = `
      <span class="bri-label">Brightness:</span>
      <div class="bri-pills" role="group" aria-label="${title} brightness">
        <button type="button" class="bri-pill" data-section="${key}" data-pct="2">2%</button>
        <button type="button" class="bri-pill" data-section="${key}" data-pct="5">5%</button>
        <button type="button" class="bri-pill" data-section="${key}" data-pct="10">10%</button>
        <button type="button" class="bri-pill" data-section="${key}" data-pct="15">15%</button>
        <button type="button" class="bri-pill" data-section="${key}" data-pct="25">25%</button>
        <button type="button" class="bri-pill" data-section="${key}" data-pct="50">50%</button>
      </div>
      <span class="section-bri-val" id="briVal_${key}">${curPct}%</span>
    `;
    briRow.querySelectorAll(".bri-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        setSectionBrightness(key, Number(btn.dataset.pct)).catch((e) => log(e.message, { err: true }));
      });
    });
    section.insertBefore(briRow, section.querySelector(".range-rows"));
  }

  const rows = section.querySelector(".range-rows");
  const ranges = config[key] || [];
  ranges.forEach((r, i) => rows.appendChild(makeRangeRow(key, i, r, showDirection)));
  if (!ranges.length) rows.appendChild(makeRangeRow(key, 0, { start: "", end: "" }, showDirection));

  if (key === "magma") {
    const full = document.createElement("button");
    full.type = "button";
    full.className = "btn-full-strip";
    full.textContent = `Full-strip crack  0 → ${lastPixelIndex()}`;
    full.title = "Replace molten segments with one crack down the whole strip, then trigger to watch it run";
    full.addEventListener("click", () => {
      const last = lastPixelIndex();
      config.magma = [{ start: 0, end: last }];
      persistConfig();
      renderForm();
      pushLiveToBoard({ force: true })
        .then(() => {
          log(`Molten crack is 0→${last} (pixel ${last} is last of ${last + 1}). Place the sigil (t) to run the fire line.`);
        })
        .catch((e) => log(e.message, { err: true }));
    });
    section.appendChild(full);
  }

  return section;
}

function makeRangeRow(key, index, range, showDirection) {
  const row = document.createElement("div");
  row.className = "range-row";
  row.dataset.key = key;
  row.dataset.index = String(index);

  const start = document.createElement("input");
  start.type = "number";
  start.min = "0";
  start.max = String(Number(els.totalLeds.value) || 144);
  start.step = "1";
  start.inputMode = "numeric";
  start.value = String(range.start);
  start.title = "Start index (inclusive, zero-based). 0 is DIN.";

  const end = document.createElement("input");
  end.type = "number";
  end.min = "0";
  end.max = String(Number(els.totalLeds.value) || 144);
  end.step = "1";
  end.inputMode = "numeric";
  end.value = String(range.end);
  end.title = showDirection
    ? "End index — first→last is magma flow. 144 LEDs means last pixel is 143."
    : "End index (inclusive)";

  const dir = document.createElement("span");
  dir.className = "dir-label";
  if (showDirection) {
    const updateDir = () => {
      dir.textContent = dirLabel(Number(start.value), Number(end.value));
    };
    start.addEventListener("input", updateDir);
    end.addEventListener("input", updateDir);
    updateDir();
  } else {
    dir.textContent = "";
  }

  const swap = document.createElement("button");
  swap.type = "button";
  swap.className = "btn-icon";
  swap.textContent = "⇄";
  swap.title = "Reverse propagation direction";
  swap.addEventListener("click", () => {
    const s = start.value;
    start.value = end.value;
    end.value = s;
    start.dispatchEvent(new Event("input"));
  });

  const del = document.createElement("button");
  del.type = "button";
  del.className = "btn-icon";
  del.textContent = "×";
  del.title = "Remove segment";
  del.addEventListener("click", () => row.remove());

  row.append(start, end, dir, swap, del);
  return row;
}

function collectRangesFromDom() {
  const out = {};
  for (const key of ["orb", "magma", "crystal1", "crystal2", "fiber", "emerald", "hidden"]) {
    out[key] = [];
    document.querySelectorAll(`.range-row[data-key="${key}"]`).forEach((row) => {
      const inputs = row.querySelectorAll('input[type="number"]');
      if (inputs.length < 2) return;
      if (inputs[0].value === "" && inputs[1].value === "") return;
      const start = clampIndex(inputs[0].value);
      const end = clampIndex(inputs[1].value);
      if (out[key].length > 0 && start === 0 && end === 0) return;
      out[key].push({ start, end });
    });
  }
  return out;
}

function syncConfigFromForm() {
  config.totalLeds = Number(els.totalLeds.value) || DEFAULT_CONFIG.totalLeds;
  config.triggerThreshold = Number(els.triggerThresh.value) || DEFAULT_CONFIG.triggerThreshold;
  config.releaseThreshold = Number(els.releaseThresh.value) || DEFAULT_CONFIG.releaseThreshold;
  config.brightnessPct = normalizeBrightness(config.brightnessPct);
  Object.assign(config, collectRangesFromDom());
}

function renderForm() {
  config.brightnessPct = normalizeBrightness(config.brightnessPct);
  els.totalLeds.value = String(config.totalLeds);
  els.triggerThresh.value = String(config.triggerThreshold);
  els.releaseThresh.value = String(config.releaseThreshold);

  els.rangeSections.replaceChildren(
    renderRangeSection(
      "orb", "The Orb", "Radiance",
      "Warm core glow — all pixels in a range breathe together.",
      "orb", false,
    ),
    renderRangeSection(
      "magma", "Molten Cracks", "Fire line",
      "Heat runs from first index toward second with a traveling orangey pulse. Whole strip is 0→143 (144 typed in is clamped to the last LED). Delete extra segments to test one crack.",
      "magma", true,
    ),
    renderRangeSection(
      "crystal1", "Crystal Cluster I", "Amethyst",
      "First gem formation on the rock face.",
      "crystal", false,
    ),
    renderRangeSection(
      "crystal2", "Crystal Cluster II", "Amethyst",
      "Second gem formation — shimmers independently.",
      "crystal", false,
    ),
    renderRangeSection(
      "fiber", "Fiber Optics", "5-Strand Loom",
      "5 LEDs in a row feeding 5 optical fibers. Twinkling celestial filaments.",
      "fiber", false,
    ),
    renderRangeSection(
      "emerald", "Emerald Vein", "Verdant Shimmer",
      "Luminous green mineral shimmer — living jade and emerald seams across the stone.",
      "emerald", false,
    ),
    renderRangeSection(
      "hidden", "Sealed Sections", "Dark",
      "Pixels forced off — gaps, dead wire, or unused stone.",
      "hidden", false,
    ),
  );

  // Paint pills after section rows are mounted so per-section aria-pressed states apply.
  paintBrightnessPills();
  renderStripGrid();

  els.rangeSections.querySelectorAll(".add-range").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.key;
      const rows = btn.previousElementSibling;
      const showDir = key === "magma";
      rows.appendChild(makeRangeRow(key, rows.children.length, { start: "", end: "" }, showDir));
      scheduleRangePush();
    });
  });
}

function rangesToCpp(name, ranges) {
  if (!ranges.length) {
    return `static const LedRange ${name}[] = {\n  // (none)\n};`;
  }
  const lines = ranges.map((r) => `  {${r.start}, ${r.end}},`);
  return `static const LedRange ${name}[] = {\n${lines.join("\n")}\n};`;
}

function buildExportSnippet() {
  syncConfigFromForm();
  const c = config;
  const bri = c.brightness || DEFAULT_CONFIG.brightness;
  return `// --- Relic export (${new Date().toISOString().slice(0, 10)}) ---
// BTF-LIGHTING WS2812B ECO · 144 LEDs/m · GRB · paste into config.h

static const uint16_t TOTAL_LEDS = ${c.totalLeds};

${rangesToCpp("ORB_RANGES", c.orb)}
static const uint8_t ORB_RANGE_COUNT = sizeof(ORB_RANGES) / sizeof(ORB_RANGES[0]);

${rangesToCpp("MAGMA_RANGES", c.magma)}
static const uint8_t MAGMA_RANGE_COUNT = sizeof(MAGMA_RANGES) / sizeof(MAGMA_RANGES[0]);

${rangesToCpp("CRYSTAL_1_RANGES", c.crystal1)}
static const uint8_t CRYSTAL_1_RANGE_COUNT =
    sizeof(CRYSTAL_1_RANGES) / sizeof(CRYSTAL_1_RANGES[0]);

${rangesToCpp("CRYSTAL_2_RANGES", c.crystal2)}
static const uint8_t CRYSTAL_2_RANGE_COUNT =
    sizeof(CRYSTAL_2_RANGES) / sizeof(CRYSTAL_2_RANGES[0]);

${rangesToCpp("FIBER_RANGES", c.fiber)}
static const uint8_t FIBER_RANGE_COUNT =
    sizeof(FIBER_RANGES) / sizeof(FIBER_RANGES[0]);

${rangesToCpp("EMERALD_RANGES", c.emerald)}
static const uint8_t EMERALD_RANGE_COUNT =
    sizeof(EMERALD_RANGES) / sizeof(EMERALD_RANGES[0]);

${rangesToCpp("HIDDEN_RANGES", c.hidden)}
static const uint8_t HIDDEN_RANGE_COUNT =
    sizeof(HIDDEN_RANGES) / sizeof(HIDDEN_RANGES[0]);

static const float MAGNET_TRIGGER_THRESHOLD = ${c.triggerThreshold}f;
static const float MAGNET_RELEASE_THRESHOLD = ${c.releaseThreshold}f;

// Per-section brightness (0-100%)
static const uint8_t BRIGHTNESS_ORB      = ${bri.orb ?? 10};
static const uint8_t BRIGHTNESS_MAGMA    = ${bri.magma ?? 15};
static const uint8_t BRIGHTNESS_CRYSTAL1 = ${bri.crystal1 ?? 5};
static const uint8_t BRIGHTNESS_CRYSTAL2 = ${bri.crystal2 ?? 5};
static const uint8_t BRIGHTNESS_FIBER    = ${bri.fiber ?? 25};
static const uint8_t BRIGHTNESS_EMERALD  = ${bri.emerald ?? 10};
`;
}

async function checkSession() {
  try {
    const resp = await fetch("/api/auth/me");
    const data = await resp.json();
    if (!data.ok) window.location.href = "/login";
  } catch (_) { /* offline dev */ }
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

function handleShortcut(key) {
  const run = (fn) => fn().catch((e) => log(e.message, { err: true }));
  switch (key) {
    case "t":
      if (prog.open || prog.previewAll) {
        prog.previewAll = false;
        setProgrammerOpen(false, { sendOff: false });
      }
      if (!els.triggerBtn.disabled) run(() => sendCmd("t"));
      break;
    case "r":
      if (prog.open || prog.previewAll) {
        prog.previewAll = false;
        setProgrammerOpen(false, { sendOff: false });
      }
      if (!els.resetBtn.disabled) run(() => sendCmd("r"));
      break;
    case "c":
      if (!els.calBtn.disabled) run(() => sendCmd("c"));
      break;
    case "p":
      if (!els.printBtn.disabled) run(() => sendCmd("p"));
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------------------
// Interactive Strip Programmer (live pixel walk + drag + assign)
// ---------------------------------------------------------------------------

const PROG_SECTIONS = [
  { key: "crystal1", label: "Crystal I", code: "C", multi: false },
  { key: "orb", label: "Orb (Hand)", code: "O", multi: false },
  { key: "crystal2", label: "Crystal II", code: "D", multi: false },
  { key: "magma", label: "Molten Cracks", code: "M", multi: true },
  { key: "emerald", label: "Emerald (Green)", code: "E", multi: true },
  { key: "fiber", label: "Fiber (5-Strand)", code: "F", multi: false },
  { key: "hidden", label: "Sealed / Dark", code: "H", multi: true },
];

const prog = {
  open: false,
  previewAll: false,
  section: "crystal1",
  start: 0,
  end: 4,
  dragging: false,
  dragAnchor: 0,
  probeTimer: null,
};

function currentProgSectionMeta() {
  return PROG_SECTIONS.find((s) => s.key === prog.section) || PROG_SECTIONS[0];
}

function updateProgrammerStatusPill() {
  if (!els.progStatusPill || !els.progToggleBtn) return;
  if (prog.open) {
    els.progStatusPill.textContent = writer ? "Live on stone" : "Ready (unlinked)";
    els.progStatusPill.className = writer ? "status-chip status-on" : "status-chip status-off";
    els.progToggleBtn.textContent = "Exit programmer";
  } else if (prog.previewAll) {
    els.progStatusPill.textContent = writer ? "Previewing all" : "Off";
    els.progStatusPill.className = writer ? "status-chip status-on" : "status-chip status-off";
    els.progToggleBtn.textContent = "Open programmer";
  } else {
    els.progStatusPill.textContent = "Off";
    els.progStatusPill.className = "status-chip status-off";
    els.progToggleBtn.textContent = "Open programmer";
  }
  if (els.progPreviewAllBtn) {
    els.progPreviewAllBtn.textContent = prog.previewAll ? "Stop preview" : "Preview all";
  }
}

async function sendProbeNow() {
  if (!writer) return;
  if (prog.open) {
    const meta = currentProgSectionMeta();
    const s = clampIndex(prog.start);
    const e = clampIndex(prog.end);
    await writeSerial(`=W${s},${e},${meta.code}\r\n`);
  } else if (prog.previewAll) {
    await writeSerial("=Wall\r\n");
  } else {
    await writeSerial("=W\r\n");
  }
}

function scheduleProbeSend() {
  if (!writer || (!prog.open && !prog.previewAll)) return;
  clearTimeout(prog.probeTimer);
  prog.probeTimer = setTimeout(() => {
    sendProbeNow().catch((e) => log(e.message, { err: true }));
  }, 35);
}

function setProgrammerOpen(on, { sendOff = true } = {}) {
  prog.open = on;
  if (on) prog.previewAll = false;
  if (els.progBody) {
    els.progBody.classList.toggle("hidden", !on);
  }
  updateProgrammerStatusPill();
  if (on) {
    renderProgrammerPills();
    renderStripGrid();
    syncProgrammerInputs();
    if (writer) sendProbeNow().catch((e) => log(e.message, { err: true }));
  } else if (sendOff && writer) {
    sendProbeNow().catch((e) => log(e.message, { err: true }));
  }
}

function ownerMapForStrip() {
  const owners = new Map();
  // Priority: later entries win visually if overlapping; hidden shown distinctly.
  for (const key of ["emerald", "fiber", "crystal2", "crystal1", "magma", "orb", "hidden"]) {
    for (const r of config[key] || []) {
      const lo = Math.min(clampIndex(r.start), clampIndex(r.end));
      const hi = Math.max(clampIndex(r.start), clampIndex(r.end));
      for (let i = lo; i <= hi; i++) {
        owners.set(i, key);
      }
    }
  }
  return owners;
}

function renderProgrammerPills() {
  if (!els.progSectionPills) return;
  els.progSectionPills.replaceChildren(
    ...PROG_SECTIONS.map((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prog-sec-pill";
      btn.dataset.sec = s.key;
      btn.setAttribute("aria-pressed", String(prog.section === s.key));
      btn.innerHTML = `<span class="dot" aria-hidden="true"></span><span>${s.label}</span>`;
      btn.addEventListener("click", () => {
        prog.section = s.key;
        const existing = config[s.key]?.[0];
        if (existing && Number.isFinite(Number(existing.start)) && Number.isFinite(Number(existing.end))) {
          prog.start = clampIndex(existing.start);
          prog.end = clampIndex(existing.end);
        }
        renderProgrammerPills();
        syncProgrammerInputs();
        updateStripSelectionHighlight();
        scheduleProbeSend();
      });
      return btn;
    }),
  );
  updateAssignButtons();
}

function updateAssignButtons() {
  const meta = currentProgSectionMeta();
  const s = clampIndex(prog.start);
  const e = clampIndex(prog.end);
  if (!els.progAssignPrimaryBtn || !els.progAssignSecondaryBtn) return;
  if (meta.multi) {
    els.progAssignPrimaryBtn.textContent = `+ Add ${s}→${e} to ${meta.label}`;
    els.progAssignSecondaryBtn.textContent = `Replace ${meta.label} with ${s}→${e}`;
  } else {
    els.progAssignPrimaryBtn.textContent = `Set ${meta.label} to ${s}→${e}`;
    els.progAssignSecondaryBtn.textContent = `+ Add extra segment to ${meta.label}`;
  }
}

function syncProgrammerInputs() {
  const s = clampIndex(prog.start);
  const e = clampIndex(prog.end);
  prog.start = s;
  prog.end = e;
  if (els.progStartInput) els.progStartInput.value = String(s);
  if (els.progEndInput) els.progEndInput.value = String(e);
  const count = Math.abs(e - s) + 1;
  if (els.progSelBadge) {
    els.progSelBadge.textContent = `${s} → ${e} (${count} LED${count === 1 ? "" : "s"})`;
  }
  document.querySelectorAll(".prog-width").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.width) === count));
  });
  updateAssignButtons();
}

function renderStripGrid() {
  if (!els.stripGrid) return;
  const total = Math.max(1, Math.min(500, Number(els.totalLeds?.value) || config.totalLeds || 144));
  const owners = ownerMapForStrip();
  const rowSize = 24;
  const rows = [];

  for (let rowStart = 0; rowStart < total; rowStart += rowSize) {
    const row = document.createElement("div");
    row.className = "strip-row";

    const label = document.createElement("span");
    label.className = "strip-row-label";
    label.textContent = `${rowStart}–${Math.min(total - 1, rowStart + rowSize - 1)}`;
    row.appendChild(label);

    const rowEnd = Math.min(total, rowStart + rowSize);
    for (let i = rowStart; i < rowEnd; i++) {
      const cell = document.createElement("div");
      cell.className = "led-cell";
      cell.dataset.idx = String(i);
      const owner = owners.get(i);
      if (owner) cell.classList.add(`sec-${owner}`);
      cell.textContent = i % 5 === 0 || i === total - 1 ? String(i) : "";
      cell.title = owner ? `LED ${i} (${owner})` : `LED ${i}`;
      row.appendChild(cell);
    }
    rows.push(row);
  }

  els.stripGrid.replaceChildren(...rows);
  updateStripSelectionHighlight();
}

function updateStripSelectionHighlight() {
  if (!els.stripGrid) return;
  const lo = Math.min(clampIndex(prog.start), clampIndex(prog.end));
  const hi = Math.max(clampIndex(prog.start), clampIndex(prog.end));
  const targetCls = `target-${prog.section}`;
  els.stripGrid.querySelectorAll(".led-cell").forEach((cell) => {
    const idx = Number(cell.dataset.idx);
    const selected = idx >= lo && idx <= hi;
    cell.classList.toggle("is-selected", selected);
    for (const s of PROG_SECTIONS) {
      cell.classList.remove(`target-${s.key}`);
    }
    if (selected) cell.classList.add(targetCls);
  });
}

function setSelection(start, end) {
  prog.start = clampIndex(start);
  prog.end = clampIndex(end);
  syncProgrammerInputs();
  updateStripSelectionHighlight();
  scheduleProbeSend();
}

function pushWindow(delta) {
  const maxIdx = lastPixelIndex();
  const s = clampIndex(prog.start);
  const e = clampIndex(prog.end);
  const span = Math.abs(e - s);
  const forward = s <= e;
  let newLo = (forward ? s : e) + delta;
  newLo = Math.max(0, Math.min(maxIdx - span, newLo));
  const newHi = newLo + span;
  if (forward) {
    setSelection(newLo, newHi);
  } else {
    setSelection(newHi, newLo);
  }
}

async function assignSelectionToSection(appendMode) {
  const meta = currentProgSectionMeta();
  const range = { start: clampIndex(prog.start), end: clampIndex(prog.end) };
  if (!Array.isArray(config[meta.key])) config[meta.key] = [];

  if (appendMode) {
    const duplicate = config[meta.key].some(
      (r) => Number(r.start) === range.start && Number(r.end) === range.end,
    );
    if (!duplicate) config[meta.key].push(range);
  } else {
    config[meta.key] = [range];
  }

  persistConfig();
  renderForm();
  updateAssignButtons();
  log(`Saved ${range.start}→${range.end} to ${meta.label} (${config[meta.key].length} segment${config[meta.key].length === 1 ? "" : "s"})`);

  if (writer) {
    await pushLiveToBoard({ force: true, restartMagma: false });
    await sendProbeNow();
  }
}

function initProgrammer() {
  if (!els.programmerPanel && !$("programmerPanel")) return;

  renderProgrammerPills();
  syncProgrammerInputs();
  renderStripGrid();
  updateProgrammerStatusPill();

  els.progToggleBtn?.addEventListener("click", () => {
    setProgrammerOpen(!prog.open);
  });

  els.progPreviewAllBtn?.addEventListener("click", () => {
    prog.previewAll = !prog.previewAll;
    if (prog.previewAll && prog.open) {
      setProgrammerOpen(false, { sendOff: false });
    }
    updateProgrammerStatusPill();
    if (!writer) {
      log("Link the stone first to preview live");
      return;
    }
    pushLiveToBoard({ force: true, restartMagma: false })
      .then(() => sendProbeNow())
      .catch((e) => log(e.message, { err: true }));
  });

  // Drag-to-select across strip cells
  els.stripGrid?.addEventListener("pointerdown", (e) => {
    const cell = e.target.closest(".led-cell");
    if (!cell) return;
    e.preventDefault();
    const idx = Number(cell.dataset.idx);
    prog.dragging = true;
    prog.dragAnchor = idx;
    els.stripGrid.setPointerCapture?.(e.pointerId);
    setSelection(idx, idx);
  });

  els.stripGrid?.addEventListener("pointermove", (e) => {
    if (!prog.dragging) return;
    const hit = document.elementFromPoint(e.clientX, e.clientY);
    const cell = hit?.closest?.(".led-cell");
    if (!cell) return;
    const idx = Number(cell.dataset.idx);
    if (idx !== prog.end) {
      setSelection(prog.dragAnchor, idx);
    }
  });

  const endDrag = () => {
    prog.dragging = false;
  };
  els.stripGrid?.addEventListener("pointerup", endDrag);
  els.stripGrid?.addEventListener("pointercancel", endDrag);

  document.querySelectorAll(".prog-push").forEach((btn) => {
    btn.addEventListener("click", () => pushWindow(Number(btn.dataset.delta)));
  });

  document.querySelectorAll(".prog-width").forEach((btn) => {
    btn.addEventListener("click", () => {
      const w = Number(btn.dataset.width);
      const s = clampIndex(prog.start);
      const e = Math.min(lastPixelIndex(), s + w - 1);
      setSelection(s, e);
    });
  });

  els.progStartDec?.addEventListener("click", () => setSelection(prog.start - 1, prog.end));
  els.progStartInc?.addEventListener("click", () => setSelection(prog.start + 1, prog.end));
  els.progEndDec?.addEventListener("click", () => setSelection(prog.start, prog.end - 1));
  els.progEndInc?.addEventListener("click", () => setSelection(prog.start, prog.end + 1));
  els.progFlipBtn?.addEventListener("click", () => setSelection(prog.end, prog.start));

  els.progStartInput?.addEventListener("input", () => {
    if (els.progStartInput.value === "") return;
    setSelection(els.progStartInput.value, prog.end);
  });
  els.progEndInput?.addEventListener("input", () => {
    if (els.progEndInput.value === "") return;
    setSelection(prog.start, els.progEndInput.value);
  });

  els.progAssignPrimaryBtn?.addEventListener("click", () => {
    const meta = currentProgSectionMeta();
    assignSelectionToSection(meta.multi).catch((e) => log(e.message, { err: true }));
  });
  els.progAssignSecondaryBtn?.addEventListener("click", () => {
    const meta = currentProgSectionMeta();
    assignSelectionToSection(!meta.multi).catch((e) => log(e.message, { err: true }));
  });
}

function init() {
  if (!("serial" in navigator)) {
    els.serialWarn.classList.remove("hidden");
    els.connectBtn.disabled = true;
  }

  renderForm();
  initProgrammer();
  checkSession();

  els.connectBtn.addEventListener("click", () => connect().catch((e) => log(e.message, { err: true })));
  els.disconnectBtn.addEventListener("click", () => disconnect().catch((e) => log(e.message, { err: true })));
  els.triggerBtn.addEventListener("click", () => sendCmd("t").catch((e) => log(e.message, { err: true })));
  els.resetBtn.addEventListener("click", () => sendCmd("r").catch((e) => log(e.message, { err: true })));
  els.calBtn.addEventListener("click", () => sendCmd("c").catch((e) => log(e.message, { err: true })));
  els.printBtn.addEventListener("click", () => sendCmd("p").catch((e) => log(e.message, { err: true })));

  els.saveBtn.addEventListener("click", () => {
    syncConfigFromForm();
    persistConfig();
    log("Map saved in this browser");
    pushLiveToBoard({ force: true }).catch((e) => log(e.message, { err: true }));
  });

  if (els.pushBtn) {
    els.pushBtn.addEventListener("click", () => {
      pushLiveToBoard({ force: true }).catch((e) => log(e.message, { err: true }));
    });
  }

  document.querySelectorAll("#briPills .bri-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pct = Number(btn.dataset.pct);
      config.brightnessPct = pct;
      if (!config.brightness) config.brightness = {};
      for (const sec of ["orb", "magma", "crystal1", "crystal2", "fiber", "emerald"]) {
        config.brightness[sec] = pct;
      }
      paintBrightnessPills();
      persistConfig();
      pushLiveToBoard({ force: true }).catch((e) => log(e.message, { err: true }));
    });
  });

  els.triggerThresh.addEventListener("input", scheduleThresholdPush);
  els.triggerThresh.addEventListener("change", scheduleThresholdPush);
  els.releaseThresh.addEventListener("input", scheduleThresholdPush);
  els.releaseThresh.addEventListener("change", scheduleThresholdPush);
  els.totalLeds.addEventListener("input", () => {
    renderStripGrid();
    syncProgrammerInputs();
    scheduleRangePush();
  });
  els.rangeSections.addEventListener("input", () => {
    syncConfigFromForm();
    renderStripGrid();
    scheduleRangePush();
  });
  els.rangeSections.addEventListener("click", (e) => {
    if (e.target.closest(".btn-icon")) {
      syncConfigFromForm();
      renderStripGrid();
      scheduleRangePush();
    }
  });

  els.exportBtn.addEventListener("click", () => {
    els.exportText.value = buildExportSnippet();
    els.exportDialog.showModal();
  });

  els.copyExportBtn.addEventListener("click", async () => {
    await navigator.clipboard.writeText(els.exportText.value);
    log("Inscription copied");
  });

  els.resetCfgBtn.addEventListener("click", () => {
    if (!confirm("Restore the default stone map?")) return;
    config = structuredClone(DEFAULT_CONFIG);
    persistConfig();
    renderForm();
    log("Default map restored");
    pushLiveToBoard({ force: true }).catch((e) => log(e.message, { err: true }));
  });

  els.clearLogBtn.addEventListener("click", () => {
    els.serialLog.textContent = "";
  });

  els.logoutBtn.addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/login";
  });

  document.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    if (els.exportDialog.open) return;
    if (isTypingTarget(document.activeElement)) return;
    if (prog.open && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      e.preventDefault();
      const step = e.shiftKey ? 5 : 1;
      pushWindow(e.key === "ArrowRight" ? step : -step);
      return;
    }
    const key = e.key.length === 1 ? e.key.toLowerCase() : "";
    if (!"trcp".includes(key)) return;
    e.preventDefault();
    handleShortcut(key);
  });
}

init();
