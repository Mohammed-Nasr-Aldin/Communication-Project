import { useCallback, useEffect, useMemo, useRef, useState } from "react";

// src/App.jsx

// Equation typography: turns f_IF, fLO, sᵢ, ^2n ... into real subscripts / superscripts
var MATH_TOKEN =
  /(Δf|Bm|ω|[fQWPF])_(c[ᵢj0-9]?|IF|LO|RF|LP|img|image|signal|High|min|j|L|H)|\b(f)(IF|LO|Img|image|c1|c)\b|\b(F)(s)\b|\b(Q) (IF|RF)\b|\b(W)(LP)\b|([ᵢ])|\^(\([^()]*(?:\([^()]*\))?[^()]*\)|2n)/g;
function mathParts(text) {
  const parts = [];
  let last = 0;
  for (const m of String(text).matchAll(MATH_TOKEN)) {
    if (m.index > last) parts.push({ t: text.slice(last, m.index) });
    if (m[12]) parts.push({ t: m[12].replace(/^\((.*)\)$/, "$1"), sup: true });
    else if (m[11]) parts.push({ t: "i", sub: true });
    else {
      const base = m[1] || m[3] || m[5] || m[7] || m[9];
      const low = m[2] || m[4] || m[6] || m[8] || m[10];
      parts.push({ t: base }, { t: low.replace("ᵢ", "i"), sub: true });
    }
    last = m.index + m[0].length;
  }
  if (last < String(text).length) parts.push({ t: String(text).slice(last) });
  return parts;
}
function tex(text) {
  if (typeof text !== "string") return text;
  const parts = mathParts(text);
  if (!parts.some((x) => x.sub || x.sup)) return text;
  return (
    <span>
      {parts.map((x, i) =>
        x.sub ? (
          <sub key={i}>{x.t}</sub>
        ) : x.sup ? (
          <sup key={i}>{x.t}</sup>
        ) : (
          x.t
        ),
      )}
    </span>
  );
}
function texSvg(text) {
  let shift = 0;
  return mathParts(text).map((x, i) => {
    const want = x.sub ? 3 : x.sup ? -5 : 0;
    const dy = want - shift;
    shift = want;
    return (
      <tspan key={i} dy={dy} fontSize={want ? "75%" : undefined}>
        {x.t}
      </tspan>
    );
  });
}
// same thing for text drawn on a canvas
function fillMath(c, text, x, y) {
  const parts = mathParts(text),
    font = c.font,
    align = c.textAlign;
  const small = font.replace(/(\d+)px/, (_, n) => Math.round(n * 0.78) + "px");
  const width = (q) => {
    c.font = q.sub || q.sup ? small : font;
    return c.measureText(q.t).width;
  };
  const total = parts.reduce((sum, q) => sum + width(q), 0);
  let at =
    align === "center" ? x - total / 2 : align === "right" ? x - total : x;
  c.textAlign = "left";
  parts.forEach((q) => {
    const w = width(q);
    c.fillText(q.t, at, y + (q.sub ? 3 : q.sup ? -4 : 0));
    at += w;
  });
  c.font = font;
  c.textAlign = align;
}

// src/dsp/fft.js
var TW = {};
function twiddles(n) {
  if (!TW[n]) {
    const c = new Float64Array(n / 2),
      s = new Float64Array(n / 2);
    for (let k = 0; k < n / 2; k++) {
      c[k] = Math.cos((2 * Math.PI * k) / n);
      s[k] = -Math.sin((2 * Math.PI * k) / n);
    }
    TW[n] = [c, s];
  }
  return TW[n];
}
var nextPow2 = (n) => {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
};
function fft(re, im, inv) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  const [C, S] = twiddles(n);
  for (let len = 2; len <= n; len <<= 1) {
    const h = len >> 1,
      st = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < h; k++) {
        const wr = C[k * st],
          wi = inv ? -S[k * st] : S[k * st];
        const a = i + k,
          b = a + h;
        const xr = re[b] * wr - im[b] * wi,
          xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
  if (inv)
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
}
function filterFD(x, Fs, H2) {
  const N = x.length,
    M = nextPow2(2 * N);
  const re = new Float64Array(M),
    im = new Float64Array(M);
  re.set(x);
  fft(re, im, false);
  for (let k = 0; k < M; k++) {
    const f = ((k <= M / 2 ? k : k - M) * Fs) / M,
      g = H2(Math.abs(f));
    re[k] *= g;
    im[k] *= g;
  }
  fft(re, im, true);
  return re.slice(0, N);
}
var SPECTRA = new WeakMap();
function specOf(x, cfg) {
  let r = SPECTRA.get(x);
  if (r) return r;
  const P = nextPow2((cfg.fast ? 4 : 8) * x.length);
  const re = new Float64Array(P),
    im = new Float64Array(P);
  re.set(x);
  fft(re, im, false);
  const pos = new Float32Array(P / 2),
    dt = 1 / cfg.Fs;
  let max = 0;
  for (let k = 0; k < P / 2; k++) {
    pos[k] = Math.hypot(re[k], im[k]) * dt;
    if (pos[k] > max) max = pos[k];
  }
  r = { pos, df: cfg.Fs / P, max };
  SPECTRA.set(x, r);
  return r;
}
function bw1pct(rec) {
  if (rec.bw != null) return rec.bw;
  let k = rec.pos.length - 1;
  while (k > 0 && rec.pos[k] < 0.01 * rec.max) k--;
  rec.bw = k * rec.df;
  return rec.bw;
}
var BW_CACHE = {};
function messageBandwidth(f0, T = 5) {
  if (BW_CACHE[f0] != null) return BW_CACHE[f0];
  const S = (x) =>
    Math.abs(x) < 1e-9 ? T : Math.sin(Math.PI * T * x) / (Math.PI * x);
  const c = Math.cos(Math.PI * T * f0),
    s = Math.sin(Math.PI * T * f0);
  const mag = (f) => {
    const a = S(f - f0),
      b = S(f + f0);
    return 0.5 * Math.hypot(c * (a + b), s * (a - b));
  };
  const step = 0.01,
    n = 2e4,
    arr = new Float32Array(n);
  let max = 0;
  for (let i = 0; i < n; i++) {
    arr[i] = mag(i * step);
    if (arr[i] > max) max = arr[i];
  }
  let k = n - 1;
  while (k > 0 && arr[k] < 0.01 * max) k--;
  BW_CACHE[f0] = k * step;
  return BW_CACHE[f0];
}
var mulberry = (seed) => () => {
  seed = (seed + 1831565813) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

// src/dsp/model.js
var getConfig = (fast) =>
  fast
    ? { Fs: 5e3, t0: -1, t1: 6, N: 35e3, fast: true }
    : { Fs: 1e4, t0: -2, t1: 8, N: 1e5, fast: false };
var DEFAULTS = {
  ch: 0,
  f: [20, 18, 22],
  fc: [200, 400, 600],
  amp: 1,
  mute: [false, false, false],
  fif: 100,
  side: "high",
  loMode: "auto",
  loManual: 300,
  rfOn: false,
  rfType: "practical",
  rfOrder: 3,
  rfB: 30,
  ifOn: true,
  ifW: 30,
  lpOn: true,
  lpW: 30,
  phase: 0,
  noiseOn: false,
  snr: 10,
  fast: false,
  target: 40,
};
var clamp = (v, a, b) => Math.min(b, Math.max(a, v));
function derive(p) {
  const sgn = p.side === "high" ? 1 : -1,
    fc = p.fc[p.ch];
  let fLO = p.loMode === "auto" ? fc + sgn * p.fif : p.loManual;
  const fLObad = fLO <= 0;
  fLO = Math.max(fLO, 1);
  return {
    sgn,
    fc,
    fLO,
    fLObad,
    fImg: Math.abs(2 * fLO - fc),
    B: Math.max(p.rfB, 0.5),
    W: Math.max(p.ifW, 0.5),
    Wl: Math.max(p.lpW, 0.5),
  };
}
function rfAttenuation(p, fc, f) {
  const B = Math.max(p.rfB, 0.5);
  if (p.rfType === "ideal") return Math.abs(f - fc) <= B ? 0 : Infinity;
  return 10 * Math.log10(1 + Math.pow(Math.abs(f - fc) / B, 2 * p.rfOrder));
}
var Hrf = (p, fc) => (f) => {
  const B = Math.max(p.rfB, 0.5);
  if (p.rfType === "ideal") return Math.abs(f - fc) <= B ? 1 : 0;
  return Math.sqrt(1 / (1 + Math.pow(Math.abs(f - fc) / B, 2 * p.rfOrder)));
};
var Hif = (p) => (f) => (Math.abs(f - p.fif) <= Math.max(p.ifW, 0.5) ? 1 : 0);
var Hlp = (p) => (f) => (f <= Math.max(p.lpW, 0.5) ? 1 : 0);
function imageChannel(p, d) {
  for (let j = 0; j < 3; j++) {
    if (
      j !== p.ch &&
      !p.mute[j] &&
      Math.abs(d.fImg - p.fc[j]) <= messageBandwidth(p.f[j])
    )
      return j;
  }
  return -1;
}
function rmse(a, b, cfg) {
  const i0 = Math.round((0.5 - cfg.t0) * cfg.Fs),
    i1 = Math.round((4.5 - cfg.t0) * cfg.Fs);
  let s = 0;
  for (let i = i0; i < i1; i++) {
    const e = a[i] - b[i];
    s += e * e;
  }
  return Math.sqrt(s / (i1 - i0));
}
var tick = () => new Promise((resolve) => setTimeout(resolve, 0));
var STALE = "stale";
function makeMessage(f, amp, cfg) {
  const m = new Float64Array(cfg.N);
  for (let i = 0; i < cfg.N; i++) {
    const t = cfg.t0 + i / cfg.Fs;
    if (t > 0 && t < 5) m[i] = amp * Math.cos(2 * Math.PI * f * t);
  }
  return m;
}
function modulate(m, fc, cfg) {
  const s = new Float64Array(cfg.N);
  for (let i = 0; i < cfg.N; i++)
    s[i] = m[i] * Math.cos(2 * Math.PI * fc * (cfg.t0 + i / cfg.Fs));
  return s;
}
function addSignals(list, N) {
  const out = new Float64Array(N);
  for (const x of list) for (let i = 0; i < N; i++) out[i] += x[i];
  return out;
}
function addNoise(x, snrDb, cfg) {
  const rnd = mulberry(1234),
    out = new Float64Array(cfg.N);
  let power = 0,
    n = 0;
  for (let i = 0; i < cfg.N; i++) {
    const t = cfg.t0 + i / cfg.Fs;
    if (t > 0 && t < 5) {
      power += x[i] ** 2;
      n++;
    }
  }
  const sigma = Math.sqrt(power / Math.max(n, 1) / Math.pow(10, snrDb / 10));
  for (let i = 0; i < cfg.N; i++) {
    out[i] =
      x[i] +
      sigma *
        Math.sqrt(-2 * Math.log(rnd() + 1e-12)) *
        Math.cos(2 * Math.PI * rnd());
  }
  return out;
}
function mixWith(x, f0, phaseDeg, cfg) {
  const out = new Float64Array(cfg.N),
    ph = (phaseDeg * Math.PI) / 180;
  for (let i = 0; i < cfg.N; i++)
    out[i] = 2 * x[i] * Math.cos(2 * Math.PI * f0 * (cfg.t0 + i / cfg.Fs) + ph);
  return out;
}
async function runChain(p, cache, alive) {
  const cfg = getConfig(p.fast),
    d = derive(p);
  const memo = async (name, key, fn) => {
    const hit = cache[name];
    if (hit && hit.k === key) return hit.v;
    await tick();
    if (alive && !alive()) throw STALE;
    const v = fn();
    cache[name] = { k: key, v };
    return v;
  };
  const kBase = JSON.stringify([p.f, p.fc, p.amp, p.mute, p.fast]);
  const base = await memo("base", kBase, () => {
    const mAll = p.f.map((f) => makeMessage(f, p.amp, cfg));
    const sAll = mAll.map((m2, c) =>
      p.mute[c] ? new Float64Array(cfg.N) : modulate(m2, p.fc[c], cfg),
    );
    return { mAll, sAll, fdm: addSignals(sAll, cfg.N) };
  });
  const kRx = kBase + JSON.stringify([p.noiseOn, p.snr]);
  const rx = await memo("rx", kRx, () =>
    p.noiseOn ? addNoise(base.fdm, p.snr, cfg) : base.fdm,
  );
  const kRf = kRx + JSON.stringify([d.fc, p.rfOn, p.rfType, p.rfOrder, p.rfB]);
  const rf = await memo("rf", kRf, () =>
    p.rfOn ? filterFD(rx, cfg.Fs, Hrf(p, d.fc)) : rx,
  );
  const kMix = kRf + JSON.stringify([d.fLO]);
  const mix = await memo("mix", kMix, () => mixWith(rf, d.fLO, 0, cfg));
  const kIf = kMix + JSON.stringify([p.ifOn, p.ifW, p.fif]);
  const y = await memo("y", kIf, () =>
    p.ifOn ? filterFD(mix, cfg.Fs, Hif(p)) : mix,
  );
  const kDet = kIf + JSON.stringify([p.phase]);
  const det = await memo("det", kDet, () => mixWith(y, p.fif, p.phase, cfg));
  const kLp = kDet + JSON.stringify([p.lpOn, p.lpW]);
  const lp = await memo("lp", kLp, () =>
    p.lpOn ? filterFD(det, cfg.Fs, Hlp(p)) : det,
  );
  const m = base.mAll[p.ch];
  return {
    cfg,
    d,
    p,
    mAll: base.mAll,
    sAll: base.sAll,
    m,
    s: base.sAll[p.ch],
    fdm: base.fdm,
    rx,
    rf,
    mix,
    y,
    det,
    lp,
    out: lp,
    rmse: rmse(lp, m, cfg),
  };
}
function buildReport(p, r) {
  const cfg = r ? r.cfg : getConfig(p.fast);
  const Bm = p.f.map((f) => messageBandwidth(f)),
    Bc = Bm.map((b) => 2 * b);
  const fL = p.fc.map((c, i) => c - Bm[i]),
    fH = p.fc.map((c, i) => c + Bm[i]);
  const s = p.side === "high" ? 1 : -1,
    d = derive(p),
    rows = [];
  const add = (a, b, unit = "") =>
    rows.push([a, typeof b === "number" ? +b.toFixed(2) : b, unit]);
  Bm.forEach((b, i) => add(`Message CH${i + 1} bandwidth (1%)`, b, "Hz"));
  Bc.forEach((b, i) => add(`Channel CH${i + 1} bandwidth`, b, "Hz"));
  add("Guard band CH1-CH2", fL[1] - fH[0], "Hz");
  add("Guard band CH2-CH3", fL[2] - fH[1], "Hz");
  add("Minimum carrier spacing", Math.max(...Bc), "Hz");
  const lo = p.fc.map((c) => c + s * p.fif);
  add("LO tuning range", `${Math.min(...lo)} to ${Math.max(...lo)}`, "Hz");
  p.fc.forEach((c, i) =>
    add(`Image of CH${i + 1}`, Math.abs(c + 2 * s * p.fif), "Hz"),
  );
  add("Minimum fIF", (Math.max(...fH) - p.fc[0]) / 2, "Hz");
  const hi = Math.max(
    ...p.fc.map((c, i) => c + Bm[i] + Math.abs(c + s * p.fif)),
  );
  add(
    "Highest mixer frequency",
    hi,
    `Hz (Fs/2 = ${cfg.Fs / 2}${hi >= cfg.Fs / 2 ? ", ALIASING" : ""})`,
  );
  const at = rfAttenuation(p, d.fc, d.fImg);
  add("RF attenuation at image", at === Infinity ? ">180" : at, "dB");
  add("Q RF = fc/2B", d.fc / (2 * d.B));
  add("Q IF = fIF/2W", p.fif / (2 * d.W));
  if (r) add("RMSE recovered vs message", r.rmse);
  return rows;
}

// src/dsp/audio.js
var PITCH = 20;
var ctx = null;
var src = null;
var gain = null;
function stopAudio() {
  if (src) {
    try {
      src.stop();
    } catch (e) {}
    src = null;
  }
}
function playSignal(y, cfg, volume = 0.15) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return false;
  ctx = ctx || new AC();
  ctx.resume();
  stopAudio();
  const i0 = Math.round((1 - cfg.t0) * cfg.Fs),
    n = 2 * cfg.Fs;
  const buf = ctx.createBuffer(1, n, cfg.Fs * PITCH);
  const out = buf.getChannelData(0);
  let peak = 1;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(y[i0 + i]));
  for (let i = 0; i < n; i++) out[i] = y[i0 + i] / peak;
  src = ctx.createBufferSource();
  gain = ctx.createGain();
  gain.gain.value = volume;
  src.buffer = buf;
  src.loop = true;
  src.connect(gain);
  gain.connect(ctx.destination);
  src.start();
  return true;
}

// src/dsp/measure.js
var fmt = (v) => (Number.isFinite(v) ? String(+v.toPrecision(3)) : "-");
var num = (v, n = 2) => (Number.isFinite(v) ? v.toFixed(n) : "-");
var toDb = (v) => 20 * Math.log10(Math.max(v, 1e-9));
var attText = (v) => (v === Infinity || v > 180 ? ">180" : v.toFixed(1));
function timeStats(y, cfg, a, b) {
  const i0 = Math.max(0, Math.ceil((a - cfg.t0) * cfg.Fs));
  const i1 = Math.min(y.length - 1, Math.floor((b - cfg.t0) * cfg.Fs));
  if (i1 <= i0) return null;
  let min = Infinity,
    max = -Infinity,
    sum = 0,
    sq = 0;
  for (let i = i0; i <= i1; i++) {
    const v = y[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sq += v * v;
  }
  const n = i1 - i0 + 1;
  return { min, max, pp: max - min, mean: sum / n, rms: Math.sqrt(sq / n) };
}
function findPeaks(rec, a, b, count = 3, gap = 8) {
  const k0 = Math.max(1, Math.ceil(a / rec.df)),
    k1 = Math.min(rec.pos.length - 2, Math.floor(b / rec.df));
  const cand = [];
  for (let k = k0; k <= k1; k++) {
    const v = rec.pos[k];
    if (v > 0.05 * rec.max && v >= rec.pos[k - 1] && v >= rec.pos[k + 1])
      cand.push(k);
  }
  cand.sort((i, j) => rec.pos[j] - rec.pos[i]);
  const out = [];
  for (const k of cand) {
    const f = k * rec.df;
    if (out.every((o) => Math.abs(o.f - f) > gap))
      out.push({ f, v: rec.pos[k] });
    if (out.length >= count) break;
  }
  return out;
}
function download(name, href) {
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  a.click();
}
var downloadText = (name, text, type = "text/plain") =>
  download(name, `data:${type};charset=utf-8,${encodeURIComponent(text)}`);

// src/data/blocks.js
var BLOCKS = [
  {
    id: "msg",
    name: "Messages",
    icon: "〜",
    out: "m",
    eq: "mᵢ(t) = A·cos(2πfᵢt), 0<t<5",
    about:
      "Three audio-like tones, one for each user. They all live at low frequency, so they cannot share a channel as they are.",
  },
  {
    id: "mod",
    name: "DSB-SC",
    icon: "⊗",
    out: "s",
    eq: "sᵢ(t) = mᵢ(t)·cos(2πf_cᵢt)",
    about:
      "Each message is multiplied by its own carrier. The spectrum moves to ±f_c with no carrier line.",
  },
  {
    id: "add",
    name: "Adder (FDM)",
    icon: "⊕",
    out: "fdm",
    eq: "x(t) = s₁ + s₂ + s₃",
    about:
      "The three modulated signals are added. They overlap in time but not in frequency.",
  },
  {
    id: "chan",
    name: "Channel",
    icon: "≋",
    out: "rx",
    opt: "noiseOn",
    eq: "r(t) = x(t) + n(t)",
    about:
      "The medium. Switch it ON to add white Gaussian noise at the chosen SNR.",
  },
  {
    id: "rf",
    name: "RF filter",
    icon: "⩘",
    out: "rf",
    opt: "rfOn",
    eq: "|H|² = 1 / (1 + ((f−f_c)/B)^2n)",
    about:
      "Passes the wanted station and attenuates the image frequency before mixing.",
  },
  {
    id: "mix",
    name: "Mixer + LO",
    icon: "✕",
    out: "mix",
    eq: "v(t) = 2·r(t)·cos(2πf_LO t)",
    about:
      "Shifts the wanted station down to the intermediate frequency. The image lands there too.",
  },
  {
    id: "if",
    name: "IF filter",
    icon: "▥",
    out: "y",
    opt: "ifOn",
    eq: "pass ||f| − f_IF| ≤ W",
    about: "A fixed band-pass filter that selects only what sits at f_IF.",
  },
  {
    id: "det",
    name: "Detector",
    icon: "◎",
    out: "det",
    eq: "d(t) = 2·y(t)·cos(2πf_IF t + φ)",
    about: "Coherent demodulator. A phase error φ scales the output by cos φ.",
  },
  {
    id: "lp",
    name: "Low-pass",
    icon: "⌒",
    out: "lp",
    opt: "lpOn",
    eq: "pass |f| ≤ W_LP",
    about: "Removes the double-frequency term and keeps the baseband message.",
  },
  {
    id: "out",
    name: "Output",
    icon: "▶",
    out: "out",
    eq: "m̂(t) ≈ m(t)·cos φ",
    about: "The recovered message. Compare it with the original.",
  },
];
var NODES = [
  ["m", "Message m(t)"],
  ["s", "Modulated s(t)"],
  ["fdm", "FDM x(t)"],
  ["rx", "Received r(t)"],
  ["rf", "After RF filter"],
  ["mix", "Mixer output"],
  ["y", "IF output"],
  ["det", "Detector output"],
  ["out", "Recovered"],
];
function ioOf(i, r) {
  const io = [
    [null, r.m],
    [r.m, r.s],
    [r.s, r.fdm],
    [r.fdm, r.rx],
    [r.rx, r.rf],
    [r.rf, r.mix],
    [r.mix, r.y],
    [r.y, r.det],
    [r.det, r.lp],
    [r.lp, r.out],
  ];
  return io[i];
}
var CH_COLORS = ["#f4a259", "#8cc084", "#c792ea"];
var COLORS = { in: "#6ea8ff", out: "#ff7a59", ref: "#7bd88f", err: "#e5c34b" };

// src/data/guide.js
var TOUR = [
  {
    sel: "title",
    title: "Welcome to the lab",
    text: "Three users share one channel (FDM) and a superheterodyne receiver picks one of them. This tour walks through the whole screen.",
  },
  {
    sel: "chain",
    title: "The signal chain",
    text: "Every box is a stage. Moving dots show the data path. Click a box to inspect it. When you switch a box OFF, the switch opens and the data detours around it on the bypass wire.",
    block: 6,
    tab: "sig",
  },
  {
    sel: "inspector",
    title: "Block inspector",
    text: 'This panel only shows the controls of the selected box. Use "All controls" if you want everything at once.',
  },
  {
    sel: "plots",
    title: "Four independent scopes",
    text: "Each plot has its own zoom, scale, cursors, statistics and export. Changing one does not disturb the others (unless you link them).",
    tab: "sig",
  },
  {
    sel: "rangebar",
    title: "The range bar",
    text: "Drag the two handles to stretch or compress the curve. Drag the middle to pan. Double-click to reset. Shift or Ctrl + mouse wheel over a plot zooms too.",
    tab: "sig",
  },
  {
    sel: "run",
    title: "Run the signal",
    text: "RUN plays the chain stage by stage so you can watch the signal change.",
  },
  {
    sel: "tabs",
    title: "More workspaces",
    text: "Image Lab, Filters, Spectrum Map, Radio Dial, Probe, Phase, Missions and Functions each look at the system from a different side.",
  },
  {
    sel: "results",
    title: "Live results and doctor",
    text: "Key numbers update on every change. The Signal Doctor names problems and offers a one-click fix.",
  },
  {
    sel: "tools",
    title: "Tools",
    text: "Undo, redo, snapshots, save, load, share link and the command palette (Ctrl+K). Enjoy.",
  },
];
var PRESETS = [
  { name: "Single channel", patch: { mute: [false, true, true] }, tab: "sig" },
  { name: "Full FDM, CH1", patch: {}, tab: "sig" },
  {
    name: "Image problem",
    patch: { fif: 100, rfOn: false, ch: 0 },
    tab: "image",
  },
  {
    name: "Fix 1: RF filter",
    patch: { fif: 100, rfOn: true, rfOrder: 3 },
    tab: "image",
  },
  { name: "Fix 2: IF = 250", patch: { fif: 250 }, tab: "image" },
  {
    name: "Noisy channel",
    patch: { fif: 250, noiseOn: true, snr: 3 },
    tab: "sig",
  },
  { name: "Phase error 60°", patch: { fif: 250, phase: 60 }, tab: "phase" },
  { name: "Quadrature null", patch: { fif: 250, phase: 90 }, tab: "phase" },
  { name: "IF filter too narrow", patch: { fif: 250, ifW: 10 }, tab: "filt" },
  {
    name: "Low-side injection",
    patch: { fif: 100, side: "low", ch: 1 },
    tab: "map",
  },
];
var clean = (p, r) => r && r.rmse < 0.02;
var MISSIONS = [
  {
    id: "first",
    title: "First contact",
    goal: "Receive CH2 with RMSE below 0.02.",
    hint: "Select CH2, then look at where its image falls.",
    check: (p, r) => p.ch === 1 && clean(p, r),
  },
  {
    id: "ghost",
    title: "Ghost buster",
    goal: "Keep fIF = 100 Hz on CH1 with all channels on, and still get RMSE below 0.02.",
    hint: "The RF filter is your friend.",
    check: (p, r) =>
      p.ch === 0 && p.fif === 100 && !p.mute.some(Boolean) && clean(p, r),
  },
  {
    id: "norf",
    title: "No front end",
    goal: "RF filter OFF, all channels on, CH1 clean.",
    hint: "Move the image to an empty part of the spectrum.",
    check: (p, r) =>
      !p.rfOn && p.ch === 0 && !p.mute.some(Boolean) && clean(p, r),
  },
  {
    id: "cheap",
    title: "Budget design",
    goal: "Reject the image by 40 dB or more with the lowest practical order (3 or less).",
    hint: "Order, bandwidth B and fIF all matter.",
    check: (p) => {
      const d = derive(p);
      return (
        p.rfOn &&
        p.rfType === "practical" &&
        p.rfOrder <= 3 &&
        rfAttenuation(p, d.fc, d.fImg) >= 40
      );
    },
  },
  {
    id: "half",
    title: "Half volume",
    goal: "Make the output amplitude half of the message using only the detector.",
    hint: "cos φ = 0.5",
    check: (p) => Math.abs(p.phase - 60) <= 1,
  },
  {
    id: "noise",
    title: "Storm night",
    goal: "SNR of 5 dB or lower and RMSE below 0.2.",
    hint: "Narrow filters let less noise through.",
    check: (p, r) => p.noiseOn && p.snr <= 5 && r && r.rmse < 0.2,
  },
  {
    id: "low",
    title: "Other side",
    goal: "Receive CH3 cleanly with low-side injection.",
    hint: "fLO = fc − fIF",
    check: (p, r) => p.side === "low" && p.ch === 2 && clean(p, r),
  },
  {
    id: "free",
    title: "Empty image",
    goal: "Choose settings where no channel sits on the image.",
    hint: 'Check "image falls on" in the results.',
    check: (p) => imageChannel(p, derive(p)) < 0,
  },
];
var QUIZ = [
  {
    q: "With high-side injection, fc = 200 Hz and fIF = 100 Hz, the image is at",
    a: ["100 Hz", "300 Hz", "400 Hz"],
    k: 2,
    why: "fimage = fc + 2·fIF = 400 Hz.",
  },
  {
    q: "Which filter can remove the image?",
    a: [
      "The IF filter",
      "The RF filter before the mixer",
      "The low-pass filter",
    ],
    k: 1,
    why: "After mixing, the image and the wanted signal share the same band.",
  },
  {
    q: "A detector phase error of 90° gives",
    a: ["Full output", "Half output", "Zero output"],
    k: 2,
    why: "The output is scaled by cos 90° = 0.",
  },
  {
    q: "In DSB-SC the transmitted spectrum contains",
    a: [
      "Two sidebands, no carrier line",
      "A carrier only",
      "One sideband only",
    ],
    k: 0,
    why: "The carrier is suppressed.",
  },
  {
    q: "Raising fIF makes image rejection by the RF filter",
    a: ["Easier", "Harder", "Unchanged"],
    k: 0,
    why: "The image moves farther from fc.",
  },
  {
    q: "FDM separates users in",
    a: ["Time", "Frequency", "Amplitude"],
    k: 1,
    why: "Each user has its own frequency band.",
  },
  {
    q: "A higher Butterworth order gives",
    a: ["A steeper roll-off", "A wider passband only", "More noise"],
    k: 0,
    why: "Attenuation grows about 20n dB per decade of offset.",
  },
  {
    q: "Q of a filter with centre 200 Hz and B = 30 Hz (2B total) is about",
    a: ["3.33", "6.67", "0.15"],
    k: 0,
    why: "Q = fc / 2B = 200/60.",
  },
];
var FUNCTIONS = [
  {
    name: "makeMessage",
    fn: makeMessage,
    math: "m(t) = A·cos(2πft) for 0 < t < 5, else 0",
    text: "Builds one gated message tone on the simulation time grid.",
  },
  {
    name: "modulate",
    fn: modulate,
    math: "s(t) = m(t)·cos(2πf_c t)",
    text: "DSB-SC modulation: moves the message spectrum to ±f_c.",
  },
  {
    name: "addSignals",
    fn: addSignals,
    math: "x(t) = Σ sᵢ(t)",
    text: "Sample-by-sample adder that forms the FDM composite.",
  },
  {
    name: "addNoise",
    fn: addNoise,
    math: "σ² = P_signal / 10^(SNR/10)",
    text: "Adds repeatable Gaussian noise (Box-Muller) with the requested SNR.",
  },
  {
    name: "mixWith",
    fn: mixWith,
    math: "y(t) = 2·x(t)·cos(2πf₀t + φ)",
    text: "Used for both the mixer and the coherent detector.",
  },
  {
    name: "filterFD",
    fn: filterFD,
    math: "Y(f) = X(f)·H(|f|)",
    text: "Zero-phase filtering: FFT, multiply by the magnitude response, inverse FFT.",
  },
  {
    name: "fft",
    fn: fft,
    math: "X[k] = Σ x[n]·e^(−j2πkn/N)",
    text: "In-place radix-2 Cooley-Tukey transform.",
  },
  {
    name: "specOf",
    fn: specOf,
    math: "|X(f)| ≈ |FFT{x}|·Δt",
    text: "Zero-padded magnitude spectrum, cached per signal.",
  },
  {
    name: "bw1pct",
    fn: bw1pct,
    math: "max f where |X(f)| ≥ 0.01·max|X|",
    text: "Measures the 1% bandwidth.",
  },
  {
    name: "derive",
    fn: derive,
    math: "f_LO = f_c ± f_IF,  f_img = |2f_LO − f_c|",
    text: "Computes the local oscillator and image frequencies from the settings.",
  },
  {
    name: "rfAttenuation",
    fn: rfAttenuation,
    math: "A = 10·log₁₀(1 + (|f−f_c|/B)^2n)",
    text: "Butterworth-style attenuation of the RF filter.",
  },
  {
    name: "imageChannel",
    fn: imageChannel,
    math: "|f_img − f_cj| ≤ Bm_j",
    text: "Finds which active channel collides with the image.",
  },
  {
    name: "rmse",
    fn: rmse,
    math: "√( mean (a−b)² ), 0.5 s … 4.5 s",
    text: "Error score between the recovered and original message.",
  },
];

// src/components/BlockChain.jsx
var W = 118;
var GAP = 40;
var STEP = W + GAP;
var Y = 74;
var H = 62;
function Dots({ path, color, n = 2, dur = 1.1, delay = 0 }) {
  return Array.from({ length: n }, (_, i) => (
    <circle key={i} r="3.2" fill={color}>
      <animateMotion
        dur={`${dur}s`}
        repeatCount="indefinite"
        path={path}
        begin={`${delay + (i * dur) / n}s`}
      />
    </circle>
  ));
}
function BlockChain({
  p,
  selected,
  warnings,
  runStep,
  flowing,
  onSelect,
  onToggle,
}) {
  const total = BLOCKS.length * STEP - GAP + 24;
  return (
    <nav className="chain" data-tour="chain">
      <svg viewBox={`0 0 ${total} 150`} style={{ minWidth: 980 }}>
        {BLOCKS.map((b, i) => {
          const x = 12 + i * STEP,
            off = b.opt && !p[b.opt],
            sel = selected === i,
            warn = warnings[i];
          const active = runStep === i,
            mid = Y;
          const through = `M${x},${mid} H${x + W}`;
          const detour = `M${x - 12},${mid} C${x + 6},${mid} ${x - 2},${mid - 52} ${x + 22},${mid - 52} H${x + W - 22} C${x + W + 2},${mid - 52} ${x + W - 6},${mid} ${x + W + 12},${mid}`;
          return (
            <g key={b.id}>
              {i > 0 && (
                <g>
                  <line
                    x1={x - GAP}
                    x2={x}
                    y1={mid}
                    y2={mid}
                    className="wire"
                  />
                  {flowing && !off && (
                    <Dots
                      path={`M${x - GAP},${mid} H${x}`}
                      color="#e8644c"
                      n={2}
                      dur={0.9}
                    />
                  )}
                </g>
              )}
              {off && (
                <g>
                  <path d={detour} className="bypass" />
                  {flowing && (
                    <Dots path={detour} color="#e5c34b" n={4} dur={1.6} />
                  )}
                  <text x={x + W / 2} y={mid - 58} className="byp-label">
                    BYPASS
                  </text>
                </g>
              )}
              <g
                className={
                  "node" +
                  (sel ? " sel" : "") +
                  (off ? " off" : "") +
                  (warn ? " warn" : "") +
                  (active ? " active" : "")
                }
                onClick={() => onSelect(i)}
                tabIndex={0}
                role="button"
                aria-label={b.name}
                onKeyDown={(e) => {
                  if (e.key === "Enter") onSelect(i);
                }}
              >
                <rect x={x} y={Y - H / 2} width={W} height={H} rx="10" />
                <text x={x + W / 2} y={Y - 6} className="ic">
                  {b.icon}
                </text>
                <text x={x + W / 2} y={Y + 16} className="nm">
                  {b.name}
                </text>
                <title>{warn || b.eq.replace(/_/g, "")}</title>
              </g>
              {off && (
                <g className="open-switch">
                  <circle cx={x} cy={mid} r="4" />
                  <line x1={x} y1={mid} x2={x + 17} y2={mid + 20} />
                  <circle cx={x + W} cy={mid} r="4" />
                </g>
              )}
              {!off && flowing && active && (
                <Dots path={through} color="#fff" n={3} dur={0.7} />
              )}
              {warn && (
                <g className="badge">
                  <circle cx={x + W - 4} cy={Y - H / 2} r="10" />
                  <text x={x + W - 4} y={Y - H / 2 + 4}>
                    !
                  </text>
                </g>
              )}
              {b.opt && (
                <g
                  className={"power" + (off ? "" : " on")}
                  onClick={() => onToggle(b.opt)}
                  role="switch"
                  aria-checked={!off}
                  aria-label={b.name + " power"}
                >
                  <rect
                    x={x + W / 2 - 28}
                    y={Y + H / 2 + 8}
                    width="56"
                    height="22"
                    rx="11"
                  />
                  <circle
                    cx={x + W / 2 + (off ? -17 : 17)}
                    cy={Y + H / 2 + 19}
                    r="8"
                  />
                  <text x={x + W / 2 + (off ? 8 : -8)} y={Y + H / 2 + 23}>
                    {off ? "OFF" : "ON"}
                  </text>
                </g>
              )}
              <text x={x + 8} y={Y - H / 2 + 13} className="idx">
                {i + 1}
              </text>
            </g>
          );
        })}
      </svg>
    </nav>
  );
}

// src/components/Inspector.jsx

// src/components/ui.jsx
function Card({ title, children, open = true, extra, tour }) {
  const [isOpen, setOpen] = useState(open);
  return (
    <section className="card" data-tour={tour}>
      <h3 onClick={() => setOpen(!isOpen)}>
        <span>{tex(title)}</span>
        <span className="cardx">
          {extra}
          <i>{isOpen ? "–" : "+"}</i>
        </span>
      </h3>
      {isOpen && <div className="cb">{children}</div>}
    </section>
  );
}
var Row = ({ label, children }) => (
  <div className="row">
    <label>{tex(label)}</label>
    <div className="ctl">{children}</div>
  </div>
);
function Num({
  value,
  onCommit,
  min = -Infinity,
  max = Infinity,
  step = 1,
  disabled,
  title,
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const v = parseFloat(text);
    if (Number.isFinite(v)) {
      const c = Math.min(max, Math.max(min, v));
      onCommit(c);
      setText(String(c));
    } else setText(String(value));
  };
  return (
    <input
      className="num"
      type="number"
      step={step}
      value={text}
      disabled={disabled}
      title={title}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
      }}
    />
  );
}
function Slider({ label, v, min, max, step = 1, on, unit = "", dis, help }) {
  return (
    <div title={help}>
      <Row label={label}>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={v}
          disabled={dis}
          onChange={(e) => on(+e.target.value)}
        />
        <Num
          value={v}
          min={min}
          max={max}
          step={step}
          disabled={dis}
          onCommit={on}
        />
        <span className="u">{unit}</span>
      </Row>
    </div>
  );
}
var Switch = ({ on, set, label }) => (
  <button
    className={"sw" + (on ? " on" : "")}
    role="switch"
    aria-checked={on}
    aria-label={label || "toggle"}
    onClick={() => set(!on)}
  >
    <b />
  </button>
);
var Seg = ({ opts, v, set }) => (
  <div className="seg">
    {opts.map(([k, l]) => (
      <button key={k} className={v === k ? "on" : ""} onClick={() => set(k)}>
        {l}
      </button>
    ))}
  </div>
);
var Stat = ({ k, v, u, bad, good }) => (
  <div className={"stat" + (bad ? " bad" : good ? " good" : "")}>
    <span>{tex(k)}</span>
    <b>{v}</b>
    <i>{u}</i>
  </div>
);
function Mini({ fn, max = 1e3 }) {
  let path = "";
  for (let i = 0; i <= 200; i++)
    path += (i ? "L" : "M") + i * 1.5 + "," + (30 - 26 * fn((i * max) / 200));
  return (
    <svg className="mini" viewBox="0 0 300 34" preserveAspectRatio="none">
      <path d={path} />
    </svg>
  );
}

// src/components/Inspector.jsx
function Transmitter({ p, upd, what }) {
  const setAt = (key, i, v) =>
    upd((q) => ({ ...q, [key]: q[key].map((x, j) => (j === i ? v : x)) }));
  return (
    <>
      {[0, 1, 2].map((i) => (
        <div key={i} className="station" style={{ borderColor: CH_COLORS[i] }}>
          <div className="row">
            <b style={{ color: CH_COLORS[i] }}>
              CH
              {i + 1}
            </b>
            <span className="muted">on air</span>
            <Switch
              on={!p.mute[i]}
              set={(v) => setAt("mute", i, !v)}
              label={`CH${i + 1} on air`}
            />
          </div>
          {what !== "carrier" && (
            <Slider
              label="message"
              v={p.f[i]}
              min={1}
              max={60}
              on={(v) => setAt("f", i, v)}
              unit="Hz"
            />
          )}
          {what !== "message" && (
            <Slider
              label="carrier"
              v={p.fc[i]}
              min={50}
              max={1500}
              step={10}
              on={(v) => setAt("fc", i, v)}
              unit="Hz"
            />
          )}
        </div>
      ))}
      {what !== "carrier" && (
        <Slider
          label="amplitude"
          v={p.amp}
          min={0.1}
          max={2}
          step={0.1}
          on={(v) => upd({ amp: v })}
        />
      )}
    </>
  );
}
function Receiver({ p, d, upd }) {
  return (
    <>
      <Row label="Channel">
        <Seg
          v={String(p.ch)}
          set={(v) => upd({ ch: +v })}
          opts={[
            ["0", "CH1"],
            ["1", "CH2"],
            ["2", "CH3"],
          ]}
        />
      </Row>
      <Slider
        label="fIF"
        v={p.fif}
        min={20}
        max={600}
        on={(v) => upd({ fif: v })}
        unit="Hz"
      />
      <Row label="Injection">
        <Seg
          v={p.side}
          set={(v) => upd({ side: v })}
          opts={[
            ["high", "High-side"],
            ["low", "Low-side"],
          ]}
        />
      </Row>
      <Row label="LO mode">
        <Seg
          v={p.loMode}
          set={(v) => upd({ loMode: v, loManual: d.fLO })}
          opts={[
            ["auto", "Auto"],
            ["manual", "Manual"],
          ]}
        />
      </Row>
      <Slider
        label="fLO"
        v={p.loMode === "auto" ? d.fLO : p.loManual}
        min={0}
        max={1500}
        dis={p.loMode === "auto"}
        on={(v) => upd({ loManual: v })}
        unit="Hz"
      />
      {d.fLObad && <div className="wn">{tex("fLO ≤ 0: clamped to 1 Hz")}</div>}
    </>
  );
}
function RfControls({ p, d, upd }) {
  return (
    <>
      <Row label="Enabled">
        <Switch on={p.rfOn} set={(v) => upd({ rfOn: v })} />
      </Row>
      <Row label="Type">
        <Seg
          v={p.rfType}
          set={(v) => upd({ rfType: v })}
          opts={[
            ["ideal", "Ideal"],
            ["practical", "Practical"],
          ]}
        />
      </Row>
      <Slider
        label="order n"
        v={p.rfOrder}
        min={1}
        max={10}
        dis={p.rfType === "ideal"}
        on={(v) => upd({ rfOrder: clamp(Math.round(v), 1, 10) })}
      />
      <Slider
        label="B"
        v={p.rfB}
        min={1}
        max={150}
        on={(v) => upd({ rfB: v })}
        unit="Hz"
      />
      <Mini fn={Hrf(p, d.fc)} />
      <div className="muted">
        {"At image "}
        {num(d.fImg, 0)}
        {" Hz: "}
        <b>
          {attText(rfAttenuation(p, d.fc, d.fImg))}
          {" dB"}
        </b>
      </div>
    </>
  );
}
function IfControls({ p, upd }) {
  return (
    <>
      <Row label="Enabled">
        <Switch on={p.ifOn} set={(v) => upd({ ifOn: v })} />
      </Row>
      <Slider
        label="centre fIF"
        v={p.fif}
        min={20}
        max={600}
        on={(v) => upd({ fif: v })}
        unit="Hz"
      />
      <Slider
        label="half-width"
        v={p.ifW}
        min={1}
        max={150}
        on={(v) => upd({ ifW: v })}
        unit="Hz"
      />
      <Mini fn={Hif(p)} />
      <div className="muted">
        {"Q = "}
        {num(p.fif / (2 * Math.max(p.ifW, 0.5)))}
      </div>
    </>
  );
}
function DetControls({ p, upd }) {
  return (
    <>
      <Slider
        label="phase φ"
        v={p.phase}
        min={0}
        max={180}
        on={(v) => upd({ phase: v })}
        unit="°"
      />
      <div className="pre">
        {[0, 30, 45, 60, 90, 180].map((v) => (
          <button
            key={v}
            className={p.phase === v ? "on" : ""}
            onClick={() => upd({ phase: v })}
          >
            {v}°
          </button>
        ))}
      </div>
      <div className="muted">
        {"output gain cos φ = "}
        <b>{num(Math.cos((p.phase * Math.PI) / 180), 3)}</b>
      </div>
    </>
  );
}
function LpControls({ p, upd }) {
  return (
    <>
      <Row label="Enabled">
        <Switch on={p.lpOn} set={(v) => upd({ lpOn: v })} />
      </Row>
      <Slider
        label="cut-off"
        v={p.lpW}
        min={1}
        max={300}
        on={(v) => upd({ lpW: v })}
        unit="Hz"
      />
      <Mini fn={Hlp(p)} max={300} />
    </>
  );
}
function NoiseControls({ p, upd }) {
  return (
    <>
      <Row label="AWGN">
        <Switch on={p.noiseOn} set={(v) => upd({ noiseOn: v })} />
      </Row>
      <Slider
        label="SNR"
        v={p.snr}
        min={-5}
        max={40}
        on={(v) => upd({ snr: v })}
        unit="dB"
      />
    </>
  );
}
function panelFor(i, props) {
  switch (BLOCKS[i].id) {
    case "msg":
      return <Transmitter {...props} what="message" />;
    case "mod":
      return <Transmitter {...props} what="carrier" />;
    case "add":
      return <Transmitter {...props} what="both" />;
    case "chan":
      return <NoiseControls {...props} />;
    case "rf":
      return <RfControls {...props} />;
    case "mix":
      return <Receiver {...props} />;
    case "if":
      return <IfControls {...props} />;
    case "det":
      return <DetControls {...props} />;
    case "lp":
      return <LpControls {...props} />;
    default:
      return (
        <>
          <Receiver {...props} />
          <LpControls {...props} />
        </>
      );
  }
}
function Inspector({ p, upd, blk, setBlk, setTab, onPreset }) {
  const [all, setAll] = useState(false);
  const d = derive(p),
    props = { p, d, upd },
    b = BLOCKS[blk];
  return (
    <aside className="left" data-tour="inspector">
      <div className="insp-head">
        <button
          onClick={() => setBlk((blk + BLOCKS.length - 1) % BLOCKS.length)}
          title="Previous block (←)"
        >
          ‹
        </button>
        <div>
          <small>
            {"block "}
            {blk + 1}
            {" of "}
            {BLOCKS.length}
          </small>
          <b>
            {b.icon} {b.name}
          </b>
        </div>
        <button
          onClick={() => setBlk((blk + 1) % BLOCKS.length)}
          title="Next block (→)"
        >
          ›
        </button>
      </div>
      <Seg
        v={all ? "all" : "one"}
        set={(v) => setAll(v === "all")}
        opts={[
          ["one", "Selected block"],
          ["all", "All controls"],
        ]}
      />
      {!all && (
        <>
          <Card key={b.id} title={`${b.name} controls`}>
            {panelFor(blk, props)}
            <button
              onClick={() =>
                upd((q) => {
                  const keys = {
                    msg: ["f", "amp", "mute"],
                    mod: ["fc", "mute"],
                    add: ["f", "fc", "amp", "mute"],
                    chan: ["noiseOn", "snr"],
                    rf: ["rfOn", "rfType", "rfOrder", "rfB"],
                    mix: ["ch", "fif", "side", "loMode", "loManual"],
                    if: ["ifOn", "ifW", "fif"],
                    det: ["phase"],
                    lp: ["lpOn", "lpW"],
                    out: ["lpOn", "lpW", "ch"],
                  }[b.id];
                  return {
                    ...q,
                    ...Object.fromEntries(keys.map((k) => [k, DEFAULTS[k]])),
                  };
                })
              }
            >
              Reset this block
            </button>
          </Card>
          <Card title="What does it do?">
            <p className="about">{tex(b.about)}</p>
            <code className="eq">{tex(b.eq)}</code>
            <button onClick={() => setTab("fn")}>
              Open function reference
            </button>
          </Card>
        </>
      )}
      {all && (
        <>
          <Card title="Transmitter" open={false}>
            <Transmitter {...props} what="both" />
          </Card>
          <Card title="Channel noise" open={false}>
            <NoiseControls {...props} />
          </Card>
          <Card title="RF filter">
            <RfControls {...props} />
          </Card>
          <Card title="Receiver and mixer">
            <Receiver {...props} />
          </Card>
          <Card title="IF filter" open={false}>
            <IfControls {...props} />
          </Card>
          <Card title="Detector" open={false}>
            <DetControls {...props} />
          </Card>
          <Card title="Low-pass" open={false}>
            <LpControls {...props} />
          </Card>
        </>
      )}
      <Card title="Presets" open={false}>
        <div className="pre">
          {PRESETS.map((x) => (
            <button key={x.name} onClick={() => onPreset(x)}>
              {x.name}
            </button>
          ))}
        </div>
      </Card>
      <Card title="Performance" open={false}>
        <Row label="Fast mode">
          <Switch on={p.fast} set={(v) => upd({ fast: v })} />
        </Row>
      </Card>
    </aside>
  );
}

// src/components/Results.jsx
function diagnose(p, r) {
  const d = derive(p),
    io = imageChannel(p, d),
    list = [];
  const att = p.rfOn ? rfAttenuation(p, d.fc, d.fImg) : 0;
  const Bm = p.f.map((f) => messageBandwidth(f));
  const add = (block, text, label, patch) =>
    list.push({ block, text, label, patch });
  if (p.mute[p.ch])
    add(1, `CH${p.ch + 1} is selected but it is off air.`, "Put on air", {
      mute: p.mute.map((m, i) => (i === p.ch ? false : m)),
    });
  if (io >= 0 && att < 30)
    add(4, `Image falls on CH${io + 1}: it will interfere.`, "Add RF filter", {
      rfOn: true,
      rfType: "practical",
      rfOrder: 3,
      rfB: 30,
    });
  if (p.rfOn && d.B < Bm[p.ch])
    add(4, "RF filter is narrower than the wanted signal.", "Widen to 30 Hz", {
      rfB: 30,
    });
  if (p.ifOn && d.W < p.f[p.ch])
    add(6, "IF filter cuts the sidebands of the message.", "Widen to 30 Hz", {
      ifW: 30,
    });
  if (!p.ifOn)
    add(6, "IF filter is bypassed: other stations leak through.", "Switch on", {
      ifOn: true,
    });
  if (p.lpOn && d.Wl < p.f[p.ch])
    add(8, "Low-pass cut-off is below the message frequency.", "Set 30 Hz", {
      lpW: 30,
    });
  if (!p.lpOn)
    add(8, "Low-pass is bypassed: the 2·fIF term remains.", "Switch on", {
      lpOn: true,
    });
  if (p.phase > 20)
    add(
      7,
      `Phase error lowers the output to ${num(Math.cos((p.phase * Math.PI) / 180) * 100, 0)}%.`,
      "Set 0°",
      { phase: 0 },
    );
  if (p.loMode === "manual" && Math.abs(Math.abs(d.fLO - d.fc) - p.fif) > 1)
    add(5, "The LO does not move the wanted channel to fIF.", "Auto LO", {
      loMode: "auto",
    });
  if (p.noiseOn && p.snr < 5)
    add(3, "Very noisy channel.", "SNR 20 dB", { snr: 20 });
  const cfg = r ? r.cfg : getConfig(p.fast);
  if (Math.max(...p.fc.map((c, i) => c + Bm[i] + d.fLO)) >= cfg.Fs / 2)
    add(5, "Mixer products reach Fs/2: aliasing.", "Lower fIF", {
      fif: 100,
      loMode: "auto",
    });
  return list;
}
async function verifyAll(push) {
  const cache = {},
    P = (o) => ({ ...DEFAULTS, ...o }),
    cfg = getConfig(false);
  const d1 = derive(P({}));
  push("LO for CH1 = 300 Hz", Math.abs(d1.fLO - 300) < 1e-6, `${d1.fLO} Hz`);
  push(
    "Image of CH1 = 400 Hz = CH2",
    Math.abs(d1.fImg - 400) < 1e-6 && imageChannel(P({}), d1) === 1,
    `${d1.fImg} Hz`,
  );
  const r1 = await runChain(P({}), cache);
  const m12 = r1.mAll[0].map((v, i) => v + r1.mAll[1][i]);
  const a = rmse(r1.out, r1.mAll[0], cfg),
    b = rmse(r1.out, m12, cfg);
  push("Corrupted RMSE vs m1 ≈ 0.7071", Math.abs(a - 0.7071) < 0.01, num(a, 4));
  push("RMSE vs m1+m2 ≈ 0.004", b < 8e-3, num(b, 4));
  const at = rfAttenuation(P({}), 200, 400);
  push(
    "RF order 3 at 400 Hz = 49.4 dB",
    Math.abs(at - 49.4) < 0.1,
    num(at, 2) + " dB",
  );
  const q = d1.fc / (2 * d1.B);
  push("Q RF = 3.33", Math.abs(q - 3.33) < 0.01, num(q));
  const mf =
    (Math.max(
      ...DEFAULTS.fc.map((c, i) => c + messageBandwidth(DEFAULTS.f[i])),
    ) -
      200) /
    2;
  push("Minimum fIF ≈ 214.7 Hz", Math.abs(mf - 214.7) < 3, num(mf, 1) + " Hz");
  const errs = [];
  for (let ch = 0; ch < 3; ch++)
    errs.push((await runChain(P({ ch, fif: 250 }), cache)).rmse);
  push(
    "fIF = 250: RMSE < 0.003 on all channels",
    errs.every((v) => v < 3e-3),
    errs.map((v) => num(v, 4)).join(" / "),
  );
  const lo = DEFAULTS.fc.map((x) => x + 100);
  push(
    "LO tuning range 300 to 700 Hz",
    Math.min(...lo) === 300 && Math.max(...lo) === 700,
    `${Math.min(...lo)} to ${Math.max(...lo)}`,
  );
}
function Results({
  p,
  r,
  rows,
  upd,
  setBlk,
  snaps,
  takeSnapshot,
  removeSnapshot,
  log,
}) {
  const [checks, setChecks] = useState(null),
    [running, setRunning] = useState(false);
  const d = derive(p),
    io = imageChannel(p, d),
    att = p.rfOn ? rfAttenuation(p, d.fc, d.fImg) : 0;
  const imageBad = io >= 0 && att < 30,
    issues = diagnose(p, r);
  const score = Math.max(
    0,
    100 - issues.length * 18 - (r ? Math.min(46, r.rmse * 65) : 0),
  );
  const verify = async () => {
    const out = [];
    setRunning(true);
    setChecks([]);
    await verifyAll((name, ok, detail) => {
      out.push({ name, ok, detail });
      setChecks([...out]);
    });
    setRunning(false);
  };
  const table = rows.map((x) => x.join("	")).join("\n");
  return (
    <aside className="right" data-tour="results">
      <Card title="Results">
        <div className="stats">
          <Stat k="fLO" v={num(d.fLO, 1)} u="Hz" bad={d.fLObad} />
          <Stat k="fIF" v={p.fif} u="Hz" />
          <Stat k="image" v={num(d.fImg, 1)} u="Hz" bad={imageBad} />
          <Stat
            k="image falls on"
            v={io < 0 ? "empty" : "CH" + (io + 1)}
            bad={imageBad}
            good={io < 0}
          />
          <Stat
            k="RMSE"
            v={r ? num(r.rmse, 4) : "…"}
            bad={r && r.rmse > 0.05}
            good={r && r.rmse <= 0.05}
          />
          <Stat k="image rejection" v={attText(att)} u="dB" good={att >= 40} />
          <Stat k="Q IF" v={num(p.fif / (2 * d.W))} />
          <Stat k="Q RF" v={num(d.fc / (2 * d.B))} />
        </div>
      </Card>
      <Card
        title="Signal doctor"
        extra={
          <em className={"count" + (issues.length ? " bad" : "")}>
            {issues.length}
          </em>
        }
      >
        <div className="meter">
          <i
            style={{
              width: score + "%",
              background:
                score > 75 ? "#3ddc84" : score > 45 ? "#e5c34b" : "#ff4d5e",
            }}
          />
        </div>
        <div className="muted">
          {"health "}
          {num(score, 0)}
          {" / 100"}
        </div>
        {!issues.length && <div className="ok-line">No problems found.</div>}
        {issues.map((x) => (
          <div key={x.text} className="issue">
            <span onClick={() => setBlk(x.block)} title="Show this block">
              {tex(x.text)}
            </span>
            <button onClick={() => upd(x.patch)}>{tex(x.label)}</button>
          </div>
        ))}
      </Card>
      <Card title="A / B snapshots" open={false}>
        <button onClick={takeSnapshot} disabled={!r}>
          📌 Save current as snapshot
        </button>
        {!snaps.length && (
          <div className="muted">
            Snapshots keep settings and the output so you can compare them.
          </div>
        )}
        {snaps.map((s) => (
          <div key={s.id} className="snap">
            <span>
              <b>#{s.id}</b>
              {" CH"}
              {s.p.ch + 1}
              {" · IF "}
              {s.p.fif}
              {" · RMSE "}
              {num(s.rmse, 4)}
            </span>
            <button onClick={() => upd({ ...s.p })}>Restore</button>
            <button onClick={() => removeSnapshot(s.id)}>✕</button>
          </div>
        ))}
      </Card>
      <Card title="Report numbers" open={false}>
        <table className="tbl">
          <tbody>
            {rows.map((x) => (
              <tr key={x[0]}>
                <td>{tex(x[0])}</td>
                <td className="mono">{x[1]}</td>
                <td>{tex(x[2])}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="pre">
          <button
            onClick={() =>
              navigator.clipboard && navigator.clipboard.writeText(table)
            }
          >
            Copy
          </button>
          <button
            onClick={() =>
              downloadText(
                "report.csv",
                "Item,Value,Unit\n" +
                  rows.map((x) => x.map((v) => `"${v}"`).join(",")).join("\n"),
                "text/csv",
              )
            }
          >
            CSV
          </button>
          <button
            onClick={() =>
              downloadText(
                "report.md",
                "# FDM lab report\n\n| Item | Value | Unit |\n|---|---|---|\n" +
                  rows
                    .map(
                      (x) =>
                        `| ${x.join(" | ").replace(/Q (RF|IF) = /, "Q $1 = ")} |`,
                    )
                    .join("\n"),
              )
            }
          >
            Markdown
          </button>
        </div>
      </Card>
      <Card title="Verify" open={false}>
        <button className="big" onClick={verify} disabled={running}>
          {running ? "Checking…" : "Run all checks"}
        </button>
        {checks && (
          <ul className="ver">
            {checks.map((v) => (
              <li key={v.name} className={v.ok ? "ok" : "no"}>
                <b>{v.ok ? "PASS" : "FAIL"}</b> {tex(v.name)}
                <small> {tex(v.detail)}</small>
              </li>
            ))}
          </ul>
        )}
      </Card>
      <Card title="Activity log" open={false}>
        {!log.length && <div className="muted">Your changes appear here.</div>}
        <ul className="log">
          {log.map((x) => (
            <li key={x.id}>
              <small>{x.time}</small> {x.text}
            </li>
          ))}
        </ul>
      </Card>
    </aside>
  );
}

// src/components/Overlays.jsx
function Tour({ step, setStep }) {
  const [box, setBox] = useState(null);
  const item = TOUR[step];
  useEffect(() => {
    let alive = true;
    const find = () => document.querySelector(`[data-tour="${item.sel}"]`);
    const place = () => {
      const el = find();
      if (!alive) return;
      if (!el) {
        setBox(null);
        return;
      }
      const b = el.getBoundingClientRect();
      setBox({
        top: b.top,
        left: b.left,
        width: b.width,
        height: Math.min(b.height, window.innerHeight - b.top),
      });
    };
    const first = setTimeout(() => {
      const el = find();
      if (el) el.scrollIntoView({ block: "nearest" });
      place();
    }, 80);
    const timer = setInterval(place, 250);
    return () => {
      alive = false;
      clearTimeout(first);
      clearInterval(timer);
    };
  }, [item]);
  const cardStyle = box
    ? {
        left: Math.max(12, Math.min(window.innerWidth - 352, box.left)),
        top:
          box.top + box.height + 190 < window.innerHeight
            ? box.top + box.height + 12
            : Math.max(12, window.innerHeight - 200),
      }
    : { left: 20, top: 80 };
  return (
    <div className="tour">
      {box && <div className="spot" style={box} />}
      <div className="tcard" style={cardStyle}>
        <small>
          {"Step "}
          {step + 1}
          {" of "}
          {TOUR.length}
        </small>
        <h4>{item.title}</h4>
        <p>{tex(item.text)}</p>
        <div className="bar">
          <button onClick={() => setStep(null)}>Skip</button>
          <span className="grow" />
          <button disabled={!step} onClick={() => setStep(step - 1)}>
            Back
          </button>
          <button
            className="on"
            onClick={() => setStep(step + 1 < TOUR.length ? step + 1 : null)}
          >
            {step + 1 < TOUR.length ? "Next" : "Finish"}
          </button>
        </div>
      </div>
    </div>
  );
}
function Palette({ commands, close }) {
  const [q, setQ] = useState(""),
    [i, setI] = useState(0);
  const input = useRef(null);
  useEffect(() => input.current.focus(), []);
  const found = commands.filter((c) =>
    q
      .toLowerCase()
      .split(" ")
      .every((w) => c.name.toLowerCase().includes(w)),
  );
  const run = (c) => {
    if (c) {
      close();
      c.run();
    }
  };
  const key = (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setI(Math.min(found.length - 1, i + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setI(Math.max(0, i - 1));
    } else if (e.key === "Enter") run(found[i]);
    else if (e.key === "Escape") close();
  };
  return (
    <div className="modal" onClick={close}>
      <div className="palette" onClick={(e) => e.stopPropagation()}>
        <input
          ref={input}
          value={q}
          placeholder="Type a command…"
          onChange={(e) => {
            setQ(e.target.value);
            setI(0);
          }}
          onKeyDown={key}
        />
        <ul>
          {found.map((c, j) => (
            <li
              key={c.name}
              className={i === j ? "on" : ""}
              onMouseEnter={() => setI(j)}
              onClick={() => run(c)}
            >
              {c.name}
            </li>
          ))}
          {!found.length && <li className="muted">Nothing matches.</li>}
        </ul>
      </div>
    </div>
  );
}
function Theory({ p, r, close }) {
  const d = derive(p),
    rows = buildReport(p, r);
  const val = (name) => (rows.find((x) => x[0] === name) || [])[1];
  const items = [
    [
      "DSB-SC",
      "sᵢ(t) = mᵢ(t)·cos(2πf_c t)\nS(f) = ½[M(f−f_c) + M(f+f_c)]",
      `carriers: ${p.fc.join(", ")} Hz`,
    ],
    [
      "Guard band and spacing",
      "G = f_L(next) − f_H(current)\nΔf_min = max channel bandwidth",
      `G12 = ${val("Guard band CH1-CH2")} Hz, spacing ≥ ${val("Minimum carrier spacing")} Hz`,
    ],
    [
      "Mixer",
      "2·cos A·cos B = cos(A−B) + cos(A+B)",
      `fLO = ${d.fLO} Hz, fIF = ${p.fif} Hz`,
    ],
    [
      "Detector",
      "2cos(ω_IF t)·cos(ω_IF t + φ) = cos φ + cos(2ω_IF t + φ)",
      `cos ${p.phase}° = ${num(Math.cos((p.phase * Math.PI) / 180), 3)}`,
    ],
    [
      "Image frequency",
      "f_image = |2·f_LO − f_c|\n(high-side: f_c + 2f_IF)",
      `${num(d.fImg, 1)} Hz`,
    ],
    [
      "Filter attenuation",
      "A = 10·log₁₀[1 + (|f−f_c|/B)^2n] dB",
      `at the image: ${attText(rfAttenuation({ ...p, rfType: "practical" }, d.fc, d.fImg))} dB`,
    ],
    [
      "Q factors",
      "Q_RF = f_c / 2B\nQ_IF = f_IF / 2W",
      `${num(d.fc / (2 * d.B))} and ${num(p.fif / (2 * d.W))}`,
    ],
    ["Minimum IF", "f_IF > (f_High − f_c1) / 2", `${val("Minimum fIF")} Hz`],
  ];
  return (
    <div className="drawer">
      <div className="bar">
        <b>Theory with your live numbers</b>
        <span className="grow" />
        <button onClick={close}>✕</button>
      </div>
      {items.map(([h, f, v]) => (
        <div key={h}>
          <h4>{tex(h)}</h4>
          <pre className="formula">{tex(f)}</pre>
          <div className="muted">{tex(v)}</div>
        </div>
      ))}
    </div>
  );
}
function Help({ close }) {
  const keys = [
    ["1 2 3", "select channel"],
    ["← →", "previous / next block"],
    ["Space", "toggle RF filter"],
    ["P", "run / pause"],
    ["T", "guided tour"],
    ["R", "reset everything"],
    ["Ctrl+Z / Ctrl+Y", "undo / redo"],
    ["Ctrl+K", "command palette"],
    ["Esc", "close windows"],
    ["Shift or Ctrl + wheel", "zoom a plot"],
    ["Click a plot", "place cursors A and B"],
  ];
  return (
    <div className="modal" onClick={close}>
      <div className="palette" onClick={(e) => e.stopPropagation()}>
        <h4>Keyboard and mouse</h4>
        <table className="tbl">
          <tbody>
            {keys.map(([k, v]) => (
              <tr key={k}>
                <td>
                  <kbd>{k}</kbd>
                </td>
                <td>{v}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// src/tabs/Signals.jsx

// src/components/Plot.jsx

// src/components/RangeBar.jsx
function RangeBar({
  domain,
  value,
  onChange,
  data,
  dataX0,
  dataDx,
  color = "#6ea8ff",
  unit = "",
  onReset,
}) {
  const box = useRef(null),
    canvas = useRef(null),
    drag = useRef(null);
  const [lo, hi] = domain,
    [a, b] = value,
    span = hi - lo;
  const minSpan = span / 2e3;
  const pct = (v) => Math.min(100, Math.max(0, ((v - lo) / span) * 100));
  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const w = (el.width = Math.max(50, el.clientWidth)),
      h = (el.height = 30);
    const c = el.getContext("2d");
    c.clearRect(0, 0, w, h);
    if (!data) return;
    const pool = new Float64Array(w).fill(0),
      floor = new Float64Array(w).fill(0);
    let peak = 1e-12;
    for (let q = 0; q < w; q++) {
      const i0 = Math.max(
        0,
        Math.floor((lo + (span * q) / w - dataX0) / dataDx),
      );
      const i1 = Math.min(
        data.length,
        Math.ceil((lo + (span * (q + 1)) / w - dataX0) / dataDx),
      );
      for (let i = i0; i < i1; i++) {
        if (data[i] > pool[q]) pool[q] = data[i];
        if (data[i] < floor[q]) floor[q] = data[i];
      }
      peak = Math.max(peak, pool[q], -floor[q]);
    }
    const signed = floor.some((v) => v < 0),
      mid = signed ? h / 2 : h - 1,
      k = (signed ? h / 2 - 1 : h - 3) / peak;
    c.strokeStyle = color;
    c.beginPath();
    for (let q = 0; q < w; q++) {
      c.moveTo(q + 0.5, mid - pool[q] * k);
      c.lineTo(q + 0.5, mid - floor[q] * k + 0.5);
    }
    c.stroke();
  }, [data, lo, hi, color, dataX0, dataDx, span]);
  const toValue = (x) => {
    const rect = box.current.getBoundingClientRect();
    return lo + Math.min(1, Math.max(0, (x - rect.left) / rect.width)) * span;
  };
  const down = (mode) => (e) => {
    e.preventDefault();
    e.stopPropagation();
    box.current.setPointerCapture(e.pointerId);
    drag.current = { mode, start: toValue(e.clientX), a, b };
  };
  const move = (e) => {
    const d = drag.current;
    if (!d) return;
    const x = toValue(e.clientX);
    if (d.mode === "a") onChange([Math.min(x, d.b - minSpan), d.b]);
    else if (d.mode === "b") onChange([d.a, Math.max(x, d.a + minSpan)]);
    else {
      const width = d.b - d.a;
      const start = Math.min(hi - width, Math.max(lo, d.a + (x - d.start)));
      onChange([start, start + width]);
    }
  };
  const jump = (e) => {
    const x = toValue(e.clientX),
      width = b - a;
    const start = Math.min(hi - width, Math.max(lo, x - width / 2));
    onChange([start, start + width]);
  };
  const key = (side) => (e) => {
    const step =
      ((b - a) / 20) *
      (e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0);
    if (!step) return;
    e.preventDefault();
    e.stopPropagation();
    if (side === "a")
      onChange([Math.max(lo, Math.min(a + step, b - minSpan)), b]);
    else onChange([a, Math.min(hi, Math.max(b + step, a + minSpan))]);
  };
  return (
    <div className="rbwrap" data-tour="rangebar">
      <span className="rbv">
        {fmt(a)}
        {unit}
      </span>
      <div
        className="rb"
        ref={box}
        onPointerDown={jump}
        onPointerMove={move}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onDoubleClick={onReset}
        title="Drag handles to compress or extend, drag the window to pan, double-click to reset"
      >
        <canvas ref={canvas} />
        <div
          className="rbsel"
          style={{
            left: pct(a) + "%",
            width: Math.max(0.5, pct(b) - pct(a)) + "%",
          }}
          onPointerDown={down("pan")}
        >
          <i
            className="rbh l"
            tabIndex={0}
            role="slider"
            aria-label="range start"
            aria-valuenow={a}
            onPointerDown={down("a")}
            onKeyDown={key("a")}
          />
          <i
            className="rbh r"
            tabIndex={0}
            role="slider"
            aria-label="range end"
            aria-valuenow={b}
            onPointerDown={down("b")}
            onKeyDown={key("b")}
          />
        </div>
      </div>
      <span className="rbv">
        {fmt(b)}
        {unit}
      </span>
    </div>
  );
}

// src/components/Plot.jsx
function niceTicks(a, b, n = 5) {
  const raw = (b - a || 1) / n,
    m = Math.pow(10, Math.floor(Math.log10(raw))),
    f = raw / m;
  const step = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * m,
    out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step)
    out.push(+v.toPrecision(10));
  return out;
}
var BASE_VIEW = {
  x: null,
  gain: 1,
  db: false,
  grid: true,
  fill: false,
  dots: false,
  cursors: [],
  big: false,
};
function Plot({
  id,
  title,
  xl,
  yl,
  traces = [],
  vlines = [],
  bands = [],
  domain,
  initial,
  store,
  setStore,
  spectrum = false,
  forceDb = false,
  h = 210,
  empty = "No signal",
  info,
  extraButtons,
  onPlay,
  bar = true,
  tools = true,
}) {
  const [local, setLocal] = useState(BASE_VIEW);
  const shared = store && id;
  const view = shared ? { ...BASE_VIEW, ...(store[id] || {}) } : local;
  const setView = (patch) =>
    shared
      ? setStore((s) => ({
          ...s,
          [id]: { ...BASE_VIEW, ...(s[id] || {}), ...patch },
        }))
      : setLocal((v) => ({ ...v, ...patch }));
  const wrap = useRef(null),
    cv = useRef(null),
    geom = useRef(null);
  const [width, setWidth] = useState(420),
    [hover, setHover] = useState(null);
  const tr = traces.filter(Boolean);
  const db = forceDb || view.db;
  const dom =
    domain ||
    (tr.length
      ? [
          Math.min(...tr.map((t) => t.x0)),
          Math.max(...tr.map((t) => t.x0 + t.dx * (t.y.length - 1))),
        ]
      : [0, 1]);
  const wanted = view.x || initial || dom;
  let x0 = Math.max(dom[0], wanted[0]),
    x1 = Math.min(dom[1], wanted[1]);
  if (!(x1 > x0)) [x0, x1] = dom;
  const height = view.big ? 440 : h;
  const setRange = (r) => setView({ x: r });
  const zoom = (factor, centre = (x0 + x1) / 2) => {
    const a = Math.max(dom[0], centre - (centre - x0) * factor);
    const b = Math.min(dom[1], centre + (x1 - centre) * factor);
    if (b - a > (dom[1] - dom[0]) / 5e3) setRange([a, b]);
  };
  const pan = (frac) => {
    const w = x1 - x0,
      a = Math.min(dom[1] - w, Math.max(dom[0], x0 + w * frac));
    setRange([a, a + w]);
  };
  useEffect(() => {
    const ro = new ResizeObserver((e) =>
      setWidth(Math.max(240, e[0].contentRect.width)),
    );
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);
  const wheelRef = useRef(null);
  wheelRef.current = (e) => {
    const g = geom.current;
    if (!g || !(e.ctrlKey || e.shiftKey)) return;
    e.preventDefault();
    const centre = g.x0 + ((e.offsetX - g.L) / g.pw) * (g.x1 - g.x0);
    zoom((e.deltaY || e.deltaX) > 0 ? 1.2 : 1 / 1.2, centre);
  };
  useEffect(() => {
    const el = cv.current,
      fn = (e) => wheelRef.current(e);
    el.addEventListener("wheel", fn, { passive: false });
    return () => el.removeEventListener("wheel", fn);
  }, []);
  useEffect(() => {
    const el = cv.current,
      dpr = window.devicePixelRatio || 1;
    el.width = width * dpr;
    el.height = height * dpr;
    el.style.width = width + "px";
    el.style.height = height + "px";
    const c = el.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, width, height);
    const L = 54,
      R = 12,
      T = 8,
      B = 34,
      pw = width - L - R,
      ph = height - T - B;
    geom.current = { L, pw, x0, x1 };
    const mono = '11px "JetBrains Mono",monospace';
    c.font = mono;
    if (!tr.length) {
      c.fillStyle = "#8f9bb0";
      c.fillText(empty, L, T + 30);
      return;
    }
    const cols = Math.max(2, Math.floor(pw));
    const pooled = tr.map((t) => {
      const n = t.y.length,
        k = t.k || 1;
      const first = Math.ceil((x0 - t.x0) / t.dx),
        last = Math.floor((x1 - t.x0) / t.dx);
      const i0 = Math.max(0, first),
        i1 = Math.min(n - 1, last);
      if (i1 < i0) return null;
      const points = [];
      if (i1 - i0 < cols) {
        for (let i = i0; i <= i1; i++) {
          const v = db ? toDb(t.y[i] * k) : t.y[i] * k;
          points.push([t.x0 + i * t.dx, v, v]);
        }
      } else {
        const span = i1 - i0 + 1;
        for (let q = 0; q < cols; q++) {
          const a = i0 + Math.floor((span * q) / cols),
            b = Math.max(a, i0 + Math.floor((span * (q + 1)) / cols) - 1);
          let lo = Infinity,
            hi = -Infinity;
          for (let i = a; i <= b; i++) {
            const v = t.y[i] * k;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
          points.push([
            x0 + ((q + 0.5) / cols) * (x1 - x0),
            db ? toDb(lo) : lo,
            db ? toDb(hi) : hi,
          ]);
        }
      }
      return points;
    });
    let y0 = Infinity,
      y1 = -Infinity;
    pooled.forEach(
      (p) =>
        p &&
        p.forEach(([, lo, hi]) => {
          if (lo < y0) y0 = lo;
          if (hi > y1) y1 = hi;
        }),
    );
    if (!Number.isFinite(y0)) {
      c.fillStyle = "#8f9bb0";
      c.fillText(empty, L, T + 30);
      return;
    }
    if (db) {
      y1 += 4;
      y0 = y1 - 90 / view.gain;
    } else if (spectrum) {
      y0 = 0;
      y1 = ((y1 || 1) * 1.12) / view.gain;
    } else {
      const m =
        ((Math.max(Math.abs(y0), Math.abs(y1)) || 1) * 1.15) / view.gain;
      y0 = -m;
      y1 = m;
    }
    const X2 = (v) => L + ((v - x0) / (x1 - x0)) * pw;
    const Y2 = (v) => T + ph - ((v - y0) / (y1 - y0)) * ph;
    geom.current = { L, pw, x0, x1, X: X2, Y: Y2, T, ph };
    bands.forEach((b) => {
      const a = Math.max(L, X2(b.x0)),
        z = Math.min(L + pw, X2(b.x1));
      if (z > a) {
        c.fillStyle = b.color;
        c.fillRect(a, T, z - a, ph);
      }
    });
    c.lineWidth = 1;
    c.strokeStyle = "rgba(239,230,216,.09)";
    c.fillStyle = "#8f9bb0";
    c.textAlign = "center";
    niceTicks(x0, x1, width < 380 ? 4 : 6).forEach((v) => {
      if (view.grid) {
        c.beginPath();
        c.moveTo(X2(v), T);
        c.lineTo(X2(v), T + ph);
        c.stroke();
      }
      c.fillText(fmt(v), X2(v), T + ph + 13);
    });
    c.textAlign = "right";
    niceTicks(y0, y1, 5).forEach((v) => {
      if (view.grid) {
        c.beginPath();
        c.moveTo(L, Y2(v));
        c.lineTo(L + pw, Y2(v));
        c.stroke();
      }
      c.fillText(fmt(v), L - 5, Y2(v) + 4);
    });
    c.strokeStyle = "#243651";
    c.strokeRect(L, T, pw, ph);
    c.save();
    c.beginPath();
    c.rect(L, T, pw, ph);
    c.clip();
    pooled.forEach((points, i) => {
      if (!points) return;
      const t = tr[i];
      c.strokeStyle = t.color;
      c.lineWidth = 1.4;
      c.setLineDash(t.dash ? [4, 4] : []);
      c.beginPath();
      points.forEach(([x, lo, hi], j) => {
        if (j) c.lineTo(X2(x), Y2(hi));
        else c.moveTo(X2(x), Y2(hi));
        if (lo !== hi) c.lineTo(X2(x), Y2(lo));
      });
      c.stroke();
      c.setLineDash([]);
      if (view.fill && points.length) {
        const base = Y2(spectrum || db ? y0 : 0);
        c.globalAlpha = 0.14;
        c.fillStyle = t.color;
        points.forEach(([x, , hi]) =>
          c.fillRect(
            X2(x) - 0.5,
            Math.min(base, Y2(hi)),
            1.2,
            Math.abs(base - Y2(hi)),
          ),
        );
        c.globalAlpha = 1;
      }
      if (view.dots && points.length < cols / 4) {
        c.fillStyle = t.color;
        points.forEach(([x, , hi]) => {
          c.beginPath();
          c.arc(X2(x), Y2(hi), 2.2, 0, 7);
          c.fill();
        });
      }
    });
    vlines.forEach((v, i) => {
      if (v.x < x0 || v.x > x1) return;
      c.strokeStyle = v.color;
      c.lineWidth = 1.5;
      c.setLineDash([5, 4]);
      c.beginPath();
      c.moveTo(X2(v.x), T);
      c.lineTo(X2(v.x), T + ph);
      c.stroke();
      c.setLineDash([]);
      c.fillStyle = v.color;
      c.textAlign = "left";
      fillMath(c, v.label || "", X2(v.x) + 4, T + 12 + (i % 4) * 12);
    });
    view.cursors.forEach((v, i) => {
      c.strokeStyle = i ? "#ff7a59" : "#3ddc84";
      c.lineWidth = 1.2;
      c.beginPath();
      c.moveTo(X2(v), T);
      c.lineTo(X2(v), T + ph);
      c.stroke();
      c.fillStyle = c.strokeStyle;
      c.textAlign = "left";
      c.fillText(i ? "B" : "A", X2(v) + 3, T + ph - 5);
    });
    if (hover != null && hover > L && hover < L + pw) {
      const xv = x0 + ((hover - L) / pw) * (x1 - x0);
      c.strokeStyle = "rgba(239,230,216,.5)";
      c.beginPath();
      c.moveTo(hover, T);
      c.lineTo(hover, T + ph);
      c.stroke();
      const lines = [`x = ${fmt(xv)}`];
      tr.forEach((t) => {
        const i = Math.round((xv - t.x0) / t.dx);
        if (i >= 0 && i < t.y.length) {
          const v = t.y[i] * (t.k || 1);
          lines.push(
            `${t.name || "y"} = ${db ? fmt(toDb(v)) + " dB" : fmt(v)}`,
          );
        }
      });
      const bw = Math.max(...lines.map((s) => c.measureText(s).width)) + 12;
      const bx = hover > L + pw / 2 ? hover - bw - 6 : hover + 6;
      c.fillStyle = "#16263f";
      c.fillRect(bx, T + 4, bw, 6 + lines.length * 13);
      c.fillStyle = "#efe6d8";
      c.textAlign = "left";
      lines.forEach((s, i) => c.fillText(s, bx + 6, T + 17 + i * 13));
    }
    c.restore();
    c.fillStyle = "#efe6d8";
    c.textAlign = "center";
    fillMath(c, xl || "", L + pw / 2, height - 5);
    c.save();
    c.translate(11, T + ph / 2);
    c.rotate(-Math.PI / 2);
    c.fillText(db ? "dB" : yl || "", 0, 0);
    c.restore();
  });
  const click = (e) => {
    const g = geom.current;
    if (!g) return;
    const x = g.x0 + ((e.nativeEvent.offsetX - g.L) / g.pw) * (g.x1 - g.x0);
    if (x < g.x0 || x > g.x1) return;
    setView({ cursors: view.cursors.length >= 2 ? [x] : [...view.cursors, x] });
  };
  const fileName = (title || "plot").replace(/\W+/g, "_");
  const exportCsv = () => {
    let s = "trace,x,y\n";
    tr.forEach((t) => {
      const i0 = Math.max(0, Math.ceil((x0 - t.x0) / t.dx)),
        i1 = Math.min(t.y.length - 1, Math.floor((x1 - t.x0) / t.dx));
      const step = Math.max(1, Math.floor((i1 - i0) / 4e3));
      for (let i = i0; i <= i1; i += step)
        s += `${t.name},${t.x0 + i * t.dx},${t.y[i] * (t.k || 1)}
`;
    });
    downloadText(fileName + ".csv", s, "text/csv");
  };
  const [ca, cb] = view.cursors;
  return (
    <div className={"plot" + (view.big ? " big-plot" : "")} ref={wrap}>
      <div className="ph">
        <b>{title}</b>
        <span className="legend">
          {tr.length > 1 &&
            tr.map((t) => (
              <em key={t.name} style={{ color: t.color }}>
                {"■ "}
                {t.name}
              </em>
            ))}
        </span>
        {onPlay && (
          <button onClick={onPlay} title="Listen (pitch x20)">
            🔊
          </button>
        )}
        <button onClick={() => setView({ big: !view.big })} title="Enlarge">
          {view.big ? "⤡" : "⤢"}
        </button>
      </div>
      {tools && (
        <div className="ptools">
          <button onClick={() => zoom(1 / 1.6)} title="Extend curve (zoom in)">
            X+
          </button>
          <button onClick={() => zoom(1.6)} title="Compress curve (zoom out)">
            X−
          </button>
          <button onClick={() => pan(-0.4)} title="Pan left">
            ◀
          </button>
          <button onClick={() => pan(0.4)} title="Pan right">
            ▶
          </button>
          <button
            onClick={() => setView({ gain: Math.min(64, view.gain * 1.4) })}
            title="Increase vertical scale"
          >
            Y+
          </button>
          <button
            onClick={() => setView({ gain: Math.max(1 / 16, view.gain / 1.4) })}
            title="Decrease vertical scale"
          >
            Y−
          </button>
          {spectrum && !forceDb && (
            <button
              className={view.db ? "on" : ""}
              onClick={() => setView({ db: !view.db })}
            >
              dB
            </button>
          )}
          <button
            className={view.grid ? "on" : ""}
            onClick={() => setView({ grid: !view.grid })}
          >
            Grid
          </button>
          <button
            className={view.fill ? "on" : ""}
            onClick={() => setView({ fill: !view.fill })}
          >
            Fill
          </button>
          <button
            className={view.dots ? "on" : ""}
            onClick={() => setView({ dots: !view.dots })}
            title="Show samples when zoomed in"
          >
            Dots
          </button>
          <button onClick={() => setView({ ...BASE_VIEW, big: view.big })}>
            Reset
          </button>
          {extraButtons}
          <button
            onClick={() =>
              download(fileName + ".png", cv.current.toDataURL("image/png"))
            }
          >
            PNG
          </button>
          <button onClick={exportCsv}>CSV</button>
        </div>
      )}
      <canvas
        ref={cv}
        onClick={click}
        onMouseMove={(e) => setHover(e.nativeEvent.offsetX)}
        onMouseLeave={() => setHover(null)}
      />
      {bar && tr.length > 0 && (
        <RangeBar
          domain={dom}
          value={[x0, x1]}
          onChange={setRange}
          onReset={() => setView({ x: null })}
          data={tr[0].y}
          dataX0={tr[0].x0}
          dataDx={tr[0].dx}
          color={tr[0].color}
        />
      )}
      <div className="pinfo">
        {info}
        {ca != null && (
          <span>
            {"A = "}
            {fmt(ca)}
          </span>
        )}
        {cb != null && (
          <span>
            {"B = "}
            {fmt(cb)}
            {" · Δ = "}
            {fmt(Math.abs(cb - ca))}
            {!spectrum && cb !== ca
              ? ` · 1/Δ = ${fmt(1 / Math.abs(cb - ca))} Hz`
              : ""}
          </span>
        )}
        {view.cursors.length > 0 && (
          <button onClick={() => setView({ cursors: [] })}>clear</button>
        )}
      </div>
    </div>
  );
}

// src/tabs/Signals.jsx
function Signals({ p, upd, r, blk, store, setStore, listen, snaps }) {
  const [layout, setLayout] = useState("grid");
  const [overlayIO, setOverlayIO] = useState(false);
  const [compare, setCompare] = useState(false);
  const [link, setLink] = useState(false);
  const [live, setLive] = useState(false);
  const [offset, setOffset] = useState(0);
  const [a, o] = ioOf(blk, r),
    cfg = r.cfg,
    b = BLOCKS[blk];
  // Messages and Output blocks show one signal only (no input/output split)
  const single =
    b.id === "msg" ? "Message" : b.id === "out" ? "Recovered message" : null;
  const overlay = overlayIO && !single;
  useEffect(() => {
    if (!live) return void 0;
    const timer = setInterval(() => setOffset((v) => (v + 6e-3) % 4.5), 50);
    return () => clearInterval(timer);
  }, [live]);
  const T = (y, name, color, dash) =>
    y ? { x0: cfg.t0, dx: 1 / cfg.Fs, y, name, color, dash } : null;
  const S = (y, name, color, dash) => {
    if (!y) return null;
    const rec = specOf(y, cfg);
    return { x0: 0, dx: rec.df, y: rec.pos, name, color, dash };
  };
  const timeInfo = (y, id) => {
    if (!y) return null;
    const range = (store[id] && store[id].x) || [1, 1.5];
    const s = timeStats(y, cfg, range[0], range[1]);
    return (
      s && (
        <span>
          {"peak-peak "}
          {fmt(s.pp)}
          {" · RMS "}
          {fmt(s.rms)}
          {" · mean "}
          {fmt(s.mean)}
        </span>
      )
    );
  };
  const freqInfo = (y) => {
    if (!y) return null;
    const rec = specOf(y, cfg),
      pk = findPeaks(rec, 0, 2e3, 3);
    return (
      <span>
        {"peaks "}
        {pk.map((x) => fmt(x.f)).join(", ") || "-"}
        {" Hz · 1% BW "}
        {fmt(bw1pct(rec))}
        {" Hz"}
      </span>
    );
  };
  const ghost = compare && snaps.length ? snaps[snaps.length - 1] : null;
  const ghostTime =
    ghost && T(ghost.out, `snapshot #${ghost.id}`, "#c792ea", true);
  const linked = (id, group) => (link ? `link-${group}` : id);
  const timePlot = (key, title, y, color, extra = []) => {
    const id = linked(key, "t");
    const liveStore = live
      ? { [id]: { ...(store[id] || {}), x: [offset, offset + 0.3] } }
      : store;
    return (
      <Plot
        id={id}
        title={title}
        xl="t (s)"
        yl="amplitude"
        store={liveStore}
        setStore={setStore}
        initial={[1, 1.5]}
        traces={[
          T(y, title.replace(/ waveform$/, "").split(" (")[0], color),
          ...extra,
        ]}
        empty="No input at this block"
        info={timeInfo(y, id)}
        onPlay={y ? () => listen(y, title) : null}
      />
    );
  };
  const freqPlot = (key, title, y, color, extra = []) => (
    <Plot
      id={linked(key, "f")}
      title={title}
      xl="f (Hz)"
      yl="|X(f)|"
      spectrum={true}
      store={store}
      setStore={setStore}
      domain={[0, cfg.Fs / 2]}
      initial={[0, 800]}
      traces={[
        S(y, title.replace(/ spectrum$/, "").split(" (")[0], color),
        ...extra,
      ]}
      empty="No input at this block"
      info={freqInfo(y)}
    />
  );
  return (
    <>
      <div className="bar">
        <b className="bn">
          {b.icon} {b.name}
        </b>
        <code>{tex(b.eq)}</code>
      </div>
      <div className="bar">
        <b>Channel</b>
        <Seg
          v={String(p.ch)}
          set={(v) => upd({ ch: +v })}
          opts={[
            ["0", "CH1"],
            ["1", "CH2"],
            ["2", "CH3"],
          ]}
        />
      </div>
      <div className="bar">
        <button
          className={layout === "grid" ? "on" : ""}
          onClick={() => setLayout("grid")}
        >
          2 × 2
        </button>
        <button
          className={layout === "stack" ? "on" : ""}
          onClick={() => setLayout("stack")}
        >
          Stacked
        </button>
        {!single && (
          <button
            className={overlayIO ? "on" : ""}
            onClick={() => setOverlayIO(!overlayIO)}
          >
            Overlay in/out
          </button>
        )}
        <button className={link ? "on" : ""} onClick={() => setLink(!link)}>
          🔗 Link axes
        </button>
        <button className={live ? "on" : ""} onClick={() => setLive(!live)}>
          ◉ Live scope
        </button>
        <button
          className={compare ? "on" : ""}
          disabled={!snaps.length}
          onClick={() => setCompare(!compare)}
          title="Show last snapshot as a dashed trace"
        >
          Ghost snapshot
        </button>
      </div>
      <div
        className={"grid" + (layout === "stack" || overlay ? " one" : "")}
        data-tour="plots"
      >
        {single ? (
          <>
            {timePlot("out-t", `${single} waveform`, o, COLORS.out)}
            {freqPlot("out-f", `${single} spectrum`, o, COLORS.out)}
          </>
        ) : overlay ? (
          <>
            {timePlot("ov-t", "Input vs output (time)", a, COLORS.in, [
              T(o, "Output", COLORS.out),
            ])}
            {freqPlot("ov-f", "Input vs output (spectrum)", a, COLORS.in, [
              S(o, "Output", COLORS.out),
            ])}
          </>
        ) : (
          <>
            {timePlot("in-t", "Input (time)", a, COLORS.in)}
            {timePlot("out-t", "Output (time)", o, COLORS.out)}
            {freqPlot("in-f", "Input (spectrum)", a, COLORS.in)}
            {freqPlot("out-f", "Output (spectrum)", o, COLORS.out)}
          </>
        )}
      </div>
      <h4 className="sec">Original vs recovered message</h4>
      <Plot
        id="msg-vs-out"
        title="Message and receiver output"
        xl="t (s)"
        yl="amplitude"
        store={store}
        setStore={setStore}
        initial={[1, 1.5]}
        traces={[
          T(r.m, "original", COLORS.ref),
          T(r.out, "recovered", COLORS.out),
          ghostTime,
        ]}
        info={
          <span>
            {"RMSE "}
            {r.rmse.toFixed(4)}
          </span>
        }
      />
    </>
  );
}

// src/tabs/ImageLab.jsx
function ImageLab({ p, r, upd, store, setStore }) {
  const [sweep, setSweep] = useState(null);
  const cache = useRef({});
  const d = derive(p),
    cfg = r.cfg,
    io = imageChannel(p, d);
  const att = p.rfOn ? rfAttenuation(p, d.fc, d.fImg) : 0,
    bad = io >= 0 && att < 30;
  const err = useMemo(() => r.out.map((v, i) => v - r.m[i]), [r]);
  const rec = specOf(r.rx, cfg);
  const T = (y, name, color) => ({
    x0: cfg.t0,
    dx: 1 / cfg.Fs,
    y,
    name,
    color,
  });
  const doSweep = async () => {
    const pts = [],
      base = { ...p, loMode: "auto" };
    for (let f = 20; f <= 600; f += 20) {
      pts.push((await runChain({ ...base, fif: f }, cache.current)).rmse);
      setSweep({ pts: [...pts], running: f < 600 });
    }
  };
  const safeBands = [];
  for (let f = 20; f <= 600; f += 20) {
    const q = { ...p, fif: f, loMode: "auto" },
      dd = derive(q);
    if (
      imageChannel(q, dd) < 0 ||
      (p.rfOn && rfAttenuation(q, dd.fc, dd.fImg) >= 40)
    )
      safeBands.push({ x0: f - 10, x1: f + 10, color: "rgba(61,220,132,.16)" });
  }
  const best =
    sweep && !sweep.running
      ? 20 + 20 * sweep.pts.indexOf(Math.min(...sweep.pts))
      : null;
  return (
    <>
      <div className={"banner " + (bad ? "bad" : "good")}>
        {io < 0
          ? "Image falls in empty spectrum"
          : bad
            ? `Image falls on CH${io + 1}: interference!`
            : `Image falls on CH${io + 1}, RF filter rejects it (${attText(att)} dB)`}
        <small>
          {tex("f_image = ")}
          {num(d.fImg, 1)}
          {" Hz"}
        </small>
      </div>
      <div className="grid one">
        <Plot
          id="img-rx"
          title="Received FDM spectrum"
          xl="f (Hz)"
          yl="|X(f)|"
          spectrum={true}
          store={store}
          setStore={setStore}
          h={240}
          domain={[0, cfg.Fs / 2]}
          initial={[0, Math.max(800, d.fImg + 100)]}
          traces={[
            { x0: 0, dx: rec.df, y: rec.pos, name: "FDM", color: COLORS.in },
          ]}
          bands={[
            { x0: p.fif - d.W, x1: p.fif + d.W, color: "rgba(229,195,75,.25)" },
          ]}
          vlines={[
            { x: d.fc, color: "#3ddc84", label: `wanted ${d.fc}` },
            { x: d.fLO, color: "#efe6d8", label: `LO ${d.fLO}` },
            { x: d.fImg, color: "#ff4d5e", label: `image ${num(d.fImg, 0)}` },
          ]}
        />
        <Plot
          id="img-msg"
          title="Recovered vs original"
          xl="t (s)"
          yl="amplitude"
          store={store}
          setStore={setStore}
          initial={[1, 1.5]}
          traces={[
            T(r.m, "original", COLORS.ref),
            T(r.out, "recovered", COLORS.out),
          ]}
        />
        <Plot
          id="img-err"
          title={`Error signal (RMSE ${num(r.rmse, 4)})`}
          xl="t (s)"
          yl="error"
          store={store}
          setStore={setStore}
          initial={[1, 1.5]}
          traces={[T(err, "error", COLORS.err)]}
        />
        <div>
          <div className="bar">
            <b>{tex("RMSE versus fIF")}</b>
            <button onClick={doSweep} disabled={sweep && sweep.running}>
              Compute sweep
            </button>
            {sweep && sweep.running && (
              <progress value={sweep.pts.length} max="30" />
            )}
            {best && (
              <button onClick={() => upd({ fif: best, loMode: "auto" })}>
                {tex("Apply best fIF = ")}
                {best}
                {" Hz"}
              </button>
            )}
          </div>
          <Plot
            id="img-sweep"
            title="Green bands: image-safe choices"
            xl="fIF (Hz)"
            yl="RMSE"
            spectrum={true}
            store={store}
            setStore={setStore}
            domain={[20, 600]}
            bands={safeBands}
            empty="Press Compute sweep"
            traces={
              sweep
                ? [
                    {
                      x0: 20,
                      dx: 20,
                      y: Float64Array.from(sweep.pts),
                      name: "RMSE",
                      color: COLORS.out,
                    },
                  ]
                : []
            }
            vlines={[{ x: p.fif, color: "#efe6d8", label: `fIF ${p.fif}` }]}
          />
        </div>
      </div>
    </>
  );
}

// src/tabs/Filters.jsx
function response(H2, max) {
  const n = Math.floor(max / 0.5) + 1,
    y = new Float64Array(n);
  for (let i = 0; i < n; i++) y[i] = H2(i * 0.5);
  return { x0: 0, dx: 0.5, y, name: "|H(f)|", color: COLORS.out };
}
function Filters({ p, r, upd, store, setStore }) {
  const [probe, setProbe] = useState(300);
  const [orderRmse, setOrderRmse] = useState([]);
  const [running, setRunning] = useState(false);
  const cache = useRef({});
  const d = derive(p),
    cfg = r.cfg,
    io = imageChannel(p, d);
  const list = [
    ["RF filter", "rfOn", r.rx, Hrf(p, d.fc), Math.max(d.fc + 300, 700)],
    ["IF filter", "ifOn", r.mix, Hif(p), 700],
    ["Low-pass", "lpOn", r.det, Hlp(p), 300],
  ];
  const Bm = p.f.map((f) => messageBandwidth(f));
  const edge =
    io >= 0
      ? p.fc[io] > d.fc
        ? p.fc[io] - Bm[io]
        : p.fc[io] + Bm[io]
      : d.fImg;
  const att = (f, n) =>
    10 * Math.log10(1 + Math.pow(Math.abs(f - d.fc) / d.B, 2 * n));
  const orders = Array.from({ length: 10 }, (_, i) => ({
    n: i + 1,
    image: att(d.fImg, i + 1),
    edge: att(edge, i + 1),
  }));
  const best = orders.find((x) => x.edge >= p.target);
  const computeOrders = async () => {
    const out = [];
    setRunning(true);
    for (let n = 1; n <= 10; n++) {
      out.push(
        (
          await runChain(
            { ...p, rfOn: true, rfType: "practical", rfOrder: n },
            cache.current,
          )
        ).rmse,
      );
      setOrderRmse([...out]);
    }
    setRunning(false);
  };
  return (
    <>
      <div className="bar">
        <label>Attenuation probe at f =</label>
        <Num value={probe} onCommit={setProbe} min={0} />
        {" Hz"}
      </div>
      {list.map(([name, key, sig, H2, max]) => {
        const rec = specOf(sig, cfg),
          h = H2(probe);
        const traces = [
          {
            x0: 0,
            dx: rec.df,
            y: rec.pos,
            k: 1 / (rec.max || 1),
            name: "input",
            color: COLORS.in,
          },
          response(H2, cfg.Fs / 2),
        ];
        return (
          <div key={name} className="fblock">
            <h4>
              {name} {!p[key] && <em>(bypassed)</em>}
            </h4>
            <div className="grid">
              <Plot
                id={name + "-lin"}
                title="Linear"
                xl="f (Hz)"
                yl="magnitude"
                spectrum={true}
                store={store}
                setStore={setStore}
                domain={[0, cfg.Fs / 2]}
                initial={[0, max]}
                traces={traces}
                vlines={[{ x: probe, color: "#e5c34b", label: "probe" }]}
              />
              <Plot
                id={name + "-db"}
                title="Decibel"
                xl="f (Hz)"
                yl="dB"
                spectrum={true}
                forceDb={true}
                store={store}
                setStore={setStore}
                domain={[0, cfg.Fs / 2]}
                initial={[0, max]}
                traces={traces}
                vlines={[{ x: probe, color: "#e5c34b", label: "probe" }]}
              />
            </div>
            <div className="muted">
              A(
              {probe}
              {" Hz) = "}
              <b>
                {attText(h <= 1e-9 ? Infinity : -20 * Math.log10(h))}
                {" dB"}
              </b>
            </div>
          </div>
        );
      })}
      <div className="fblock">
        <h4>
          {"Order explorer "}
          <em>
            {"image "}
            {num(d.fImg, 0)}
            {" Hz, nearest edge "}
            {num(edge, 0)}
            {" Hz"}
          </em>
        </h4>
        <div className="bar">
          <label>Target (dB)</label>
          <Num value={p.target} onCommit={(v) => upd({ target: v })} min={0} />
          <button onClick={computeOrders} disabled={running}>
            Compute RMSE per order
          </button>
          {running && <progress value={orderRmse.length} max="10" />}
        </div>
        <table className="tbl">
          <thead>
            <tr>
              <th>n</th>
              <th>at image (dB)</th>
              <th>at edge (dB)</th>
              <th>RMSE</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {orders.map((x, i) => (
              <tr key={x.n} className={best && best.n === x.n ? "hl" : ""}>
                <td>{x.n}</td>
                <td>{attText(x.image)}</td>
                <td>{attText(x.edge)}</td>
                <td>{orderRmse[i] != null ? num(orderRmse[i], 4) : "-"}</td>
                <td>
                  <button
                    onClick={() =>
                      upd({ rfOn: true, rfType: "practical", rfOrder: x.n })
                    }
                  >
                    use
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="muted">
          {best
            ? `Smallest order reaching ${p.target} dB at the edge: n = ${best.n}`
            : `No order up to 10 reaches ${p.target} dB`}
        </div>
      </div>
    </>
  );
}

// src/tabs/SpectrumMap.jsx
var RANGE = 2300;
var X = (f) => 500 + (f * 470) / RANGE;
function SpectrumMap({ p, upd }) {
  const d = derive(p),
    svg = useRef(null),
    dragging = useRef(false);
  const comps = [];
  for (let i = 0; i < 3; i++)
    for (const sign of [1, -1]) comps.push({ i, c: sign * p.fc[i] });
  const shape = (i, cx, base, fill, opacity, key) => {
    const w = 11,
      h = 62;
    const path =
      i === 0
        ? `M${cx - w},${base} L${cx},${base - h} L${cx + w},${base} Z`
        : i === 1
          ? `M${cx - w},${base} A${w},${h} 0 0 1 ${cx + w},${base} Z`
          : `M${cx - w},${base} V${base - h * 0.8} H${cx + w} V${base} Z`;
    return (
      <path
        key={key}
        d={path}
        fill={fill}
        fillOpacity={opacity}
        stroke={CH_COLORS[i]}
        strokeWidth="1.4"
        className="moving"
      />
    );
  };
  const drag = (e) => {
    if (!dragging.current) return;
    const rect = svg.current.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 1e3;
    const f = Math.round(
      Math.min(1500, Math.max(1, Math.abs(((x - 500) * RANGE) / 470))),
    );
    upd({ loMode: "manual", loManual: f });
  };
  const labels = [];
  const mixed = comps.flatMap(({ i, c }) =>
    [1, -1].map((s) => {
      const f = c + s * d.fLO,
        inIF = Math.abs(Math.abs(f) - p.fif) <= p.ifW + 1;
      if (inIF && f > 0 && !p.mute[i]) labels.push({ x: X(f), i });
      return (
        <g key={`${i}_${c}_${s}`} opacity={p.mute[i] ? 0.15 : 1}>
          {shape(i, X(f), 420, s > 0 ? "#4d8dff" : "#ff4d5e", 0.42, "m")}
        </g>
      );
    }),
  );
  return (
    <div>
      <svg
        ref={svg}
        className="schem"
        viewBox="0 0 1000 470"
        onPointerMove={drag}
        onPointerUp={() => (dragging.current = false)}
        onPointerLeave={() => (dragging.current = false)}
      >
        {[120, 250, 420].map((y) => (
          <line key={y} x1="20" x2="980" y1={y} y2={y} stroke="#8f9bb0" />
        ))}
        <text x="22" y="26" className="sc-t">
          FDM spectrum
        </text>
        {comps.map(({ i, c }, k) => (
          <g key={k} opacity={p.mute[i] ? 0.2 : 1}>
            {shape(i, X(c), 120, CH_COLORS[i], 0.55, "s")}
            {c > 0 && (
              <text x={X(c)} y="140" className="sc-l" textAnchor="middle">
                CH
                {i + 1}
              </text>
            )}
          </g>
        ))}
        <text x="22" y="164" className="sc-t">
          {"Local oscillator "}
          {d.fLO}
          {" Hz (drag the arrows)"}
        </text>
        {[1, -1].map((s) => (
          <g
            key={s}
            className="lo"
            onPointerDown={() => (dragging.current = true)}
          >
            <rect
              x={X(s * d.fLO) - 12}
              y="178"
              width="24"
              height="76"
              fill="transparent"
            />
            <line
              x1={X(s * d.fLO)}
              x2={X(s * d.fLO)}
              y1="250"
              y2="190"
              stroke="#efe6d8"
              strokeWidth="3"
            />
            <polygon
              points={`${X(s * d.fLO) - 7},198 ${X(s * d.fLO) + 7},198 ${X(s * d.fLO)},184`}
              fill="#efe6d8"
            />
          </g>
        ))}
        <text x="22" y="282" className="sc-t">
          {"Mixer output: "}
          <tspan fill="#6ea8ff">{texSvg("+fLO")}</tspan>
          {" / "}
          <tspan fill="#ff6b6b">{texSvg("−fLO")}</tspan>
        </text>
        {[1, -1].map((s) => (
          <rect
            key={s}
            x={X(s * p.fif) - (p.ifW * 470) / RANGE}
            y="290"
            width={(2 * p.ifW * 470) / RANGE}
            height="140"
            fill="#e5c34b"
            fillOpacity=".25"
            stroke="#e5c34b"
            strokeDasharray="4 3"
          />
        ))}
        {mixed}
        {labels.map((l, k) => (
          <text
            key={k}
            x={l.x}
            y={300 + k * 14}
            className="sc-l hot"
            textAnchor="middle"
          >
            CH
            {l.i + 1}
            {l.i === p.ch ? " ✓" : " ⚠ image"}
          </text>
        ))}
        {[-2e3, -1500, -1e3, -500, 0, 500, 1e3, 1500, 2e3].map((f) => (
          <g key={f}>
            <line x1={X(f)} x2={X(f)} y1="420" y2="426" stroke="#8f9bb0" />
            <text x={X(f)} y="440" className="sc-l" textAnchor="middle">
              {f}
            </text>
          </g>
        ))}
        <text x="980" y="460" textAnchor="end" className="sc-l">
          f (Hz)
        </text>
      </svg>
      <Slider
        label="fLO"
        v={d.fLO}
        min={1}
        max={1500}
        on={(v) => upd({ loMode: "manual", loManual: v })}
        unit="Hz"
      />
      <button onClick={() => upd({ loMode: "auto" })}>
        Back to automatic LO
      </button>
    </div>
  );
}

// src/tabs/Radio.jsx
var LO_MIN = 50;
var LO_MAX = 850;
function Radio({ p, r, upd, listen, stop, listening }) {
  const d = derive(p),
    knob = useRef(null),
    turning = useRef(null);
  const stations = [0, 1, 2].filter(
    (i) =>
      !p.mute[i] &&
      Math.abs(Math.abs(d.fLO - p.fc[i]) - p.fif) <= Math.max(p.ifW, 1),
  );
  const stats = timeStats(r.out, r.cfg, 1, 3);
  const level = Math.min(
    1,
    (stats ? stats.rms : 0) / (Math.max(p.amp, 0.1) * 0.9),
  );
  const angle =
    -135 +
    ((Math.min(LO_MAX, Math.max(LO_MIN, d.fLO)) - LO_MIN) / (LO_MAX - LO_MIN)) *
      270;
  const tune = (f) =>
    upd({
      loMode: "manual",
      loManual: Math.round(Math.min(LO_MAX, Math.max(LO_MIN, f))),
    });
  const move = (e) => {
    const t = turning.current;
    if (t) tune(t.f + (t.y - e.clientY) * 2 + (e.clientX - t.x) * 2);
  };
  const dial = (f) => 20 + ((f - LO_MIN) / (LO_MAX - LO_MIN)) * 560;
  return (
    <div className="radio">
      <svg viewBox="0 0 600 90" className="dial">
        {Array.from({ length: 17 }, (_, i) => LO_MIN + i * 50).map((f) => (
          <g key={f}>
            <line x1={dial(f)} x2={dial(f)} y1="52" y2="62" stroke="#8f9bb0" />
            <text x={dial(f)} y="76" className="sc-l" textAnchor="middle">
              {f}
            </text>
          </g>
        ))}
        {[0, 1, 2].map((i) => {
          const f = p.fc[i] + d.sgn * p.fif;
          if (f < LO_MIN || f > LO_MAX || p.mute[i]) return null;
          return (
            <g
              key={i}
              className="station-mark"
              onClick={() => {
                upd({ ch: i, loMode: "auto" });
              }}
            >
              <circle cx={dial(f)} cy="34" r="12" fill={CH_COLORS[i]} />
              <text x={dial(f)} y="38" textAnchor="middle">
                {i + 1}
              </text>
            </g>
          );
        })}
        <line
          x1={dial(Math.min(LO_MAX, Math.max(LO_MIN, d.fLO)))}
          x2={dial(Math.min(LO_MAX, Math.max(LO_MIN, d.fLO)))}
          y1="6"
          y2="64"
          stroke="#c4472f"
          strokeWidth="3"
        />
      </svg>
      <div className="radio-row">
        <div className="knobwrap">
          <div
            ref={knob}
            className="knob"
            style={{ transform: `rotate(${angle}deg)` }}
            role="slider"
            tabIndex={0}
            aria-label="tuning"
            aria-valuenow={d.fLO}
            onPointerDown={(e) => {
              knob.current.setPointerCapture(e.pointerId);
              turning.current = { x: e.clientX, y: e.clientY, f: d.fLO };
            }}
            onPointerMove={move}
            onPointerUp={() => (turning.current = null)}
            onKeyDown={(e) => {
              if (e.key === "ArrowUp") {
                e.preventDefault();
                tune(d.fLO + 5);
              }
              if (e.key === "ArrowDown") {
                e.preventDefault();
                tune(d.fLO - 5);
              }
            }}
          >
            <i />
          </div>
          <div className="muted">drag to tune</div>
        </div>
        <div className="screen">
          <div className="freq">
            {num(d.fLO, 0)}
            <small>{" Hz LO"}</small>
          </div>
          <div className="now">
            {stations.length === 0 && "no station"}
            {stations.map((i) => (
              <b key={i} style={{ color: CH_COLORS[i] }}>
                CH
                {i + 1}
                {" ("}
                {p.f[i]}
                {" Hz tone) "}
              </b>
            ))}
            {stations.length > 1 && (
              <span className="wn">two stations collide</span>
            )}
          </div>
          <div className="smeter">
            {Array.from({ length: 20 }, (_, i) => (
              <i
                key={i}
                className={i / 20 < level ? (i > 15 ? "hot" : "lit") : ""}
              />
            ))}
          </div>
          <div className="pre">
            <button
              className="big"
              onClick={() => (listening ? stop() : listen(r.out, "radio"))}
            >
              {listening ? "■ Stop sound" : "🔊 Listen"}
            </button>
            <button onClick={() => tune(d.fLO - 5)}>− 5 Hz</button>
            <button onClick={() => tune(d.fLO + 5)}>+ 5 Hz</button>
            <button onClick={() => upd({ loMode: "auto" })}>Auto tune</button>
          </div>
          <div className="muted">
            Sound is played 20× faster so the tones are audible. It follows the
            receiver output as you tune.
          </div>
        </div>
      </div>
      <Plot
        title="What comes out of the speaker"
        xl="t (s)"
        yl="amplitude"
        initial={[1, 1.5]}
        domain={[r.cfg.t0, r.cfg.t1]}
        traces={[
          {
            x0: r.cfg.t0,
            dx: 1 / r.cfg.Fs,
            y: r.out,
            name: "output",
            color: COLORS.out,
          },
        ]}
      />
    </div>
  );
}

// src/tabs/Probe.jsx
function Select({ value, onChange }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {NODES.map(([k, l]) => (
        <option key={k} value={k}>
          {l}
        </option>
      ))}
    </select>
  );
}
function XY({ a, b, cfg }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current.getContext("2d"),
      S = 300;
    c.clearRect(0, 0, S, S);
    const i0 = Math.round((1 - cfg.t0) * cfg.Fs),
      n = cfg.Fs;
    let peak = 1e-9;
    for (let i = i0; i < i0 + n; i++)
      peak = Math.max(peak, Math.abs(a[i]), Math.abs(b[i]));
    const m = (v) => S / 2 + (v / peak) * (S / 2 - 12);
    c.strokeStyle = "#243651";
    c.beginPath();
    c.moveTo(S / 2, 0);
    c.lineTo(S / 2, S);
    c.moveTo(0, S / 2);
    c.lineTo(S, S / 2);
    c.stroke();
    c.strokeStyle = "rgba(61,220,132,.55)";
    c.beginPath();
    for (let i = i0; i < i0 + n; i += 2) {
      if (i === i0) c.moveTo(m(a[i]), S - m(b[i]));
      else c.lineTo(m(a[i]), S - m(b[i]));
    }
    c.stroke();
  }, [a, b, cfg]);
  return <canvas ref={ref} width="300" height="300" className="xy" />;
}
function Spectrogram({ y, cfg }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current.getContext("2d"),
      W2 = 600,
      H2 = 220,
      size = cfg.fast ? 1024 : 2048;
    const frames = [];
    let peak = 1e-9;
    for (let col = 0; col < 150; col++) {
      const t = -0.5 + (col / 150) * 6;
      const start = Math.round((t - cfg.t0) * cfg.Fs) - size / 2;
      const re = new Float64Array(size * 4),
        im = new Float64Array(size * 4);
      for (let i = 0; i < size; i++)
        re[i] =
          (y[start + i] || 0) *
          (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / size));
      fft(re, im, false);
      const bins = Math.ceil(1e3 / (cfg.Fs / (size * 4)));
      const mags = new Float64Array(bins);
      for (let k = 0; k < bins; k++) {
        mags[k] = Math.hypot(re[k], im[k]);
        peak = Math.max(peak, mags[k]);
      }
      frames.push(mags);
    }
    c.fillStyle = "#0a1220";
    c.fillRect(0, 0, W2, H2);
    frames.forEach((mags, col) => {
      for (let row = 0; row < H2; row++) {
        const v = mags[Math.floor((1 - row / H2) * (mags.length - 1))] / peak;
        const level = Math.max(0, 1 + (20 * Math.log10(v + 1e-9)) / 50);
        if (level > 0.02) {
          c.fillStyle = `hsl(${220 - 210 * level} 85% ${10 + 55 * level}%)`;
          c.fillRect(col * 4, row, 4, 1);
        }
      }
    });
    c.fillStyle = "#efe6d8";
    c.font = "11px monospace";
    ["1000 Hz", "750", "500", "250"].forEach((s, i) =>
      c.fillText(s, 4, 12 + (i * H2) / 4),
    );
    c.fillText("-0.5 s", 4, H2 - 4);
    c.fillText("5.5 s", W2 - 36, H2 - 4);
  }, [y, cfg]);
  return <canvas ref={ref} width="600" height="220" className="gram" />;
}
function Probe({ r, store, setStore, listen }) {
  const [na, setA] = useState("rx"),
    [nb, setB] = useState("out");
  const a = r[na],
    b = r[nb],
    cfg = r.cfg;
  const label = (k) => NODES.find((n) => n[0] === k)[1];
  const T = (y, name, color) => ({
    x0: cfg.t0,
    dx: 1 / cfg.Fs,
    y,
    name,
    color,
  });
  const S = (y, name, color) => {
    const rec = specOf(y, cfg);
    return { x0: 0, dx: rec.df, y: rec.pos, name, color };
  };
  return (
    <>
      <div className="bar">
        <label style={{ color: COLORS.in }}>Probe A</label>
        <Select value={na} onChange={setA} />
        <label style={{ color: COLORS.out }}>Probe B</label>
        <Select value={nb} onChange={setB} />
        <button
          onClick={() => {
            setA(nb);
            setB(na);
          }}
        >
          ⇄ swap
        </button>
        <button onClick={() => listen(a, "A")}>🔊 A</button>
        <button onClick={() => listen(b, "B")}>🔊 B</button>
      </div>
      <div className="grid one">
        <Plot
          id="pr-a"
          title={"A: " + label(na)}
          xl="t (s)"
          yl="amplitude"
          store={store}
          setStore={setStore}
          initial={[1, 1.5]}
          traces={[T(a, "A", COLORS.in)]}
        />
        <Plot
          id="pr-b"
          title={"B: " + label(nb)}
          xl="t (s)"
          yl="amplitude"
          store={store}
          setStore={setStore}
          initial={[1, 1.5]}
          traces={[T(b, "B", COLORS.out)]}
        />
        <Plot
          id="pr-s"
          title="Spectra of A and B"
          xl="f (Hz)"
          yl="|X(f)|"
          spectrum={true}
          store={store}
          setStore={setStore}
          domain={[0, cfg.Fs / 2]}
          initial={[0, 800]}
          traces={[S(a, "A", COLORS.in), S(b, "B", COLORS.out)]}
        />
      </div>
      <div className="grid">
        <div>
          <h4>XY mode (A horizontal, B vertical)</h4>
          <XY a={a} b={b} cfg={cfg} />
        </div>
        <div>
          <h4>Spectrogram of A</h4>
          <Spectrogram y={a} cfg={cfg} />
        </div>
      </div>
    </>
  );
}

// src/tabs/Phase.jsx
function Phase({ p, upd }) {
  const [t, setT] = useState(0),
    [spin, setSpin] = useState(true);
  useEffect(() => {
    if (!spin) return void 0;
    const timer = setInterval(
      () => setT((v) => (v + 0.04) % (Math.PI * 2)),
      40,
    );
    return () => clearInterval(timer);
  }, [spin]);
  const ph = (p.phase * Math.PI) / 180,
    gain2 = Math.cos(ph);
  const C = 150,
    R = 110;
  const vec = (angle, color, label) => {
    const x = C + R * Math.cos(angle),
      y = C - R * Math.sin(angle);
    return (
      <g>
        <line x1={C} y1={C} x2={x} y2={y} stroke={color} strokeWidth="3" />
        <circle cx={x} cy={y} r="5" fill={color} />
        <text x={x + 6} y={y - 6} fill={color} fontSize="12">
          {label}
        </text>
      </g>
    );
  };
  const X2 = (deg) => 40 + (deg / 180) * 520,
    Y2 = (g) => 110 - g * 90;
  let curve = "";
  for (let deg = 0; deg <= 180; deg += 3)
    curve +=
      (deg ? "L" : "M") + X2(deg) + "," + Y2(Math.cos((deg * Math.PI) / 180));
  return (
    <div>
      <div className="grid">
        <div>
          <h4>Carrier and local copy</h4>
          <svg viewBox="0 0 300 300" className="schem">
            <circle cx={C} cy={C} r={R} fill="none" stroke="#243651" />
            <line x1="20" x2="280" y1={C} y2={C} stroke="#243651" />
            <line x1={C} x2={C} y1="20" y2="280" stroke="#243651" />
            {vec(t, "#6ea8ff", "signal")}
            {vec(t + ph, "#ff7a59", "detector")}
          </svg>
          <button onClick={() => setSpin(!spin)}>
            {spin ? "Freeze" : "Rotate"}
          </button>
        </div>
        <div>
          <h4>Seen from the signal (rotating frame)</h4>
          <svg viewBox="0 0 300 300" className="schem">
            <circle cx={C} cy={C} r={R} fill="none" stroke="#243651" />
            {vec(0, "#6ea8ff", "signal")}
            {vec(ph, "#ff7a59", "detector")}
            <line
              x1={C + R * Math.cos(ph)}
              y1={C - R * Math.sin(ph)}
              x2={C + R * gain2}
              y2={C}
              stroke="#e5c34b"
              strokeDasharray="4 3"
            />
            <line
              x1={C}
              y1={C + 8}
              x2={C + R * gain2}
              y2={C + 8}
              stroke="#3ddc84"
              strokeWidth="6"
            />
            <text x={C - 40} y={C + 34} fill="#3ddc84" fontSize="13">
              {"projection = "}
              {num(gain2, 2)}
            </text>
          </svg>
        </div>
      </div>
      <h4>Output gain cos φ</h4>
      <svg viewBox="0 0 600 220" className="schem">
        <line x1="40" x2="560" y1={Y2(0)} y2={Y2(0)} stroke="#8f9bb0" />
        <path d={curve} fill="none" stroke="#6ea8ff" strokeWidth="2" />
        <circle cx={X2(p.phase)} cy={Y2(gain2)} r="7" fill="#c4472f" />
        {[0, 45, 90, 135, 180].map((v) => (
          <text key={v} x={X2(v)} y="215" className="sc-l" textAnchor="middle">
            {v}°
          </text>
        ))}
        {[1, 0, -1].map((v) => (
          <text key={v} x="30" y={Y2(v) + 4} className="sc-l" textAnchor="end">
            {v}
          </text>
        ))}
      </svg>
      <Slider
        label="phase φ"
        v={p.phase}
        min={0}
        max={180}
        on={(v) => upd({ phase: v })}
        unit="°"
      />
      <div className="muted">
        {Math.abs(gain2) < 0.05
          ? "Quadrature null: the message disappears."
          : gain2 < 0
            ? "The recovered message is inverted."
            : `The message keeps ${num(gain2 * 100, 0)}% of its amplitude.`}
      </div>
    </div>
  );
}

// src/tabs/Learn.jsx
function Learn({ p, r, upd, done, resetDone }) {
  const [hint, setHint] = useState(null);
  const [q, setQ] = useState(0),
    [pick, setPick] = useState(null),
    [score, setScore] = useState(0),
    [finished, setFinished] = useState(false);
  const item = QUIZ[q];
  const choose = (i) => {
    if (pick != null) return;
    setPick(i);
    if (i === item.k) setScore((s) => s + 1);
  };
  const next = () => {
    if (q + 1 < QUIZ.length) {
      setQ(q + 1);
      setPick(null);
    } else setFinished(true);
  };
  const restart = () => {
    setQ(0);
    setPick(null);
    setScore(0);
    setFinished(false);
  };
  const stars = done.length;
  return (
    <>
      <div className="bar">
        <b className="bn">Missions</b>
        <span className="stars">
          {"★".repeat(stars)}
          {"☆".repeat(MISSIONS.length - stars)}
        </span>
        <span className="grow" />
        <button onClick={() => upd({ ...DEFAULTS })}>
          Start from default settings
        </button>
        <button onClick={resetDone}>Reset progress</button>
      </div>
      <div className="missions">
        {MISSIONS.map((m) => {
          const ok = done.includes(m.id),
            now = r && r.p === p && m.check(p, r);
          return (
            <div
              key={m.id}
              className={"mission" + (ok ? " done" : "") + (now ? " now" : "")}
            >
              <h4>
                {ok ? "✔ " : ""}
                {m.title}
              </h4>
              <p>{tex(m.goal)}</p>
              {hint === m.id ? (
                <small>{tex(m.hint)}</small>
              ) : (
                <button onClick={() => setHint(m.id)}>Hint</button>
              )}
            </div>
          );
        })}
      </div>
      <h4 className="sec">Quick quiz</h4>
      {finished ? (
        <div className="quiz">
          <p>
            {"You scored "}
            <b>
              {score}
              {" / "}
              {QUIZ.length}
            </b>
            .
          </p>
          <button onClick={restart}>Try again</button>
        </div>
      ) : (
        <div className="quiz">
          <small>
            {"Question "}
            {q + 1}
            {" of "}
            {QUIZ.length}
            {" · score "}
            {score}
          </small>
          <p>{tex(item.q)}</p>
          {item.a.map((a, i) => (
            <button
              key={a}
              className={
                "answer" +
                (pick != null && i === item.k
                  ? " right"
                  : pick === i
                    ? " wrong"
                    : "")
              }
              onClick={() => choose(i)}
            >
              {tex(a)}
            </button>
          ))}
          {pick != null && (
            <>
              <p className="muted">{tex(item.why)}</p>
              <button className="big" onClick={next}>
                {q + 1 < QUIZ.length ? "Next question" : "Show score"}
              </button>
            </>
          )}
        </div>
      )}
    </>
  );
}

// src/tabs/Functions.jsx
function Functions({ p, blk, setBlk }) {
  const [search, setSearch] = useState(""),
    [open, setOpen] = useState(null);
  const d = derive(p);
  const now = [
    `f = ${p.f.join(", ")} Hz`,
    `fc = ${p.fc.join(", ")} Hz`,
    "sum of three channels",
    p.noiseOn ? `SNR = ${p.snr} dB` : "no noise",
    p.rfOn ? `n = ${p.rfOrder}, B = ${p.rfB} Hz` : "bypassed",
    `fLO = ${d.fLO} Hz`,
    p.ifOn ? `${p.fif} ± ${p.ifW} Hz` : "bypassed",
    `fIF = ${p.fif} Hz, φ = ${p.phase}°`,
    p.lpOn ? `cut-off ${p.lpW} Hz` : "bypassed",
    `listening to CH${p.ch + 1}`,
  ];
  const list = FUNCTIONS.filter((f) =>
    (f.name + f.text + f.math).toLowerCase().includes(search.toLowerCase()),
  );
  return (
    <>
      <h4>Signal path, block by block</h4>
      <table className="tbl">
        <thead>
          <tr>
            <th>#</th>
            <th>block</th>
            <th>equation</th>
            <th>current values</th>
          </tr>
        </thead>
        <tbody>
          {BLOCKS.map((b, i) => (
            <tr
              key={b.id}
              className={blk === i ? "hl" : ""}
              onClick={() => setBlk(i)}
            >
              <td>{i + 1}</td>
              <td>{b.name}</td>
              <td className="math">{tex(b.eq)}</td>
              <td className="mono">{tex(now[i])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="about">{tex(BLOCKS[blk].about)}</p>
      <div className="bar sec">
        <b className="bn">Code reference</b>
        <input
          className="search"
          placeholder="Search functions…"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      {list.map((f) => (
        <div key={f.name} className="fndoc">
          <h4>
            <code>
              {f.name}
              ()
            </code>
          </h4>
          <pre className="formula">{tex(f.math)}</pre>
          <p>{tex(f.text)}</p>
          <button onClick={() => setOpen(open === f.name ? null : f.name)}>
            {open === f.name ? "Hide code" : "Show code"}
          </button>
          {open === f.name && <pre className="code">{f.fn.toString()}</pre>}
        </div>
      ))}
    </>
  );
}

// src/App.jsx
var TABS = [
  ["sig", "Signals"],
  ["image", "Image Lab"],
  ["filt", "Filters"],
  ["map", "Spectrum Map"],
  ["radio", "Radio Dial"],
  ["probe", "Probe"],
  ["phase", "Phase"],
  ["learn", "Missions"],
  ["fn", "Functions"],
];
var stored = {
  get: (k, fallback) => {
    try {
      return JSON.parse(localStorage.getItem(k)) ?? fallback;
    } catch (e) {
      return fallback;
    }
  },
  set: (k, v) => {
    try {
      localStorage.setItem(k, JSON.stringify(v));
    } catch (e) {}
  },
};
function sanitize(raw) {
  const out = { ...DEFAULTS };
  Object.keys(DEFAULTS).forEach((k) => {
    const v = raw && raw[k],
      def = DEFAULTS[k];
    if (Array.isArray(def)) {
      if (
        Array.isArray(v) &&
        v.length === def.length &&
        v.every((x, i) => typeof x === typeof def[i])
      )
        out[k] = v;
    } else if (typeof v === typeof def) out[k] = v;
  });
  return out;
}
var fromHash = () => {
  try {
    if (window.location.hash.length > 2)
      return sanitize(JSON.parse(atob(window.location.hash.slice(1))));
  } catch (e) {}
  return DEFAULTS;
};
function App() {
  const [p, setP] = useState(fromHash);
  const pRef = useRef(p);
  pRef.current = p;
  const history = useRef({ undo: [], redo: [], last: 0 });
  const [tab, setTab] = useState("sig");
  const [blk, setBlk] = useState(6);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(true);
  const [store, setStore] = useState({});
  const [theory, setTheory] = useState(false);
  const [help, setHelp] = useState(false);
  const [palette, setPalette] = useState(false);
  const [tour, setTour] = useState(null);
  const [run, setRun] = useState({ on: false, step: -1, speed: 2 });
  const [flowing, setFlowing] = useState(true);
  const [snaps, setSnaps] = useState([]);
  const [log, setLog] = useState([]);
  const [toast, setToast] = useState("");
  const [listening, setListening] = useState(null);
  const [done, setDone] = useState(() => stored.get("fdm-missions", []));
  const cache = useRef({}),
    runId = useRef(0),
    counter = useRef(0);
  const notify = useCallback((text) => {
    setToast(text);
    clearTimeout(notify.timer);
    notify.timer = setTimeout(() => setToast(""), 2600);
  }, []);
  const record = (prev, next) => {
    const changed = Object.keys(next).filter(
      (k) => JSON.stringify(prev[k]) !== JSON.stringify(next[k]),
    );
    if (!changed.length) return;
    const text =
      changed.length > 4
        ? `${changed.length} settings changed`
        : changed.map((k) => `${k} = ${JSON.stringify(next[k])}`).join(", ");
    const key = changed.join();
    setLog((l) => {
      const entry = {
        id: ++counter.current,
        key,
        text,
        time: new Date().toLocaleTimeString(),
      };
      return l[0] && l[0].key === key
        ? [entry, ...l.slice(1)]
        : [entry, ...l].slice(0, 30);
    });
  };
  const upd = useCallback((patch) => {
    const prev = pRef.current,
      next = typeof patch === "function" ? patch(prev) : { ...prev, ...patch };
    const now = Date.now(),
      h = history.current;
    if (now - h.last > 600) h.undo.push(prev);
    h.last = now;
    h.redo = [];
    pRef.current = next;
    setP(next);
    record(prev, next);
  }, []);
  const travel = (from, to) => {
    const h = history.current;
    if (!h[from].length) return;
    h[to].push(pRef.current);
    const v = h[from].pop();
    h.last = 0;
    pRef.current = v;
    setP(v);
  };
  const undo = () => travel("undo", "redo");
  const redo = () => travel("redo", "undo");
  const reset = () => {
    upd({ ...DEFAULTS });
    setStore({});
    notify("Everything reset");
  };
  const applyPreset = (x) => {
    upd({ ...DEFAULTS, ...x.patch });
    setTab(x.tab);
    notify("Preset: " + x.name);
  };
  useEffect(() => {
    const id = ++runId.current;
    setBusy(true);
    const timer = setTimeout(async () => {
      try {
        const r2 = await runChain(p, cache.current, () => id === runId.current);
        if (id !== runId.current) return;
        setRes(r2);
        setBusy(false);
      } catch (e) {
        if (e !== STALE) {
          console.error(e);
          setBusy(false);
          notify("Computation failed, see console");
        }
      }
    }, 120);
    return () => clearTimeout(timer);
  }, [p, notify]);
  useEffect(() => {
    const timer = setTimeout(() => {
      try {
        window.history.replaceState(null, "", "#" + btoa(JSON.stringify(p)));
      } catch (e) {}
    }, 400);
    return () => clearTimeout(timer);
  }, [p]);
  useEffect(() => {
    if (tab !== "learn" || !res || res.p !== p) return;
    const fresh = MISSIONS.filter(
      (m) => !done.includes(m.id) && m.check(p, res),
    );
    if (fresh.length) {
      const next = [...done, ...fresh.map((m) => m.id)];
      setDone(next);
      stored.set("fdm-missions", next);
      notify("Mission complete: " + fresh.map((m) => m.title).join(", "));
    }
  }, [res, p, tab, done, notify]);
  useEffect(() => {
    if (!run.on) return void 0;
    const timer = setTimeout(
      () => {
        const next = run.step + 1;
        if (next >= BLOCKS.length) {
          setRun((s) => ({ ...s, on: false, step: -1 }));
          notify("Run finished");
          return;
        }
        setRun((s) => ({ ...s, step: next }));
        setBlk(next);
      },
      run.step < 0 ? 100 : run.speed * 1e3,
    );
    return () => clearTimeout(timer);
  }, [run, notify]);
  const toggleRun = () => {
    setTab("sig");
    setFlowing(true);
    setRun((s) => ({ ...s, on: !s.on }));
  };
  const stopRun = () => setRun((s) => ({ ...s, on: false, step: -1 }));
  const stepRun = (delta) => {
    const next = Math.min(
      BLOCKS.length - 1,
      Math.max(0, (run.step < 0 ? blk : run.step) + delta),
    );
    setRun((s) => ({ ...s, on: false, step: next }));
    setBlk(next);
    setTab("sig");
  };
 const playing = useRef(null);
 const listen = (y, name) => {
    if (!res) return;
    // second click on the same speaker button stops the sound
    if (playing.current?.y === y && playing.current?.name === name) {
      stop();
      return;
    }
    if (playSignal(y, res.cfg)) {
      playing.current = { y, name };
      setListening(name);
    } else notify("Audio is not available in this browser");
  };
  const stop = () => {
    stopAudio();
    playing.current = null;
    setListening(null);
  };
  useEffect(() => {
    if (listening === "radio" && res) playSignal(res.out, res.cfg);
  }, [res, listening]);
  useEffect(() => () => stopAudio(), []);
  const goTour = (step) => {
    setTour(step);
    if (step == null) return;
    stopRun();
  };
  useEffect(() => {
    if (tour == null) return;
    const s = TOUR[tour];
    if (s.tab) setTab(s.tab);
    if (s.block != null) setBlk(s.block);
  }, [tour]);
  const save = () => {
    downloadText(
      "fdm-lab.json",
      JSON.stringify(p, null, 1),
      "application/json",
    );
    notify("Settings saved");
  };
  const load = (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    file.text().then((text) => {
      try {
        upd(sanitize(JSON.parse(text)));
        notify("Settings loaded");
      } catch (x) {
        notify("That file is not valid JSON");
      }
    });
  };
  const share = () => {
    const url =
      window.location.href.split("#")[0] + "#" + btoa(JSON.stringify(p));
    if (navigator.clipboard)
      navigator.clipboard.writeText(url).then(
        () => notify("Link copied"),
        () => notify("Copy the address bar to share"),
      );
    else notify("Copy the address bar to share");
  };
  const takeSnapshot = () => {
    if (!res) return;
    const id = (snaps.length ? snaps[snaps.length - 1].id : 0) + 1;
    setSnaps(
      [...snaps, { id, p: res.p, out: res.out, rmse: res.rmse }].slice(-4),
    );
    notify("Snapshot #" + id + " saved");
  };
  const keys = useRef(null);
  keys.current = (e) => {
    const mod = e.ctrlKey || e.metaKey,
      k = e.key.toLowerCase();
    if (mod && k === "k") {
      e.preventDefault();
      setPalette(true);
      return;
    }
    if (e.key === "Escape") {
      setPalette(false);
      setHelp(false);
      setTheory(false);
      setTour(null);
      return;
    }
    if (
      /INPUT|TEXTAREA|SELECT/.test(e.target.tagName) ||
      e.target.getAttribute("role") === "slider"
    )
      return;
    if (mod && k === "z") {
      e.preventDefault();
      undo();
    } else if (mod && k === "y") {
      e.preventDefault();
      redo();
    } else if (mod) return;
    else if (["1", "2", "3"].includes(k)) upd({ ch: +k - 1 });
    else if (k === "r") reset();
    else if (k === "p") toggleRun();
    else if (k === "t") goTour(0);
    else if (k === " " && e.target.tagName !== "BUTTON") {
      e.preventDefault();
      upd({ rfOn: !pRef.current.rfOn });
    } else if (e.key === "ArrowLeft") setBlk((b) => Math.max(0, b - 1));
    else if (e.key === "ArrowRight")
      setBlk((b) => Math.min(BLOCKS.length - 1, b + 1));
  };
  useEffect(() => {
    const fn = (e) => keys.current(e);
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, []);
  const d = useMemo(() => derive(p), [p]);
  const rows = useMemo(() => buildReport(p, res), [p, res]);
  const warnings = useMemo(() => {
    const w = BLOCKS.map(() => null),
      cfg = getConfig(p.fast);
    const Bm = p.f.map((f) => messageBandwidth(f));
    const att = p.rfOn ? rfAttenuation(p, d.fc, d.fImg) : 0,
      io = imageChannel(p, d);
    if (p.noiseOn && p.snr < 5) w[3] = "Very noisy channel";
    if (p.rfOn && d.B < Bm[p.ch]) w[4] = "RF filter narrower than the signal";
    if (
      d.fLObad ||
      Math.max(...p.fc.map((c, i) => c + Bm[i] + d.fLO)) >= cfg.Fs / 2
    )
      w[5] = "LO problem or aliasing";
    if (io >= 0 && att < 30) w[6] = `Image of CH${io + 1} lands in the IF band`;
    if (p.phase > 60) w[7] = "Large phase error";
    return w;
  }, [p, d]);
  const commands = [
    ...TABS.map(([k, l]) => ({ name: "Open " + l, run: () => setTab(k) })),
    ...BLOCKS.map((b, i) => ({
      name: "Inspect block: " + b.name,
      run: () => {
        setBlk(i);
        setTab("sig");
      },
    })),
    ...PRESETS.map((x) => ({
      name: "Preset: " + x.name,
      run: () => applyPreset(x),
    })),
    { name: "Toggle RF filter", run: () => upd({ rfOn: !pRef.current.rfOn }) },
    {
      name: "Toggle noise",
      run: () => upd({ noiseOn: !pRef.current.noiseOn }),
    },
    { name: "Run the signal", run: toggleRun },
    { name: "Start guided tour", run: () => goTour(0) },
    { name: "Take snapshot", run: takeSnapshot },
    { name: "Show theory", run: () => setTheory(true) },
    { name: "Show keyboard shortcuts", run: () => setHelp(true) },
    { name: "Save settings", run: save },
    { name: "Copy share link", run: share },
    { name: "Reset everything", run: reset },
  ];
  const r = res;
  const shared = { p, r, upd, store, setStore };
  return (
    <div className="app">
      <header>
        <h1 data-tour="title">
          {"FDM "}
          <span>{"&"}</span>
          {" Superheterodyne Lab"}
        </h1>
        <div className="runbar" data-tour="run">
          <button
            className={"runbtn" + (run.on ? " on" : "")}
            onClick={toggleRun}
          >
            {run.on ? "❚❚ Pause" : "▶ Run"}
          </button>
          <button onClick={() => stepRun(-1)} title="Previous stage">
            ⏮
          </button>
          <button onClick={() => stepRun(1)} title="Next stage">
            ⏭
          </button>
          <button onClick={stopRun} title="Stop">
            ■
          </button>
          <select
            value={run.speed}
            onChange={(e) => {
              const speed = +e.target.value;
              setRun((s) => ({ ...s, speed }));
            }}
            aria-label="run speed"
          >
            <option value="4">slow</option>
            <option value="2">normal</option>
            <option value="1">fast</option>
          </select>
          <button
            className={flowing ? "on" : ""}
            onClick={() => setFlowing(!flowing)}
            title="Animated data flow"
          >
            ⚡ Flow
          </button>
        </div>
        <div className="hb" data-tour="tools">
          {busy && <i className="spin" title="computing" />}
          {listening && (
            <button className="on" onClick={stop}>
              ■ Sound
            </button>
          )}
          <button className="tourbtn" onClick={() => goTour(0)}>
            🧭 Tour guide
          </button>
          <button onClick={undo} title="Ctrl+Z">
            ⟲ Undo
          </button>
          <button onClick={redo} title="Ctrl+Y">
            ⟳ Redo
          </button>
          <button onClick={takeSnapshot}>📌 Snapshot</button>
          <button onClick={save}>Save</button>
          <label className="fl">
            Load
            <input type="file" accept=".json" onChange={load} />
          </label>
          <button onClick={share}>Share</button>
          <button onClick={() => setTheory(!theory)}>Theory</button>
          <button onClick={() => setPalette(true)} title="Ctrl+K">
            ⌘K
          </button>
          <button onClick={() => setHelp(true)}>?</button>
          <button onClick={reset}>Reset</button>
        </div>
      </header>
      <BlockChain
        p={p}
        selected={blk}
        warnings={warnings}
        runStep={run.step}
        flowing={flowing}
        onSelect={(i) => {
          setBlk(i);
          if (tab !== "fn") setTab("sig");
        }}
        onToggle={(key) => upd({ [key]: !pRef.current[key] })}
      />
      {run.step >= 0 && (
        <div className="narrator">
          <b>
            {"Stage "}
            {run.step + 1}
            {": "}
            {BLOCKS[run.step].name}
          </b>{" "}
          {tex(BLOCKS[run.step].about)}
        </div>
      )}
      <main>
        <Inspector
          p={p}
          upd={upd}
          blk={blk}
          setBlk={setBlk}
          setTab={setTab}
          onPreset={applyPreset}
        />
        <section className="center">
          <div className="tabs" data-tour="tabs">
            {TABS.map(([k, l]) => (
              <button
                key={k}
                className={tab === k ? "on" : ""}
                onClick={() => setTab(k)}
              >
                {l}
              </button>
            ))}
          </div>
          <div className="stage">
            {!r && <div className="empty">Computing the first run…</div>}
            {r && tab === "sig" && (
              <Signals {...shared} blk={blk} listen={listen} snaps={snaps} />
            )}
            {r && tab === "image" && <ImageLab {...shared} />}
            {r && tab === "filt" && <Filters {...shared} />}
            {tab === "map" && <SpectrumMap p={p} upd={upd} />}
            {r && tab === "radio" && (
              <Radio
                {...shared}
                listen={listen}
                stop={stop}
                listening={listening === "radio"}
              />
            )}
            {r && tab === "probe" && <Probe {...shared} listen={listen} />}
            {tab === "phase" && <Phase p={p} upd={upd} />}
            {tab === "learn" && (
              <Learn
                p={p}
                r={r}
                upd={upd}
                done={done}
                resetDone={() => {
                  setDone([]);
                  stored.set("fdm-missions", []);
                }}
              />
            )}
            {tab === "fn" && <Functions p={p} blk={blk} setBlk={setBlk} />}
          </div>
        </section>
        <Results
          p={p}
          r={r}
          rows={rows}
          upd={upd}
          setBlk={(i) => {
            setBlk(i);
            setTab("sig");
          }}
          snaps={snaps}
          takeSnapshot={takeSnapshot}
          removeSnapshot={(id) => setSnaps(snaps.filter((s) => s.id !== id))}
          log={log}
        />
      </main>
      <footer>
        CH
        {p.ch + 1}
        {tex(" · fc ")}
        {d.fc}
        {tex(" Hz · fLO ")}
        {d.fLO}
        {" Hz · image "}
        {num(d.fImg, 0)}
        {" Hz · RMSE "}
        {r ? num(r.rmse, 4) : "…"}
      </footer>
      {theory && <Theory p={p} r={r} close={() => setTheory(false)} />}
      {help && <Help close={() => setHelp(false)} />}
      {palette && (
        <Palette commands={commands} close={() => setPalette(false)} />
      )}
      {tour != null && <Tour step={tour} setStep={goTour} />}
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}

export default App;
