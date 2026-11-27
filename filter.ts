import { constants, deflateSync } from 'node:zlib';
import { filterRowFast } from './png.ts';

export interface PaletteColour {
  r: number;
  g: number;
  b: number;
  a: number;
  word: number;
  count: number;
  firstPos: number;
}

export interface PixelAnalysis {
  opaque: boolean;
  grey: boolean;
  colours: PaletteColour[] | null;
  tRNSKey: number | null;
}

export interface ImageForm {
  label: string;
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  chunkOverhead: number;
}

export function analysePixels(rgba: Uint8Array): PixelAnalysis {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map<number, PaletteColour>();
  let many = false;

  let badTKey = false;
  let transRgb = -1;

  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) {
      opaque = false;
      if (a !== 0) {
        badTKey = true;
      } else if (!badTKey) {
        const rgb = (r << 16) | (g << 8) | b;
        if (transRgb === -1) transRgb = rgb;
        else if (transRgb !== rgb) badTKey = true;
      }
    }
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const w = (r | (g << 8) | (b << 16) | (a << 24)) >>> 0;
      const entry = counts.get(w);
      if (entry === undefined) {
        if (counts.size === 256) {
          many = true;
        } else {
          counts.set(w, { r, g, b, a, word: w, count: 1, firstPos: i });
        }
      } else {
        entry.count++;
      }
    }
  }

  let tRNSKey: number | null = null;
  if (!opaque && !badTKey && transRgb !== -1) {
    let collision = false;
    for (let d = 0; d < rgba.length; d += 4) {
      if (rgba[d + 3] === 255) {
        const rgb = (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
        if (rgb === transRgb) {
          collision = true;
          break;
        }
      }
    }
    if (!collision) {
      tRNSKey = grey ? transRgb & 0xff : transRgb;
    }
  }

  return {
    opaque,
    grey,
    colours: many ? null : [...counts.values()],
    tRNSKey,
  };
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  if (ct === 0) {
    for (let i = 0, d = 0; i < n; i++, d += 4) out[i] = rgba[d];
  } else if (ct === 4) {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    }
  } else {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function buildCooccurrenceOrder(
  rgba: Uint8Array,
  width: number,
  height: number,
  colours: PaletteColour[],
): PaletteColour[] {
  const k = colours.length;
  if (k <= 2) return colours.slice();
  const baseMap = new Map<number, number>();
  for (let i = 0; i < k; i++) baseMap.set(colours[i].word, i);

  const n = width * height;
  const idx = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const w = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
    idx[i] = baseMap.get(w)!;
  }

  const adj = new Int32Array(k * k);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const c = idx[rowOff + x];
      if (x > 0) {
        const l = idx[rowOff + x - 1];
        if (l !== c) {
          adj[c * k + l]++;
          adj[l * k + c]++;
        }
      }
      if (y > 0) {
        const u = idx[rowOff - width + x];
        if (u !== c) {
          adj[c * k + u]++;
          adj[u * k + c]++;
        }
      }
    }
  }

  const chainAndRefine = (indices: number[]): number[] => {
    const m = indices.length;
    if (m <= 2) return indices.slice();
    const used = new Uint8Array(k);
    let bestStart = indices[0];
    for (let i = 1; i < m; i++) {
      if (colours[indices[i]].count > colours[bestStart].count) bestStart = indices[i];
    }
    const order = [bestStart];
    used[bestStart] = 1;
    let cur = bestStart;
    while (order.length < m) {
      let next = -1;
      let bestW = -1;
      for (let i = 0; i < m; i++) {
        const cand = indices[i];
        if (used[cand]) continue;
        const w = adj[cur * k + cand];
        if (w > bestW || (w === bestW && colours[cand].count > colours[next].count)) {
          bestW = w;
          next = cand;
        }
      }
      used[next] = 1;
      order.push(next);
      cur = next;
    }

    if (m >= 4) {
      let improved = true;
      let rounds = 0;
      while (improved && rounds < 12) {
        improved = false;
        rounds++;
        for (let i = 0; i < m - 2; i++) {
          const a = order[i];
          const b = order[i + 1];
          const wab = adj[a * k + b];
          for (let j = i + 2; j < m - 1; j++) {
            const c = order[j];
            const d = order[j + 1];
            const gain = adj[a * k + c] + adj[b * k + d] - wab - adj[c * k + d];
            if (gain > 0) {
              for (let l = i + 1, r = j; l < r; l++, r--) {
                const tmp = order[l];
                order[l] = order[r];
                order[r] = tmp;
              }
              improved = true;
              break;
            }
          }
        }
      }
    }
    return order;
  };

  const transIdx: number[] = [];
  const opaqIdx: number[] = [];
  for (let i = 0; i < k; i++) {
    if (colours[i].a < 255) transIdx.push(i);
    else opaqIdx.push(i);
  }
  transIdx.sort((x, y) => colours[x].a - colours[y].a || colours[y].count - colours[x].count);
  const chained = [...chainAndRefine(transIdx), ...chainAndRefine(opaqIdx)];
  return chained.map((i) => colours[i]);
}

function makePaletteForm(rgba: Uint8Array, entries: PaletteColour[], label: string): ImageForm {
  const index = new Map<number, number>();
  const plte = new Uint8Array(entries.length * 3);
  let transLen = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    index.set(c.word, i);
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transLen = i + 1;
  }
  const trns = transLen === 0 ? null : Uint8Array.from(entries.slice(0, transLen), (c) => c.a);
  const n = rgba.length >>> 2;
  const samples = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const w = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
    samples[i] = index.get(w)!;
  }
  const chunkOverhead = 12 + plte.length + (trns === null ? 0 : 12 + trns.length);
  return { label, colourType: 3, bpp: 1, samples, plte, trns, chunkOverhead };
}

export function buildForms(rgba: Uint8Array, width: number, height: number, info: PixelAnalysis): ImageForm[] {
  const forms: ImageForm[] = [];

  if (info.colours !== null) {
    const cols = info.colours;
    const byCount = cols.slice().sort((x, y) => {
      const ta = x.a === 255 ? 1 : 0;
      const tb = y.a === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.a !== y.a) return x.a - y.a;
      return y.count - x.count || x.word - y.word;
    });
    forms.push(makePaletteForm(rgba, byCount, 'ct3-count'));

    if (!(info.grey && cols.length >= 64)) {
      const byLum = cols.slice().sort((x, y) => {
        const ta = x.a === 255 ? 1 : 0;
        const tb = y.a === 255 ? 1 : 0;
        if (ta !== tb) return ta - tb;
        if (ta === 0 && x.a !== y.a) return x.a - y.a;
        const lx = 299 * x.r + 587 * x.g + 114 * x.b;
        const ly = 299 * y.r + 587 * y.g + 114 * y.b;
        return lx - ly || x.word - y.word;
      });
      const byTsp = buildCooccurrenceOrder(rgba, width, height, cols);

      forms.push(makePaletteForm(rgba, byTsp, 'ct3-tsp'));
      forms.push(makePaletteForm(rgba, byLum, 'ct3-lum'));
    }
  }

  if (info.colours === null || info.grey) {
    let ct: number;
    let trns: Uint8Array | null = null;
    if (info.grey) {
      ct = info.opaque || info.tRNSKey !== null ? 0 : 4;
      if (info.tRNSKey !== null) trns = Uint8Array.of(0, info.tRNSKey);
    } else {
      ct = info.opaque || info.tRNSKey !== null ? 2 : 6;
      if (info.tRNSKey !== null) {
        const k = info.tRNSKey;
        trns = Uint8Array.of(0, (k >>> 16) & 0xff, 0, (k >>> 8) & 0xff, 0, k & 0xff);
      }
    }
    const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
    const chunkOverhead = trns === null ? 0 : 12 + trns.length;
    forms.push({
      label: `ct${ct}`,
      colourType: ct,
      bpp,
      samples: samplesOf(rgba, ct),
      plte: null,
      trns,
      chunkOverhead,
    });
  }

  return forms;
}

function buildNLogN(maxN: number): Float64Array {
  const t = new Float64Array(maxN + 1);
  for (let i = 1; i <= maxN; i++) t[i] = i * Math.log2(i);
  return t;
}

function precomputeRawMatrices(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array[] {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const mats = Array.from({ length: 5 }, () => new Uint8Array(height * rowLen));
  for (let t = 0; t < 5; t++) {
    const dst = mats[t];
    for (let y = 0; y < height; y++) {
      const at = y * rowLen;
      dst[at] = t;
      filterRowFast(
        t,
        samples,
        y * stride,
        y === 0 ? null : samples,
        (y - 1) * stride,
        stride,
        bpp,
        dst,
        at + 1,
      );
    }
  }
  return mats;
}

function assembleFromRowChoices(mats: Uint8Array[], choices: Uint8Array, height: number, rowLen: number): Uint8Array {
  const raw = new Uint8Array(height * rowLen);
  for (let y = 0; y < height; y++) {
    const f = choices[y];
    const at = y * rowLen;
    raw.set(mats[f].subarray(at, at + rowLen), at);
  }
  return raw;
}

function solveFilterViterbi(emit: Float64Array, height: number, switchPenalty: number): Uint8Array {
  const back = new Uint8Array(height * 5);
  let prev = new Float64Array(5);
  let cur = new Float64Array(5);
  for (let f = 0; f < 5; f++) prev[f] = emit[f];

  for (let y = 1; y < height; y++) {
    const base = y * 5;
    let bestP = 0;
    for (let p = 1; p < 5; p++) {
      if (prev[p] < prev[bestP]) bestP = p;
    }
    const switchCost = prev[bestP] + switchPenalty;
    for (let f = 0; f < 5; f++) {
      const stayCost = prev[f];
      if (stayCost <= switchCost) {
        cur[f] = emit[base + f] + stayCost;
        back[base + f] = f;
      } else {
        cur[f] = emit[base + f] + switchCost;
        back[base + f] = bestP;
      }
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  let bestF = 0;
  for (let f = 1; f < 5; f++) {
    if (prev[f] < prev[bestF]) bestF = f;
  }
  const choices = new Uint8Array(height);
  choices[height - 1] = bestF;
  for (let y = height - 1; y > 0; y--) {
    bestF = back[y * 5 + bestF];
    choices[y - 1] = bestF;
  }
  return choices;
}

const STRIP_ZLIB_OPTS = { level: 3, memLevel: 8 };

/**
 * Fast strip-level zlib contextual filter selector with boundary snapping around filter transitions.
 */
function stripBrute(
  mats: Uint8Array[],
  height: number,
  rowLen: number,
  stripRows: number,
  switchPen: number,
  refineBoundaries: boolean,
): Uint8Array {
  const numS = Math.ceil(height / stripRows);
  const stripFilters = new Uint8Array(numS);
  const raw = new Uint8Array(height * rowLen);

  let prevT = -1;
  for (let s = 0; s < numS; s++) {
    const y0 = s * stripRows;
    const y1 = Math.min(height, y0 + stripRows);
    const off0 = y0 * rowLen;
    const off1 = y1 * rowLen;
    const before = raw.subarray(Math.max(0, off0 - 32768), off0);
    let bestT = 0;
    let bestC = Infinity;
    for (let t = 0; t < 5; t++) {
      const len =
        deflateSync(
          mats[t].subarray(off0, off1),
          before.length === 0 ? STRIP_ZLIB_OPTS : { ...STRIP_ZLIB_OPTS, dictionary: before },
        ).length + (prevT !== -1 && t !== prevT ? switchPen : 0);
      if (len < bestC) {
        bestC = len;
        bestT = t;
      }
    }
    stripFilters[s] = bestT;
    raw.set(mats[bestT].subarray(off0, off1), off0);
    prevT = bestT;
  }

  if (!refineBoundaries) return raw;

  const rowChoices = new Uint8Array(height);
  for (let s = 0; s < numS; s++) {
    const y0 = s * stripRows;
    const y1 = Math.min(height, y0 + stripRows);
    rowChoices.fill(stripFilters[s], y0, y1);
  }

  const snapStep = Math.max(3, stripRows >>> 2);
  for (let s = 1; s < numS; s++) {
    const fL = stripFilters[s - 1];
    const fR = stripFilters[s];
    if (fL === fR) continue;
    const boundary = s * stripRows;
    const winStart = Math.max(0, boundary - stripRows);
    const winEnd = Math.min(height, boundary + stripRows);
    const offStart = winStart * rowLen;
    const before = raw.subarray(Math.max(0, offStart - 32768), offStart);

    let bestCut = boundary;
    let bestLen = Infinity;
    const trialBuf = new Uint8Array((winEnd - winStart) * rowLen);
    for (let cut = boundary - snapStep; cut <= boundary + snapStep; cut += snapStep) {
      if (cut <= winStart || cut >= winEnd) continue;
      const cutOff = (cut - winStart) * rowLen;
      trialBuf.set(mats[fL].subarray(offStart, offStart + cutOff), 0);
      trialBuf.set(mats[fR].subarray(offStart + cutOff, winEnd * rowLen), cutOff);
      const len = deflateSync(
        trialBuf,
        before.length === 0 ? STRIP_ZLIB_OPTS : { ...STRIP_ZLIB_OPTS, dictionary: before },
      ).length;
      if (len < bestLen) {
        bestLen = len;
        bestCut = cut;
      }
    }
    if (bestCut !== boundary) {
      if (bestCut < boundary) rowChoices.fill(fR, bestCut, boundary);
      else rowChoices.fill(fL, boundary, bestCut);
      raw.set(mats[fL].subarray(offStart, bestCut * rowLen), offStart);
      raw.set(mats[fR].subarray(bestCut * rowLen, winEnd * rowLen), bestCut * rowLen);
    }
  }

  return assembleFromRowChoices(mats, rowChoices, height, rowLen);
}

/**
 * 2-Pass Global-Histogram Viterbi Filter DP (zero zlib calls, ~25ms).
 * Pass 1 seeds global residual byte probabilities from a coarse candidate;
 * Pass 2 minimizes global cross-entropy + RLE/vertical match discount + switch penalty.
 */
function globalHistogramViterbi(
  mats: Uint8Array[],
  seedRaw: Uint8Array,
  height: number,
  stride: number,
  bpp: number,
  penalties: number[],
): Array<{ name: string; raw: Uint8Array }> {
  const rowLen = stride + 1;
  const freq = new Int32Array(256);
  for (let y = 0; y < height; y++) {
    const off = y * rowLen + 1;
    for (let i = 0; i < stride; i++) freq[seedRaw[off + i]]++;
  }
  const bitCost = new Float64Array(256);
  const logTot = Math.log2(height * stride + 256);
  for (let b = 0; b < 256; b++) bitCost[b] = logTot - Math.log2(freq[b] + 1);

  const emit = new Float64Array(height * 5);
  for (let y = 0; y < height; y++) {
    const off = y * rowLen + 1;
    const prevOff = (y - 1) * rowLen + 1;
    for (let f = 0; f < 5; f++) {
      const m = mats[f];
      let bits = bitCost[f];
      for (let i = 0; i < stride; i++) {
        const v = m[off + i];
        if (i >= 1 && m[off + i - 1] === v) bits += 1.0;
        else if (i >= bpp && m[off + i - bpp] === v) bits += 1.25;
        else if (y > 0 && m[prevOff + i] === v) bits += 1.4;
        else bits += bitCost[v];
      }
      emit[y * 5 + f] = bits;
    }
  }

  return penalties.map((pen) => ({
    name: `ghv${pen}`,
    raw: assembleFromRowChoices(mats, solveFilterViterbi(emit, height, pen), height, rowLen),
  }));
}

function generateVariants(
  mats: Uint8Array[],
  width: number,
  height: number,
  bpp: number,
  mode: 'ct3-primary' | 'ct3-secondary' | 'channels',
): Array<{ name: string; raw: Uint8Array; isStrip: boolean }> {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const out: Array<{ name: string; raw: Uint8Array; isStrip: boolean }> = [];

  for (let f = 0; f < 5; f++) {
    out.push({ name: String(f), raw: mats[f], isStrip: false });
  }

  if (mode !== 'channels') {
    const emitEnt = new Float64Array(height * 5);
    const counts = new Int32Array(256);
    const nLogN = buildNLogN(stride);
    const rowLog = stride * Math.log2(stride);
    for (let y = 0; y < height; y++) {
      const off = y * rowLen + 1;
      for (let f = 0; f < 5; f++) {
        counts.fill(0);
        const m = mats[f];
        for (let i = 0; i < stride; i++) counts[m[off + i]]++;
        let sum = 0;
        for (let b = 0; b < 256; b++) if (counts[b] > 0) sum += nLogN[counts[b]];
        emitEnt[y * 5 + f] = rowLog - sum;
      }
    }
    out.push({ name: 'ent0', raw: assembleFromRowChoices(mats, solveFilterViterbi(emitEnt, height, 0), height, rowLen), isStrip: false });
    const ent96Raw = assembleFromRowChoices(mats, solveFilterViterbi(emitEnt, height, 96), height, rowLen);
    out.push({ name: 'ent96', raw: ent96Raw, isStrip: false });

    if (mode === 'ct3-secondary') return out;

    out.push({ name: 'ent24', raw: assembleFromRowChoices(mats, solveFilterViterbi(emitEnt, height, 24), height, rowLen), isStrip: false });
    out.push({ name: 's24p24', raw: stripBrute(mats, height, rowLen, 24, 24, true), isStrip: true });
    return out;
  }

  const emitSum = new Float64Array(height * 5);
  for (let y = 0; y < height; y++) {
    const off = y * rowLen + 1;
    for (let f = 0; f < 5; f++) {
      const m = mats[f];
      let s = 0;
      for (let i = 0; i < stride; i++) {
        const v = m[off + i];
        s += v < 128 ? v : 256 - v;
      }
      emitSum[y * 5 + f] = s;
    }
  }
  out.push({ name: 'sum0', raw: assembleFromRowChoices(mats, solveFilterViterbi(emitSum, height, 0), height, rowLen), isStrip: false });

  // Fast level-3 strip contextual brute-force (12 rows on <=3MB, 24 rows on >3MB)
  const stripRaw =
    height * stride <= 3000000
      ? stripBrute(mats, height, rowLen, 12, 20, true)
      : stripBrute(mats, height, rowLen, 24, 28, true);
  out.push({ name: height * stride <= 3000000 ? 's12p20' : 's24p28', raw: stripRaw, isStrip: true });

  // 2-Pass Global-Histogram Viterbi Filter DP seeded from stripRaw
  for (const g of globalHistogramViterbi(mats, stripRaw, height, stride, bpp, [48])) {
    out.push({ name: g.name, raw: g.raw, isStrip: false });
  }

  return out;
}

export interface ScreenedCandidate {
  form: ImageForm;
  filterName: string;
  isStrip: boolean;
  raw: Uint8Array;
  bestZlib: Uint8Array;
  bestTotalBytes: number;
}

const FAST_OPTS = { level: 3, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

function rawDigest(raw: Uint8Array): number {
  let h = 2166136261;
  const step = Math.max(1, raw.length >>> 10);
  for (let i = 0; i < raw.length; i += step) {
    h = Math.imul(h ^ raw[i], 16777619);
  }
  return h >>> 0;
}

export function screenCandidates(
  rgba: Uint8Array,
  width: number,
  height: number,
): ScreenedCandidate[] {
  const info = analysePixels(rgba);
  const forms = buildForms(rgba, width, height, info);
  const prePool: Array<{
    form: ImageForm;
    filterName: string;
    isStrip: boolean;
    raw: Uint8Array;
    fastTotal: number;
  }> = [];

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const mats = precomputeRawMatrices(form.samples, width, height, form.bpp);
    let mode: 'ct3-primary' | 'ct3-secondary' | 'channels';
    if (form.colourType === 3) {
      mode = form.label === 'ct3-count' ? 'ct3-primary' : 'ct3-secondary';
    } else {
      mode = 'channels';
    }

    const variants = generateVariants(mats, width, height, form.bpp, mode);
    const seenHash = new Set<number>();
    const formEntries: typeof prePool = [];

    for (let vi = 0; vi < variants.length; vi++) {
      const v = variants[vi];
      const sig = rawDigest(v.raw);
      if (seenHash.has(sig)) continue;
      seenHash.add(sig);

      const z = deflateSync(v.raw, form.colourType === 3 ? SCREEN_OPTS : FAST_OPTS);
      formEntries.push({
        form,
        filterName: v.name,
        isStrip: v.isStrip,
        raw: v.raw.slice(), // detach winning slice from 5-matrix buffer so unused mats GC immediately
        fastTotal: z.length + form.chunkOverhead,
      });
    }

    formEntries.sort((a, b) => a.fastTotal - b.fastTotal);
    let keptStrip = false;
    let keptF0 = false;
    for (let i = 0; i < formEntries.length; i++) {
      const e = formEntries[i];
      if (i < 3 || (e.isStrip && !keptStrip) || (form.bpp === 1 && e.filterName === '0' && !keptF0)) {
        prePool.push(e);
        if (e.isStrip) keptStrip = true;
        if (e.filterName === '0') keptF0 = true;
      }
    }
  }

  prePool.sort((a, b) => a.fastTotal - b.fastTotal);

  const promoted: typeof prePool = [];
  let hasStrip = false;
  let hasCt0F0 = false;
  for (let i = 0; i < prePool.length; i++) {
    const e = prePool[i];
    if (promoted.length < 3 || (e.isStrip && !hasStrip) || (e.form.colourType === 0 && e.filterName === '0' && !hasCt0F0)) {
      promoted.push(e);
      if (e.isStrip) hasStrip = true;
      if (e.form.colourType === 0 && e.filterName === '0') hasCt0F0 = true;
    }
  }

  const pool: ScreenedCandidate[] = [];
  for (let i = 0; i < promoted.length; i++) {
    const e = promoted[i];
    const z = deflateSync(e.raw, SCREEN_OPTS);
    const zb = new Uint8Array(z.buffer, z.byteOffset, z.length);
    pool.push({
      form: e.form,
      filterName: e.filterName,
      isStrip: e.isStrip,
      raw: e.raw,
      bestZlib: zb,
      bestTotalBytes: zb.length + e.form.chunkOverhead,
    });
  }

  pool.sort((a, b) => a.bestTotalBytes - b.bestTotalBytes);
  // Count-ordered palette indices cluster small codes near 0, giving Zopfli +50..120B over scan/tsp ties
  if (pool.length > 1 && pool[0].form.colourType === 3 && pool[0].form.label !== 'ct3-count') {
    const cntIdx = pool.findIndex((c) => c.form.label === 'ct3-count');
    if (cntIdx > 0 && pool[cntIdx].bestTotalBytes <= Math.floor(pool[0].bestTotalBytes * 1.012)) {
      const [cntCand] = pool.splice(cntIdx, 1);
      pool.unshift(cntCand);
    }
  }
  return pool;
}
