import { constants, deflateSync } from 'node:zlib';
import { filterRowFast } from './png.ts';

export interface PaletteColour {
  r: number;
  g: number;
  b: number;
  a: number;
  word: number; // little-endian packed (r | g<<8 | b<<16 | a<<24) >>> 0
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

  // Group A < 255 first, then A === 255, each chained greedily by max co-occurrence
  const chainGroup = (indices: number[]): number[] => {
    if (indices.length <= 2) return indices.slice();
    const used = new Uint8Array(k);
    // Start from highest-count node in group
    let bestStart = indices[0];
    for (let i = 1; i < indices.length; i++) {
      if (colours[indices[i]].count > colours[bestStart].count) bestStart = indices[i];
    }
    const order = [bestStart];
    used[bestStart] = 1;
    let cur = bestStart;
    while (order.length < indices.length) {
      let next = -1;
      let bestW = -1;
      for (let i = 0; i < indices.length; i++) {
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
    return order;
  };

  const transIdx: number[] = [];
  const opaqIdx: number[] = [];
  for (let i = 0; i < k; i++) {
    if (colours[i].a < 255) transIdx.push(i);
    else opaqIdx.push(i);
  }
  transIdx.sort((x, y) => colours[x].a - colours[y].a || colours[y].count - colours[x].count);
  const chained = [...chainGroup(transIdx), ...chainGroup(opaqIdx)];
  return chained.map((i) => colours[i]);
}

function makePaletteForm(
  rgba: Uint8Array,
  entries: PaletteColour[],
  label: string,
): ImageForm {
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
    const byLum = cols.slice().sort((x, y) => {
      const ta = x.a === 255 ? 1 : 0;
      const tb = y.a === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.a !== y.a) return x.a - y.a;
      const lx = 299 * x.r + 587 * x.g + 114 * x.b;
      const ly = 299 * y.r + 587 * y.g + 114 * y.b;
      return lx - ly || x.word - y.word;
    });
    const byScan = cols.slice().sort((x, y) => {
      const ta = x.a === 255 ? 1 : 0;
      const tb = y.a === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      return x.firstPos - y.firstPos;
    });
    const byTsp = buildCooccurrenceOrder(rgba, width, height, cols);

    forms.push(makePaletteForm(rgba, byCount, 'ct3-count'));
    forms.push(makePaletteForm(rgba, byLum, 'ct3-lum'));
    forms.push(makePaletteForm(rgba, byTsp, 'ct3-tsp'));
    forms.push(makePaletteForm(rgba, byScan, 'ct3-scan'));

    if (!info.grey) return forms;
  }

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

  return forms;
}

function signedSumRow(row: Uint8Array, off: number, len: number): number {
  let s = 0;
  for (let i = 0; i < len; i++) {
    const v = row[off + i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function buildNLogN(maxN: number): Float64Array {
  const t = new Float64Array(maxN + 1);
  for (let i = 1; i <= maxN; i++) t[i] = i * Math.log2(i);
  return t;
}

function entropyScoreRow(row: Uint8Array, off: number, len: number, counts: Int32Array, nLogN: Float64Array): number {
  counts.fill(0);
  for (let i = 0; i < len; i++) counts[row[off + i]]++;
  let sumCLogC = 0;
  for (let i = 0; i < 256; i++) {
    const c = counts[i];
    if (c > 0) sumCLogC += nLogN[c];
  }
  // H * len = len * log2(len) - sum(c * log2(c)), smaller sum(-c*log2(c)) is better
  return -sumCLogC;
}

function pairsScoreRow(row: Uint8Array, off: number, len: number, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < len; i++) {
    const pair = (row[off + i - 1] << 8) | row[off + i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

/**
 * Fast pure-TS incremental 32 KiB sliding-window LZ77 + bit-cost filter selector.
 * Simulates greedy LZ77 matches against already-committed rows + local byte histogram.
 */
function filterLzCost(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  initFreq: Int32Array | null,
): { raw: Uint8Array; globalFreq: Int32Array } {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);
  const trial = Array.from({ length: 5 }, (_, t) => {
    const r = new Uint8Array(rowLen);
    r[0] = t;
    return r;
  });

  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(32768).fill(-1);
  const freq = new Int32Array(256);
  const litCost = new Float64Array(256);

  if (initFreq !== null) {
    let total = 256;
    for (let i = 0; i < 256; i++) total += initFreq[i];
    const logTotal = Math.log2(total);
    for (let i = 0; i < 256; i++) litCost[i] = logTotal - Math.log2(initFreq[i] + 1);
  } else {
    litCost.fill(8);
  }

  let totalBytes = 0;

  const scoreCandidate = (cand: Uint8Array, at: number): number => {
    let cost = litCost[cand[0]];
    const minPos = Math.max(0, at - 32768);
    let i = 1;
    while (i < rowLen) {
      let bestLen = 0;
      let bestDist = 0;
      // RLE check within row
      if (i > 1 && cand[i] === cand[i - 1]) {
        let rl = 1;
        const maxRl = Math.min(258, rowLen - i);
        while (rl < maxRl && cand[i + rl] === cand[i]) rl++;
        if (rl >= 3) {
          bestLen = rl;
          bestDist = 1;
        }
      }
      if (bestLen < 64 && i + 2 < rowLen && at > 3) {
        const h = ((cand[i] << 10) ^ (cand[i + 1] << 5) ^ cand[i + 2]) & 0xffff;
        let cur = head[h];
        let steps = 0;
        const b0 = cand[i];
        const b1 = cand[i + 1];
        const b2 = cand[i + 2];
        const maxL = Math.min(64, rowLen - i);
        while (cur >= minPos && steps < 6) {
          steps++;
          if (raw[cur] === b0 && raw[cur + 1] === b1 && raw[cur + 2] === b2) {
            let l = 3;
            while (l < maxL && cur + l < at && raw[cur + l] === cand[i + l]) l++;
            if (l > bestLen) {
              bestLen = l;
              bestDist = at + i - cur;
              if (bestLen >= 24) break;
            }
          }
          cur = prev[cur & 32767];
        }
      }
      if (bestLen >= 3) {
        // Estimate match bit cost: length symbol (~5 bits) + dist (~log2(dist) + 2)
        const mCost = 6.5 + (bestDist <= 4 ? 1.5 : 31 - Math.clz32(bestDist - 1) + 1.5);
        let litSum = 0;
        for (let k = 0; k < bestLen; k++) litSum += litCost[cand[i + k]];
        if (mCost < litSum) {
          cost += mCost;
          i += bestLen;
          continue;
        }
      }
      cost += litCost[cand[i]];
      i++;
    }
    return cost;
  };

  for (let y = 0; y < height; y++) {
    const curOff = y * stride;
    const prevOff = (y - 1) * stride;
    const prevArr = y === 0 ? null : samples;
    const at = y * rowLen;

    let bestT = 0;
    let bestC = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowFast(t, samples, curOff, prevArr, prevOff, stride, bpp, trial[t], 1);
      const c = scoreCandidate(trial[t], at);
      if (c < bestC) {
        bestC = c;
        bestT = t;
      }
    }

    const winRow = trial[bestT];
    raw.set(winRow, at);

    // Commit row to hash chain & update histogram periodically
    for (let i = 0; i < rowLen; i++) freq[winRow[i]]++;
    totalBytes += rowLen;
    if (initFreq === null && (y & 7) === 7) {
      const logTot = Math.log2(totalBytes + 256);
      for (let b = 0; b < 256; b++) litCost[b] = logTot - Math.log2(freq[b] + 1);
    }

    const limit = Math.min(rowLen, raw.length - at - 2);
    for (let i = 0; i < limit; i++) {
      const p = at + i;
      if (p > 0 && raw[p - 1] === raw[p] && p + 2 < at + rowLen && raw[p + 1] === raw[p] && raw[p + 2] === raw[p] && (p & 63) !== 0) {
        continue;
      }
      const h = ((raw[p] << 10) ^ (raw[p + 1] << 5) ^ raw[p + 2]) & 0xffff;
      prev[p & 32767] = head[h];
      head[h] = p;
    }
  }

  return { raw, globalFreq: freq };
}

function filterFixedOrHeuristic(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  strategy: number | 'minsum' | 'entropy' | 'pairs',
): Uint8Array {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);

  if (typeof strategy === 'number') {
    for (let y = 0; y < height; y++) {
      const at = y * rowLen;
      raw[at] = strategy;
      filterRowFast(strategy, samples, y * stride, y === 0 ? null : samples, (y - 1) * stride, stride, bpp, raw, at + 1);
    }
    return raw;
  }

  const trial = Array.from({ length: 5 }, (_, t) => {
    const r = new Uint8Array(rowLen);
    r[0] = t;
    return r;
  });
  const counts = new Int32Array(256);
  const nLogN = strategy === 'entropy' ? buildNLogN(stride) : new Float64Array(0);
  const seen = strategy === 'pairs' ? new Uint32Array(65536) : new Uint32Array(0);
  let stamp = 0;

  for (let y = 0; y < height; y++) {
    const curOff = y * stride;
    const prevOff = (y - 1) * stride;
    const prevArr = y === 0 ? null : samples;
    let bestT = 0;
    let bestC = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowFast(t, samples, curOff, prevArr, prevOff, stride, bpp, trial[t], 1);
      let c: number;
      if (strategy === 'minsum') c = signedSumRow(trial[t], 1, stride);
      else if (strategy === 'entropy') c = entropyScoreRow(trial[t], 1, stride, counts, nLogN);
      else c = pairsScoreRow(trial[t], 1, stride, seen, ++stamp);
      if (c < bestC) {
        bestC = c;
        bestT = t;
      }
    }
    raw.set(trial[bestT], y * rowLen);
  }
  return raw;
}

export interface ScreenedCandidate {
  form: ImageForm;
  filterName: string;
  raw: Uint8Array;
  bestZlib: Uint8Array;
  bestTotalBytes: number;
}

const SCREEN_ZLIB_CT3 = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const SCREEN_ZLIB_CH = { level: 5, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

function filterBrute(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
): Uint8Array {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const raw = new Uint8Array(height * rowLen);
  const trial = Array.from({ length: 5 }, (_, t) => {
    const r = new Uint8Array(rowLen);
    r[0] = t;
    return r;
  });
  for (let y = 0; y < height; y++) {
    const curOff = y * stride;
    const prevOff = (y - 1) * stride;
    const prevArr = y === 0 ? null : samples;
    const at = y * rowLen;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    let bestT = 0;
    let bestLen = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowFast(t, samples, curOff, prevArr, prevOff, stride, bpp, trial[t], 1);
      const len = deflateSync(
        trial[t],
        before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before },
      ).length;
      if (len < bestLen) {
        bestLen = len;
        bestT = t;
      }
    }
    raw.set(trial[bestT], at);
  }
  return raw;
}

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
  const pool: ScreenedCandidate[] = [];

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    const strategies: Array<number | 'minsum' | 'entropy' | 'pairs' | 'brute'> =
      form.label === 'ct3-count'
        ? [0]
        : form.label === 'ct3-tsp'
        ? [1, 2, 4, 'minsum', 'entropy']
        : form.label === 'ct3-lum'
        ? ['minsum', 'entropy']
        : form.label === 'ct3-scan'
        ? ['entropy']
        : [0, 1, 2, 4, 'minsum', 'entropy', 'pairs', 'brute'];

    const seenHash = new Set<number>();

    for (let si = 0; si < strategies.length; si++) {
      const st = strategies[si];
      const raw =
        st === 'brute'
          ? filterBrute(form.samples, width, height, form.bpp)
          : filterFixedOrHeuristic(form.samples, width, height, form.bpp, st);
      const fname = String(st);

      const sig = rawDigest(raw);
      if (seenHash.has(sig)) continue;
      seenHash.add(sig);

      const z = deflateSync(raw, form.colourType === 3 ? SCREEN_ZLIB_CT3 : SCREEN_ZLIB_CH);
      const zb = new Uint8Array(z.buffer, z.byteOffset, z.length);
      pool.push({
        form,
        filterName: fname,
        raw,
        bestZlib: zb,
        bestTotalBytes: zb.length + form.chunkOverhead,
      });
    }
  }

  pool.sort((a, b) => a.bestTotalBytes - b.bestTotalBytes);
  return pool;
}
