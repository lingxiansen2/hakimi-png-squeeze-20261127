import { constants, deflateSync } from 'node:zlib';
import { fastDynamicBlockBits, huffmanLengths, wasmEngine } from './deflate.ts';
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

function buildResidualUpOrder(
  rgba: Uint8Array,
  width: number,
  height: number,
  colours: PaletteColour[],
): PaletteColour[] {
  const byCount = colours.slice().sort((x, y) => {
    const ta = x.a === 255 ? 1 : 0;
    const tb = y.a === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.a !== y.a) return x.a - y.a;
    return y.count - x.count || x.word - y.word;
  });
  const k = byCount.length;
  if (k <= 3) return byCount;

  const baseMap = new Map<number, number>();
  for (let i = 0; i < k; i++) baseMap.set(byCount[i].word, i);
  const n = width * height;
  const idx = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const w = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) >>> 0;
    idx[i] = baseMap.get(w)!;
  }

  const adjV = new Int32Array(k * k);
  for (let y = 1; y < height; y++) {
    const r = y * width;
    for (let x = 0; x < width; x++) {
      const c = idx[r + x];
      const u = idx[r - width + x];
      if (u !== c) {
        adjV[c * k + u]++;
        adjV[u * k + c]++;
      }
    }
  }

  const costLut = new Float64Array(256);
  for (let d = 1; d < 256; d++) costLut[d] = Math.log2(1 + Math.min(d, 256 - d));

  const firstOpaq = byCount.findIndex((c) => c.a === 255);
  const opaqStart = Math.max(0, firstOpaq) + 1;
  const pos = new Int32Array(k);
  const ord = new Int32Array(k);
  for (let i = 0; i < k; i++) {
    pos[i] = i;
    ord[i] = i;
  }
  const nbrs: number[][] = Array.from({ length: k }, () => []);
  for (let u = 0; u < k; u++) {
    for (let v = 0; v < k; v++) {
      if (u !== v && adjV[u * k + v] > 0) nbrs[u].push(v, adjV[u * k + v]);
    }
  }
  for (let pass = 0; pass < 8; pass++) {
    let chg = false;
    for (let a = opaqStart; a < k; a++) {
      for (let b = a + 1; b < k; b++) {
        const ua = ord[a];
        const ub = ord[b];
        let delta = 0;
        const na = nbrs[ua];
        for (let t = 0; t < na.length; t += 2) {
          const v = na[t];
          if (v !== ub) delta += na[t + 1] * (costLut[Math.abs(b - pos[v])] - costLut[Math.abs(a - pos[v])]);
        }
        const nb = nbrs[ub];
        for (let t = 0; t < nb.length; t += 2) {
          const v = nb[t];
          if (v !== ua) delta += nb[t + 1] * (costLut[Math.abs(a - pos[v])] - costLut[Math.abs(b - pos[v])]);
        }
        if (delta < -1e-6) {
          ord[a] = ub;
          ord[b] = ua;
          pos[ua] = b;
          pos[ub] = a;
          chg = true;
        }
      }
    }
    if (!chg) break;
  }
  return Array.from(ord, (i) => byCount[i]);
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

  if (info.colours !== null && !(info.grey && info.colours.length >= 160)) {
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
      if (cols.length < 12) {
        const byLum = cols.slice().sort((x, y) => {
          const ta = x.a === 255 ? 1 : 0;
          const tb = y.a === 255 ? 1 : 0;
          if (ta !== tb) return ta - tb;
          if (ta === 0 && x.a !== y.a) return x.a - y.a;
          const lx = 299 * x.r + 587 * x.g + 114 * x.b;
          const ly = 299 * y.r + 587 * y.g + 114 * y.b;
          return lx - ly || x.word - y.word;
        });
        forms.push(makePaletteForm(rgba, byLum, 'ct3-lum'));
      }
      if (cols.length < 16) {
        const byTsp = buildCooccurrenceOrder(rgba, width, height, cols);
        forms.push(makePaletteForm(rgba, byTsp, 'ct3-tsp'));
      }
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

export function precomputeRawMatrices(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  skipAvg = false,
): Uint8Array[] {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const mats = Array.from({ length: 5 }, (_, t) =>
    skipAvg && t === 3 ? new Uint8Array(0) : new Uint8Array(height * rowLen),
  );
  for (let t = 0; t < 5; t++) {
    if (skipAvg && t === 3) continue;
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
 * Beam-search contextual strip-level zlib filter selector with optional bidirectional
 * coordinate refinement and exact 1-row boundary snapping.
 */
export function viterbiStrip(
  mats: Uint8Array[],
  height: number,
  rowLen: number,
  stripRows: number,
  switchPen: number,
  refineBoundaries: boolean,
  level = 5,
  beam = 2,
  maxSnap = 8,
  bidirRefine = false,
  strategy = constants.Z_DEFAULT_STRATEGY,
  bandFlip = false,
  memLevel = 6,
  allowAvg = false,
): Uint8Array {
  const numS = Math.ceil(height / stripRows);
  const zOpts = { level, memLevel, strategy };
  const dictScratch = new Uint8Array(32768);
  const zOptsDict = { level, memLevel, strategy, dictionary: dictScratch };
  let states: Array<{ f: number; cost: number; filters: Uint8Array }> = [
    { f: -1, cost: 0, filters: new Uint8Array(numS) },
  ];

  // For 1-row strips, test all 5 filters cleanly
  const topFilters: Uint8Array | null = null;

  for (let s = 0; s < numS; s++) {
    const y0 = s * stripRows;
    const y1 = Math.min(height, y0 + stripRows);
    const off0 = y0 * rowLen;
    const off1 = y1 * rowLen;
    const dictStartOff = Math.max(0, off0 - 32768);
    const dictLen = off0 - dictStartOff;
    const psStart = dictLen > 0 ? Math.floor(Math.floor(dictStartOff / rowLen) / stripRows) : s;
    const cands: Array<{ st: (typeof states)[number]; f: number; cost: number }> = [];
    const windowCache = new Map<string, Int32Array>();
    const tf0 = topFilters !== null ? topFilters[s * 3] : 0;
    const tf1 = topFilters !== null ? topFilters[s * 3 + 1] : 0;
    const tf2 = topFilters !== null ? topFilters[s * 3 + 2] : 0;
    for (let si = 0; si < states.length; si++) {
      const st = states[si];
      let winKey = '';
      if (dictLen > 0) {
        for (let ps = psStart; ps < s; ps++) winKey += st.filters[ps];
      }
      let cachedLens = windowCache.get(winKey);
      if (cachedLens === undefined) {
        cachedLens = new Int32Array(5).fill(-1);
        windowCache.set(winKey, cachedLens);
        if (dictLen > 0) {
          for (let ps = psStart; ps < s; ps++) {
            const p0 = Math.max(dictStartOff, ps * stripRows * rowLen);
            const p1 = Math.min(off0, (ps + 1) * stripRows * rowLen);
            dictScratch.set(mats[st.filters[ps]].subarray(p0, p1), p0 - dictStartOff);
          }
          zOptsDict.dictionary = dictScratch.subarray(0, dictLen);
        }
      }
      if (topFilters !== null) {
        const tryList =
          st.f !== -1 && st.f !== tf0 && st.f !== tf1 && st.f !== tf2
            ? [tf0, tf1, tf2, st.f]
            : [tf0, tf1, tf2];
        for (let ti = 0; ti < tryList.length; ti++) {
          const t = tryList[ti];
          let rawLen = cachedLens[t];
          if (rawLen < 0) {
            rawLen = deflateSync(
              mats[t].subarray(off0, off1),
              dictLen === 0 ? zOpts : zOptsDict,
            ).length;
            cachedLens[t] = rawLen;
          }
          cands.push({ st, f: t, cost: st.cost + rawLen + (st.f !== -1 && t !== st.f ? switchPen : 0) });
        }
      } else {
        for (let t = 0; t < 5; t++) {
          if (t === 3 && (mats[3].length === 0 || (!allowAvg && stripRows >= 2))) continue;
          let rawLen = cachedLens[t];
          if (rawLen < 0) {
            rawLen = deflateSync(
              mats[t].subarray(off0, off1),
              dictLen === 0 ? zOpts : zOptsDict,
            ).length;
            cachedLens[t] = rawLen;
          }
          cands.push({ st, f: t, cost: st.cost + rawLen + (st.f !== -1 && t !== st.f ? switchPen : 0) });
        }
      }
    }
    cands.sort((a, b) => a.cost - b.cost);
    const next: typeof states = [];
    const seenF = new Set<number>();
    for (let ci = 0; ci < cands.length; ci++) {
      const c = cands[ci];
      if (seenF.has(c.f)) continue;
      seenF.add(c.f);
      const nf = c.st.filters.slice();
      nf[s] = c.f;
      next.push({ f: c.f, cost: c.cost, filters: nf });
      if (next.length >= beam) break;
    }
    states = next;
  }

  const best = states[0];
  const filters = best.filters.slice();
  const raw = new Uint8Array(height * rowLen);
  for (let s = 0; s < numS; s++) {
    const y0 = s * stripRows;
    const y1 = Math.min(height, y0 + stripRows);
    raw.set(mats[filters[s]].subarray(y0 * rowLen, y1 * rowLen), y0 * rowLen);
  }

  if (bidirRefine && stripRows >= 2) {
    const padRows = Math.min(stripRows, 12);
    for (let s = 0; s < numS; s++) {
      const y0 = s * stripRows;
      const y1 = Math.min(height, y0 + stripRows);
      const w0 = Math.max(0, y0 - padRows);
      const w1 = Math.min(height, y1 + padRows);
      const offW0 = w0 * rowLen;
      const off0 = y0 * rowLen;
      const off1 = y1 * rowLen;
      const offW1 = w1 * rowLen;
      const before = raw.subarray(Math.max(0, offW0 - 32768), offW0);
      const tb = new Uint8Array(offW1 - offW0);
      tb.set(raw.subarray(offW0, off0), 0);
      tb.set(raw.subarray(off1, offW1), off1 - offW0);
      let bf = filters[s];
      let bl = Infinity;
      for (let t = 0; t < 5; t++) {
        if (t === 3 && stripRows >= 2) continue;
        tb.set(mats[t].subarray(off0, off1), off0 - offW0);
        const pen =
          (s > 0 && t !== filters[s - 1] ? switchPen * 0.5 : 0) +
          (s + 1 < numS && t !== filters[s + 1] ? switchPen * 0.5 : 0);
        const l = deflateSync(tb, before.length === 0 ? zOpts : { ...zOpts, dictionary: before }).length + pen;
        if (l < bl) {
          bl = l;
          bf = t;
        }
      }
      if (bf !== filters[s]) {
        filters[s] = bf;
        raw.set(mats[bf].subarray(off0, off1), off0);
      }
    }
  }

  if (bandFlip && stripRows >= 2) {
    let s0 = 0;
    while (s0 < numS) {
      let s1 = s0 + 1;
      while (s1 < numS && filters[s1] === filters[s0]) s1++;
      if (s1 - s0 <= 6) {
        const y0 = s0 * stripRows;
        const y1 = Math.min(height, s1 * stripRows);
        const w0 = Math.max(0, y0 - stripRows);
        const w1 = Math.min(height, y1 + stripRows);
        const offW0 = w0 * rowLen;
        const off0 = y0 * rowLen;
        const off1 = y1 * rowLen;
        const offW1 = w1 * rowLen;
        const before = raw.subarray(Math.max(0, offW0 - 32768), offW0);
        const tb = new Uint8Array(offW1 - offW0);
        tb.set(raw.subarray(offW0, off0), 0);
        tb.set(raw.subarray(off1, offW1), off1 - offW0);
        let bf = filters[s0];
        let bl = Infinity;
        for (let t = 0; t < 5; t++) {
          tb.set(mats[t].subarray(off0, off1), off0 - offW0);
          const pen =
            (s0 > 0 && t !== filters[s0 - 1] ? switchPen : 0) +
            (s1 < numS && t !== filters[s1] ? switchPen : 0);
          const l = deflateSync(tb, before.length === 0 ? zOpts : { ...zOpts, dictionary: before }).length + pen;
          if (l < bl) {
            bl = l;
            bf = t;
          }
        }
        if (bf !== filters[s0]) {
          for (let s = s0; s < s1; s++) filters[s] = bf;
          raw.set(mats[bf].subarray(off0, off1), off0);
        }
      }
      s0 = s1;
    }
  }

  if (!refineBoundaries || stripRows < 2) return raw;

  const rowChoices = new Uint8Array(height);
  for (let s = 0; s < numS; s++) {
    const y0 = s * stripRows;
    const y1 = Math.min(height, y0 + stripRows);
    rowChoices.fill(filters[s], y0, y1);
  }

  const effSnap = Math.min(maxSnap, stripRows >>> 1);
  for (let s = 1; s < numS; s++) {
    const fL = filters[s - 1];
    const fR = filters[s];
    if (fL === fR) continue;
    const boundary = s * stripRows;
    const winStart = Math.max(0, boundary - stripRows);
    const winEnd = Math.min(height, boundary + stripRows);
    const offStart = winStart * rowLen;
    const before = raw.subarray(Math.max(0, offStart - 32768), offStart);

    let bestCut = boundary;
    let bestLen = Infinity;
    const trialBuf = new Uint8Array((winEnd - winStart) * rowLen);
    for (let cut = boundary - effSnap; cut <= boundary + effSnap; cut++) {
      if (cut <= winStart || cut >= winEnd) continue;
      const cutOff = (cut - winStart) * rowLen;
      trialBuf.set(mats[fL].subarray(offStart, offStart + cutOff), 0);
      trialBuf.set(mats[fR].subarray(offStart + cutOff, winEnd * rowLen), cutOff);
      const len = deflateSync(
        trialBuf,
        before.length === 0 ? zOpts : { ...zOpts, dictionary: before },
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

function buildExactUp(
  mat0: Uint8Array,
  samples: Uint8Array,
  height: number,
  stride: number,
  minRun = 1,
): Uint8Array | null {
  const rowLen = stride + 1;
  const out = mat0.slice();
  const isDup = new Uint8Array(height);
  let dupCount = 0;
  for (let y = 1; y < height; y++) {
    const a = y * stride;
    const b = a - stride;
    let same = true;
    let zeros = 0;
    for (let i = 0; i < stride; i++) {
      const v = samples[a + i];
      if (v !== samples[b + i]) {
        same = false;
        break;
      }
      if (v === 0) zeros++;
    }
    // Leave all-zero background rows as filter 0 so 0x00 runs stay contiguous across rows
    if (same && zeros < stride) {
      isDup[y] = 1;
      dupCount++;
    }
  }
  if (dupCount < 4) return null;
  let y = 1;
  while (y < height) {
    if (!isDup[y]) {
      y++;
      continue;
    }
    let y1 = y + 1;
    while (y1 < height && isDup[y1]) y1++;
    if (y1 - y >= minRun) {
      for (let r = y; r < y1; r++) {
        out[r * rowLen] = 2;
        out.fill(0, r * rowLen + 1, (r + 1) * rowLen);
      }
    }
    y = y1;
  }
  return out;
}

/**
 * Refine 4-row sub-strips against their local 16-row context + 32KB dictionary.
 */
function refine4RowContext(
  mats: Uint8Array[],
  baseRaw: Uint8Array,
  height: number,
  rowLen: number,
  level = 5,
): Uint8Array {
  const raw = baseRaw.slice();
  const zOpts = { level, memLevel: 6 };
  for (let y0 = 0; y0 < height; y0 += 4) {
    const y1 = Math.min(height, y0 + 4);
    const off0 = y0 * rowLen;
    const off1 = y1 * rowLen;
    // Skip 4-row slice when all rows already have filter 0 and zero residuals after prev
    let hasNz = false;
    for (let y = y0; y < y1 && !hasNz; y++) {
      const ro = y * rowLen;
      for (let i = 1; i < rowLen; i++) {
        if (raw[ro + i] !== 0) {
          hasNz = true;
          break;
        }
      }
    }
    if (!hasNz) continue;
    const w0 = Math.max(0, y0 - 6);
    const w1 = Math.min(height, y1 + 6);
    const offW0 = w0 * rowLen;
    const offW1 = w1 * rowLen;
    const before = raw.subarray(Math.max(0, offW0 - 32768), offW0);
    const tb = new Uint8Array(offW1 - offW0);
    tb.set(raw.subarray(offW0, off0), 0);
    tb.set(raw.subarray(off1, offW1), off1 - offW0);
    const curF = raw[off0];
    let bestF = curF;
    let bestL = Infinity;
    for (const t of [0, 1, 2, 4]) {
      tb.set(mats[t].subarray(off0, off1), off0 - offW0);
      const l = deflateSync(tb, before.length === 0 ? zOpts : { ...zOpts, dictionary: before }).length;
      if (l < bestL) {
        bestL = l;
        bestF = t;
      }
    }
    if (bestF !== curF) {
      raw.set(mats[bestF].subarray(off0, off1), off0);
    }
  }
  return raw;
}

function applyExactDupUpNz(
  baseRaw: Uint8Array,
  samples: Uint8Array,
  height: number,
  stride: number,
): Uint8Array | null {
  const rowLen = stride + 1;
  let out: Uint8Array | null = null;
  for (let y = 1; y < height; y++) {
    const a = y * stride;
    const b = a - stride;
    let eq = true;
    for (let x = 0; x < stride; x++) {
      if (samples[a + x] !== samples[b + x]) {
        eq = false;
        break;
      }
    }
    if (!eq) continue;
    const off = y * rowLen;
    let hasNz = false;
    for (let x = 1; x < rowLen; x++) {
      if (baseRaw[off + x] !== 0) {
        hasNz = true;
        break;
      }
    }
    if (!hasNz) continue;
    if (out === null) out = baseRaw.slice();
    out[off] = 2;
    out.fill(0, off + 1, off + rowLen);
  }
  return out;
}

const LZ_LEN_EXTRA = Uint8Array.of(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0);
const LZ_DIST_EXTRA = Uint8Array.of(0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13);
const LZ_LEN_BASE = Int32Array.of(3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258);

function computeGlobalLzCosts(raw: Uint8Array, bpp: number, rowLen: number) {
  const probes = [rowLen, rowLen * 2, rowLen * 4];
  const n = Math.min(raw.length, 1500000);
  wasmEngine.lzRowInit(n, probes);
  wasmEngine.lzRowWrite(0, raw.subarray(0, n));
  const res = wasmEngine.lzRowScore(0, 0, n, bpp, probes.length, 16, false);
  const lf = res.litFreqs.slice();
  const df = res.distFreqs.slice();
  for (let i = 0; i < 256; i++) if (lf[i] === 0) lf[i] = 1;
  for (let i = 257; i < 286; i++) if (lf[i] === 0) lf[i] = 1;
  for (let i = 0; i < 30; i++) if (df[i] === 0) df[i] = 1;
  const litLens = huffmanLengths(lf, 286, 15);
  const distLens = huffmanLengths(df, 30, 15);
  const litCostU32 = new Uint32Array(286);
  const distCostU32 = new Uint32Array(30);
  const lenCostU32 = new Uint32Array(259);
  for (let i = 0; i < 286; i++) {
    let b = litLens[i] || 15;
    if (i >= 257) b += LZ_LEN_EXTRA[i - 257];
    litCostU32[i] = b * 256;
  }
  for (let i = 0; i < 30; i++) distCostU32[i] = ((distLens[i] || 15) + LZ_DIST_EXTRA[i]) * 256;
  for (let i = 0; i < 29; i++) {
    const nxt = i === 28 ? 259 : LZ_LEN_BASE[i + 1];
    for (let l = LZ_LEN_BASE[i]; l < nxt; l++) lenCostU32[l] = litCostU32[257 + i];
  }
  return { litCostU32, distCostU32, lenCostU32 };
}

function scoreGlobalLzBits(litF: Int32Array, distF: Int32Array, litC: Uint32Array, distC: Uint32Array): number {
  let s = 0;
  for (let i = 0; i < 286; i++) {
    const f = litF[i];
    if (f > 0) s += f * litC[i];
  }
  for (let i = 0; i < 30; i++) {
    const f = distF[i];
    if (f > 0) s += f * distC[i];
  }
  return s;
}

/**
 * Refine local row bands [step, ctxBefore, ctxAfter, marginBits] using WASM
 * incremental 32KB-window Row-LZ77 + fast Huffman block bit scoring.
 */
export function lzRowRefine(
  mats: Uint8Array[],
  baseRaw: Uint8Array,
  height: number,
  rowLen: number,
  bpp: number,
  passes: Array<[number, number, number, number]>,
  filterList = [0, 1, 2, 4],
  useGlobalCosts = false,
): Uint8Array {
  const fChoice = new Uint8Array(height);
  for (let y = 0; y < height; y++) fChoice[y] = baseRaw[y * rowLen];
  const probes = useGlobalCosts
    ? [rowLen, rowLen * 2, rowLen * 3, rowLen * 4, rowLen * 6, rowLen * 8]
    : [bpp * 2, rowLen - bpp, rowLen, rowLen + bpp, rowLen * 2].filter((d) => d > 4 && d <= 32767);
  const totalBytes = height * rowLen;
  const maxCtxRows = Math.floor(28672 / rowLen);
  const gCosts = useGlobalCosts ? computeGlobalLzCosts(baseRaw, bpp, rowLen) : null;

  for (let pi = 0; pi < passes.length; pi++) {
    const [step, ctxBefore, ctxAfter, marginBits] = passes[pi];
    wasmEngine.lzRowInit(totalBytes, probes);
    if (gCosts !== null) {
      wasmEngine.lzRowSetCosts(gCosts.litCostU32, gCosts.distCostU32, gCosts.lenCostU32);
    }
    for (let y = 0; y < height; y++) {
      wasmEngine.lzRowWrite(y * rowLen, mats[fChoice[y]].subarray(y * rowLen, (y + 1) * rowLen));
    }
    let committedRow = 0;
    const effMargin = gCosts !== null ? marginBits * 256 : marginBits;
    for (let y0 = 0; y0 < height; y0 += step) {
      const y1 = Math.min(height, y0 + step);
      let hasNz = false;
      for (let y = y0; y < y1 && !hasNz; y++) {
        const m = mats[fChoice[y]];
        const ro = y * rowLen;
        for (let i = 1; i < rowLen; i++) {
          if (m[ro + i] !== 0) {
            hasNz = true;
            break;
          }
        }
      }
      if (!hasNz) {
        if (!useGlobalCosts) wasmEngine.lzRowCommit(y0 * rowLen, y1 * rowLen);
        continue;
      }
      const w0 = Math.max(0, y0 - ctxBefore);
      const w1 = Math.min(height, y1 + ctxAfter);
      let basePos = y0 * rowLen;
      if (useGlobalCosts) {
        const baseRow = Math.max(0, w0 - maxCtxRows);
        basePos = baseRow * rowLen;
        if (baseRow > committedRow) {
          wasmEngine.lzRowCommit(committedRow * rowLen, basePos);
          committedRow = baseRow;
        }
      }
      const res0 = wasmEngine.lzRowScore(basePos, w0 * rowLen, w1 * rowLen, bpp, probes.length, 24, useGlobalCosts);
      const origBits = gCosts !== null
        ? scoreGlobalLzBits(res0.litFreqs, res0.distFreqs, gCosts.litCostU32, gCosts.distCostU32)
        : fastDynamicBlockBits(res0.litFreqs, res0.distFreqs);
      let bestBits = origBits;
      let bestF = -1;
      let uniform = true;
      const f0 = fChoice[y0];
      for (let y = y0 + 1; y < y1; y++) {
        if (fChoice[y] !== f0) {
          uniform = false;
          break;
        }
      }
      for (let fi2 = 0; fi2 < filterList.length; fi2++) {
        const f = filterList[fi2];
        if (uniform && f === f0) continue;
        if (useGlobalCosts && y0 === 0 && f >= 2 && f !== 4) continue;
        wasmEngine.lzRowWrite(y0 * rowLen, mats[f].subarray(y0 * rowLen, y1 * rowLen));
        const res = wasmEngine.lzRowScore(basePos, w0 * rowLen, w1 * rowLen, bpp, probes.length, 24, useGlobalCosts);
        const bits = gCosts !== null
          ? scoreGlobalLzBits(res.litFreqs, res.distFreqs, gCosts.litCostU32, gCosts.distCostU32)
          : fastDynamicBlockBits(res.litFreqs, res.distFreqs);
        if (bits < bestBits) {
          bestBits = bits;
          bestF = f;
        }
      }
      if (bestF !== -1 && bestBits + effMargin < origBits) {
        for (let y = y0; y < y1; y++) fChoice[y] = bestF;
        wasmEngine.lzRowWrite(y0 * rowLen, mats[bestF].subarray(y0 * rowLen, y1 * rowLen));
      } else {
        for (let y = y0; y < y1; y++) {
          wasmEngine.lzRowWrite(y * rowLen, mats[fChoice[y]].subarray(y * rowLen, (y + 1) * rowLen));
        }
      }
      wasmEngine.lzRowCommit(y0 * rowLen, y1 * rowLen);
      committedRow = y1;
    }
  }

  const out = new Uint8Array(totalBytes);
  for (let y = 0; y < height; y++) {
    out.set(mats[fChoice[y]].subarray(y * rowLen, (y + 1) * rowLen), y * rowLen);
  }
  return out;
}

function generateVariants(
  mats: Uint8Array[],
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  mode: 'ct3-primary' | 'ct3-secondary' | 'channels',
  baseEstBytes = 0,
): Array<{ name: string; raw: Uint8Array; isStrip: boolean }> {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const out: Array<{ name: string; raw: Uint8Array; isStrip: boolean }> = [];

  if (mode === 'channels' && height * stride > 1200000) {
    out.push({ name: '0', raw: mats[0], isStrip: false });
    out.push({ name: '4', raw: mats[4], isStrip: false });
  } else {
    for (let f = 0; f < 5; f++) {
      out.push({ name: String(f), raw: mats[f], isStrip: false });
    }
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

    const exUp = buildExactUp(mats[0], samples, height, stride, 1);
    if (exUp !== null) {
      out.push({ name: 'exactUp', raw: exUp, isStrip: false });
      const exUp2 = buildExactUp(mats[0], samples, height, stride, 2);
      if (exUp2 !== null) out.push({ name: 'exactUp2', raw: exUp2, isStrip: false });
    } else {
      out.push({ name: 'r4p8', raw: viterbiStrip(mats, height, rowLen, 4, 8, true, 3, 1, 2, false), isStrip: true });
    }
    const vs12 = viterbiStrip(mats, height, rowLen, 12, 16, true, 4, 1, 4, false);
    out.push({ name: 'vs12p16', raw: vs12, isStrip: true });
    if (exUp === null) {
      out.push({
        name: 'vs12p16g',
        raw: lzRowRefine(mats, vs12, height, rowLen, bpp, [[8, 3, 4, 16], [4, 3, 4, 16], [2, 3, 4, 16]], [0, 1, 2, 4], true),
        isStrip: true,
      });
    }
    return out;
  }

  const rawPixels = height * stride;

  // Multi-scale contextual filter selection tuned per image size & density
  if (rawPixels <= 1200000) {
    if (baseEstBytes > 60000) {
      out.push({ name: 'r1p2', raw: viterbiStrip(mats, height, rowLen, 1, 2, false, 4, 1, 0, false), isStrip: true });
      if (baseEstBytes <= 85000) {
        out.push({ name: 'vs3p5F', raw: viterbiStrip(mats, height, rowLen, 3, 5, true, 5, 3, 4, false, constants.Z_FILTERED, false, 5), isStrip: true });
      }
    } else {
      const vs8 = viterbiStrip(mats, height, rowLen, 8, 12, true, 5, 3, 4, false);
      const vs8bi = lzRowRefine(mats, vs8, height, rowLen, bpp, [[8, 3, 4, 16], [4, 3, 4, 16], [2, 3, 4, 16]]);
      out.push({ name: 'vs8p12bi', raw: vs8bi, isStrip: true });
      out.push({
        name: 'vs8p12big',
        raw: lzRowRefine(mats, vs8bi, height, rowLen, bpp, [[2, 3, 4, 8], [1, 3, 4, 8]], [0, 1, 2, 3, 4], true),
        isStrip: true,
      });
    }
  } else if (rawPixels <= 3000000) {
    if (baseEstBytes > 300000) {
      out.push({ name: 'vs12p20', raw: viterbiStrip(mats, height, rowLen, 12, 20, true, 4, 1, 4, false), isStrip: true });
    } else if (baseEstBytes > 120000) {
      if (mats[3].length === 0) {
        const dst3 = new Uint8Array(height * rowLen);
        for (let y = 0; y < height; y++) {
          const at = y * rowLen;
          dst3[at] = 3;
          filterRowFast(3, samples, y * stride, y === 0 ? null : samples, (y - 1) * stride, stride, bpp, dst3, at + 1);
        }
        mats[3] = dst3;
      }
      const vs3 = viterbiStrip(mats, height, rowLen, 3, 5, true, 5, 3, 4, false, constants.Z_FILTERED, false, 5, true);
      out.push({ name: 'vs3p5F', raw: vs3, isStrip: true });
      const vs3Dup = applyExactDupUpNz(vs3, samples, height, stride);
      if (vs3Dup !== null) out.push({ name: 'vs3p5Fd', raw: vs3Dup, isStrip: true });
    } else {
      out.push({ name: 'vs8p12', raw: viterbiStrip(mats, height, rowLen, 8, 12, true, 5, 3, 4, false), isStrip: true });
      out.push({ name: 'vs16p12', raw: viterbiStrip(mats, height, rowLen, 16, 12, true, 6, 3, 4, false), isStrip: true });
    }
  } else {
    if (baseEstBytes > 300000) {
      out.push({ name: 'vs16p24', raw: viterbiStrip(mats, height, rowLen, 16, 24, true, 4, 1, 4, false), isStrip: true });
    } else if (baseEstBytes > 130000) {
      const vs28 = viterbiStrip(mats, height, rowLen, 28, 36, true, 6, 3, 4, false, constants.Z_FILTERED);
      out.push({ name: 'vs28p36b', raw: lzRowRefine(mats, vs28, height, rowLen, bpp, [[16, 3, 4, 24], [8, 3, 4, 24], [4, 3, 4, 24]]), isStrip: true });
    } else {
      const vs8 = viterbiStrip(mats, height, rowLen, 8, 12, true, 5, 3, 4, false);
      out.push({ name: 'vs8p12', raw: vs8, isStrip: true });
      if (baseEstBytes > 45000) {
        let noneRows = 0;
        for (let y = 0; y < height; y++) if (vs8[y * rowLen] === 0) noneRows++;
        if (noneRows * 5 < height * 4) {
          const vs28 = viterbiStrip(mats, height, rowLen, 28, 36, true, 6, 3, 4, false, constants.Z_FILTERED);
          out.push({ name: 'vs28p36b', raw: lzRowRefine(mats, vs28, height, rowLen, bpp, [[16, 3, 4, 24], [8, 3, 4, 24], [4, 3, 4, 24]]), isStrip: true });
        }
      }
    }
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

const FAST_OPTS = { level: 1, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
const SCREEN9_OPTS = { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY };

function rawDigest(raw: Uint8Array, rowLen = 0): number {
  let h = 2166136261;
  const step = Math.max(1, raw.length >>> 10);
  for (let i = 0; i < raw.length; i += step) {
    h = Math.imul(h ^ raw[i], 16777619);
  }
  if (rowLen > 1) {
    for (let i = 0; i < raw.length; i += rowLen) {
      h = Math.imul(h ^ raw[i], 16777619);
    }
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
    screenZlib: Uint8Array | null;
  }> = [];

  for (let fi = 0; fi < forms.length; fi++) {
    const form = forms[fi];
    if (form.colourType === 3 && info.grey && (info.colours?.length ?? 0) >= 128) continue;
    let variants: Array<{ name: string; raw: Uint8Array; isStrip: boolean }>;
    let cachedZ4: Buffer | null = null;
    {
      let mode: 'ct3-primary' | 'ct3-secondary' | 'channels';
      if (form.colourType === 3) {
        mode = form.label === 'ct3-count' ? 'ct3-primary' : 'ct3-secondary';
      } else {
        mode = 'channels';
      }
      const skipAvg = mode === 'channels' && height * width * form.bpp > 1200000;
      const mats = precomputeRawMatrices(form.samples, width, height, form.bpp, skipAvg);
      let baseEst = 0;
      if (mode === 'channels') {
        cachedZ4 = deflateSync(mats[4], FAST_OPTS);
        baseEst = cachedZ4.length;
      }
      variants =
        form.label === 'ct3-lum'
          ? [
              { name: '0', raw: mats[0], isStrip: false },
              { name: '1', raw: mats[1], isStrip: false },
              { name: '2', raw: mats[2], isStrip: false },
              { name: '4', raw: mats[4], isStrip: false },
            ]
          : generateVariants(mats, form.samples, width, height, form.bpp, mode, baseEst);
    }
    const seenHash = new Set<number>();
    const formEntries: typeof prePool = [];

    const rowLen = width * form.bpp + 1;
    for (let vi = 0; vi < variants.length; vi++) {
      const v = variants[vi];
      const sig = rawDigest(v.raw, rowLen);
      if (seenHash.has(sig)) continue;
      seenHash.add(sig);

      const usedScreen = v.isStrip || v.name === 'exactUp' || v.name === 'exactUp2';
      const screen9 = v.name.startsWith('vs16p12') || (v.name === 'vs8p12' && form.bpp === 3);
      const z =
        !usedScreen && v.name === '4' && cachedZ4 !== null
          ? cachedZ4
          : deflateSync(v.raw, screen9 ? SCREEN9_OPTS : usedScreen ? SCREEN_OPTS : FAST_OPTS);
      formEntries.push({
        form,
        filterName: v.name,
        isStrip: v.isStrip,
        raw: v.raw,
        fastTotal: z.length + form.chunkOverhead,
        screenZlib: usedScreen ? new Uint8Array(z.buffer, z.byteOffset, z.length) : null,
      });
    }

    formEntries.sort((a, b) => a.fastTotal - b.fastTotal);

    // Enable ct3-tsp and ct3-resV on denser 16..24 colour palettes (e.g. i005, U:i001)
    if (
      form.colourType === 3 &&
      form.label === 'ct3-count' &&
      !info.grey &&
      info.colours !== null &&
      info.colours.length >= 16 &&
      info.colours.length <= 24 &&
      formEntries[0].fastTotal >= 15500
    ) {
      const ordModes: Array<[string, PaletteColour[]]> = [
        ['ct3-tsp', buildCooccurrenceOrder(rgba, width, height, info.colours)],
        ['ct3-resV', buildResidualUpOrder(rgba, width, height, info.colours)],
      ];
      for (const [ordLabel, ordCols] of ordModes) {
        const ordForm = makePaletteForm(rgba, ordCols, ordLabel);
        const ordRowLen = width + 1;
        const ordMat0 = new Uint8Array(height * ordRowLen);
        for (let y = 0; y < height; y++) {
          ordMat0.set(ordForm.samples.subarray(y * width, (y + 1) * width), y * ordRowLen + 1);
        }
        const ordEx = buildExactUp(ordMat0, ordForm.samples, height, width, 1);
        const ordRaw = ordEx ?? ordMat0;
        let oz = deflateSync(ordRaw, SCREEN_OPTS);
        let ordName = ordEx !== null ? 'exactUp' : '0';
        let bestOrdRaw = ordRaw;
        if (ordEx !== null) {
          const ordEx2 = buildExactUp(ordMat0, ordForm.samples, height, width, 2);
          if (ordEx2 !== null && rawDigest(ordEx2) !== rawDigest(ordEx)) {
            const oz2 = deflateSync(ordEx2, SCREEN_OPTS);
            if (oz2.length < oz.length) {
              oz = oz2;
              ordName = 'exactUp2';
              bestOrdRaw = ordEx2;
            }
          }
        }
        prePool.push({
          form: ordForm,
          filterName: ordName,
          isStrip: false,
          raw: bestOrdRaw,
          fastTotal: oz.length + ordForm.chunkOverhead,
          screenZlib: new Uint8Array(oz.buffer, oz.byteOffset, oz.length),
        });
      }
    }

    let keptStrip = false;
    let keptF0 = false;
    for (let i = 0; i < formEntries.length; i++) {
      const e = formEntries[i];
      if (i < 3 || (e.isStrip && !keptStrip) || (form.bpp === 1 && e.filterName === '0' && !keptF0)) {
        e.raw = e.raw.slice(); // detach winning slice so unused filter matrices GC immediately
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
  const topFast = prePool[0]?.fastTotal ?? 0;
  for (let i = 0; i < prePool.length; i++) {
    const e = prePool[i];
    const closeRunner = i === 1 && e.fastTotal <= topFast + 4;
    if (i === 0 || closeRunner || (e.form.colourType === 0 && e.filterName === '0' && !hasCt0F0 && e.fastTotal <= Math.floor(topFast * 1.004)) || (e.isStrip && !hasStrip && e.fastTotal <= Math.floor(topFast * 1.015))) {
      promoted.push(e);
      if (e.isStrip) hasStrip = true;
      if (e.form.colourType === 0 && e.filterName === '0') hasCt0F0 = true;
    }
  }

  const pool: ScreenedCandidate[] = [];
  for (let i = 0; i < promoted.length; i++) {
    const e = promoted[i];
    const zb =
      e.screenZlib !== null
        ? e.screenZlib
        : (() => {
            const z = deflateSync(e.raw, SCREEN_OPTS);
            return new Uint8Array(z.buffer, z.byteOffset, z.length);
          })();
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
  // Break exact L6 ties on ct3 palette orderings using L9
  if (
    pool.length > 1 &&
    pool[0].form.colourType === 3 &&
    pool[1].form.colourType === 3 &&
    pool[0].bestTotalBytes === pool[1].bestTotalBytes
  ) {
    let tieEnd = 2;
    while (tieEnd < pool.length && pool[tieEnd].form.colourType === 3 && pool[tieEnd].bestTotalBytes === pool[0].bestTotalBytes) {
      tieEnd++;
    }
    let bestIdx = 0;
    let bestL9 = deflateSync(pool[0].raw, SCREEN9_OPTS).length + pool[0].form.chunkOverhead;
    for (let ti = 1; ti < tieEnd; ti++) {
      const l9 = deflateSync(pool[ti].raw, SCREEN9_OPTS).length + pool[ti].form.chunkOverhead;
      if (l9 < bestL9) {
        bestL9 = l9;
        bestIdx = ti;
      }
    }
    if (bestIdx > 0) {
      const [win] = pool.splice(bestIdx, 1);
      pool.unshift(win);
    }
  }
  // Count-ordered palette indices cluster small codes near 0; promote only when very close (<= 0.3%) unless ct3-tsp won
  if (pool.length > 1 && pool[0].form.colourType === 3 && pool[0].form.label !== 'ct3-count' && pool[0].form.label !== 'ct3-tsp' && pool[0].form.label !== 'ct3-resV') {
    const cntIdx = pool.findIndex((c) => c.form.label === 'ct3-count');
    if (cntIdx > 0 && pool[cntIdx].bestTotalBytes <= Math.floor(pool[0].bestTotalBytes * 1.003)) {
      const [cntCand] = pool.splice(cntIdx, 1);
      pool.unshift(cntCand);
    }
  }
  if (pool.length > 1 && pool[0].form.colourType === 0 && pool[0].filterName === '0') {
    const s36Idx = pool.findIndex((c) => c.form.colourType === 0 && (c.filterName === 'vs36p72' || c.filterName.startsWith('vs8p12bi')));
    if (s36Idx > 0 && pool[s36Idx].bestTotalBytes <= Math.floor(pool[0].bestTotalBytes * 1.015)) {
      const [s36Cand] = pool.splice(s36Idx, 1);
      pool[0] = s36Cand;
    }
  }
  return pool;
}
