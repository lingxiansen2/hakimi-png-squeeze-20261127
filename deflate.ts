import { adler32 } from './png.ts';
import { WasmDeflateEngine, CHUNK_CAP, MAX_MATCHES } from './wasm-deflate.ts';

// RFC 1951 Static Tables
const LEN_BASE = Int32Array.of(
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
);
const LEN_EXTRA = Uint8Array.of(
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
);
const DIST_BASE = Int32Array.of(
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
);
const DIST_EXTRA = Uint8Array.of(
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
);
const CL_ORDER = Uint8Array.of(16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15);

const LEN_TO_SYM = new Uint16Array(259);
const LEN_TO_EBITS = new Uint8Array(259);
const LEN_TO_EVAL = new Uint8Array(259);
(() => {
  for (let i = 0; i < 29; i++) {
    const base = LEN_BASE[i];
    const next = i === 28 ? 259 : LEN_BASE[i + 1];
    for (let l = base; l < next; l++) {
      LEN_TO_SYM[l] = 257 + i;
      LEN_TO_EBITS[l] = LEN_EXTRA[i];
      LEN_TO_EVAL[l] = l - base;
    }
  }
})();

const DIST_TO_SYM = new Uint8Array(32769);
const DIST_TO_EBITS = new Uint8Array(32769);
const DIST_TO_EVAL = new Uint16Array(32769);
(() => {
  for (let i = 0; i < 30; i++) {
    const base = DIST_BASE[i];
    const next = i === 29 ? 32769 : DIST_BASE[i + 1];
    for (let d = base; d < next; d++) {
      DIST_TO_SYM[d] = i;
      DIST_TO_EBITS[d] = DIST_EXTRA[i];
      DIST_TO_EVAL[d] = d - base;
    }
  }
})();

const FIXED_LIT_LENS = new Uint8Array(288);
const FIXED_DIST_LENS = new Uint8Array(32);
(() => {
  for (let i = 0; i <= 143; i++) FIXED_LIT_LENS[i] = 8;
  for (let i = 144; i <= 255; i++) FIXED_LIT_LENS[i] = 9;
  for (let i = 256; i <= 279; i++) FIXED_LIT_LENS[i] = 7;
  for (let i = 280; i <= 287; i++) FIXED_LIT_LENS[i] = 8;
  FIXED_DIST_LENS.fill(5);
})();

function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | (code & 1);
    code >>>= 1;
  }
  return r;
}

function buildCanonicalCodes(lengths: Uint8Array, n: number): Uint16Array {
  const blCount = new Int32Array(16);
  let maxBits = 0;
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) {
      blCount[l]++;
      if (l > maxBits) maxBits = l;
    }
  }
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = reverseBits(nextCode[l]++, l);
  }
  return codes;
}

const FIXED_LIT_CODES = buildCanonicalCodes(FIXED_LIT_LENS, 288);
const FIXED_DIST_CODES = buildCanonicalCodes(FIXED_DIST_LENS, 32);

const huffActive = new Int32Array(286);
const huffPkgW = new Float64Array(8192);
const huffPkgSym = new Int32Array(8192);
const huffPkgL = new Int32Array(8192);
const huffPkgR = new Int32Array(8192);
let huffCurA = new Int32Array(600);
let huffNextA = new Int32Array(600);
const huffStack = new Int32Array(1024);
const huffDepth = new Uint8Array(600);

export function huffmanLengths(freqs: Int32Array | Float64Array, n: number, maxBits: number): Uint8Array {
  const lens = new Uint8Array(n);
  huffmanLengthsInto(freqs, n, maxBits, lens);
  return lens;
}

function huffmanLengthsInto(
  freqs: Int32Array | Float64Array,
  n: number,
  maxBits: number,
  lens: Uint8Array,
): void {
  lens.fill(0, 0, n);
  let m = 0;
  for (let i = 0; i < n; i++) {
    if (freqs[i] > 0) huffActive[m++] = i;
  }
  if (m === 0) return;
  if (m === 1) {
    lens[huffActive[0]] = 1;
    return;
  }
  if (m === 2) {
    lens[huffActive[0]] = 1;
    lens[huffActive[1]] = 1;
    return;
  }

  // Insertion sort active[0..m) by (freqs[a], a)
  for (let i = 1; i < m; i++) {
    const s = huffActive[i];
    const w = freqs[s];
    let j = i - 1;
    while (j >= 0) {
      const sj = huffActive[j];
      const wj = freqs[sj];
      if (wj < w || (wj === w && sj < s)) break;
      huffActive[j + 1] = sj;
      j--;
    }
    huffActive[j + 1] = s;
  }

  for (let i = 0; i < m; i++) {
    const s = huffActive[i];
    huffPkgW[i] = freqs[s];
  }

  // O(m) two-queue optimal Huffman fast path; falls back to Package-Merge only if depth > maxBits
  let lp = 0;
  let qp = m;
  const root = 2 * m - 2;
  for (let nid = m; nid <= root; nid++) {
    let a: number;
    if (lp < m && (qp >= nid || huffPkgW[lp] <= huffPkgW[qp])) a = lp++;
    else a = qp++;
    let b: number;
    if (lp < m && (qp >= nid || huffPkgW[lp] <= huffPkgW[qp])) b = lp++;
    else b = qp++;
    huffPkgW[nid] = huffPkgW[a] + huffPkgW[b];
    huffPkgL[nid] = a;
    huffPkgR[nid] = b;
  }
  huffDepth[root] = 0;
  let overLimit = false;
  for (let nid = root; nid >= m; nid--) {
    const d = huffDepth[nid] + 1;
    if (d > maxBits) {
      overLimit = true;
      break;
    }
    huffDepth[huffPkgL[nid]] = d;
    huffDepth[huffPkgR[nid]] = d;
  }
  if (!overLimit) {
    for (let i = 0; i < m; i++) lens[huffActive[i]] = huffDepth[i];
    return;
  }

  for (let i = 0; i < m; i++) {
    huffPkgSym[i] = huffActive[i];
    huffPkgL[i] = -1;
    huffPkgR[i] = -1;
    huffCurA[i] = i;
  }
  let curLen = m;
  let nextNode = m;

  for (let level = 1; level < maxBits; level++) {
    const pkgStart = nextNode;
    for (let i = 0; i + 1 < curLen; i += 2) {
      const a = huffCurA[i];
      const b = huffCurA[i + 1];
      const nid = nextNode++;
      huffPkgW[nid] = huffPkgW[a] + huffPkgW[b];
      huffPkgSym[nid] = -1;
      huffPkgL[nid] = a;
      huffPkgR[nid] = b;
    }
    const pkgEnd = nextNode;
    let il = 0;
    let ip = pkgStart;
    let outLen = 0;
    while (il < m && ip < pkgEnd) {
      if (huffPkgW[il] <= huffPkgW[ip]) huffNextA[outLen++] = il++;
      else huffNextA[outLen++] = ip++;
    }
    while (il < m) huffNextA[outLen++] = il++;
    while (ip < pkgEnd) huffNextA[outLen++] = ip++;
    const tmp = huffCurA;
    huffCurA = huffNextA;
    huffNextA = tmp;
    curLen = outLen;
  }

  const take = 2 * m - 2;
  let sp = 0;
  for (let i = 0; i < take; i++) huffStack[sp++] = huffCurA[i];
  while (sp > 0) {
    const node = huffStack[--sp];
    const sym = huffPkgSym[node];
    if (sym >= 0) lens[sym]++;
    else {
      huffStack[sp++] = huffPkgL[node];
      huffStack[sp++] = huffPkgR[node];
    }
  }
}

class BitWriter {
  buf: Uint8Array;
  bytePos: number;
  bitBuf: number;
  bitCnt: number;

  constructor(initialCap: number) {
    this.buf = new Uint8Array(Math.max(1024, initialCap));
    this.bytePos = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }

  private ensure(extraBytes: number): void {
    if (this.bytePos + extraBytes <= this.buf.length) return;
    let newLen = this.buf.length * 2;
    while (newLen < this.bytePos + extraBytes) newLen *= 2;
    const next = new Uint8Array(newLen);
    next.set(this.buf.subarray(0, this.bytePos));
    this.buf = next;
  }

  writeBits(val: number, nbits: number): void {
    this.bitBuf |= val << this.bitCnt;
    this.bitCnt += nbits;
    if (this.bitCnt >= 8) {
      this.ensure(8);
      while (this.bitCnt >= 8) {
        this.buf[this.bytePos++] = this.bitBuf & 0xff;
        this.bitBuf >>>= 8;
        this.bitCnt -= 8;
      }
    }
  }

  alignByte(): void {
    if (this.bitCnt > 0) {
      this.ensure(1);
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
  }

  writeBytesRaw(src: Uint8Array, start: number, len: number): void {
    this.alignByte();
    this.ensure(len);
    this.buf.set(src.subarray(start, start + len), this.bytePos);
    this.bytePos += len;
  }

  toUint8Array(): Uint8Array {
    this.alignByte();
    return this.buf.slice(0, this.bytePos);
  }
}

function encodeCodeLengthRle(
  allLens: Uint8Array,
  total: number,
  outSyms: Uint8Array,
  outExtra: Uint8Array,
): number {
  let k = 0;
  let i = 0;
  while (i < total) {
    const v = allLens[i];
    let run = 1;
    while (i + run < total && allLens[i + run] === v) run++;
    if (v === 0) {
      if (run < 3) {
        let rem = run;
        while (rem-- > 0) {
          outSyms[k] = 0;
          outExtra[k++] = 0;
        }
      } else {
        let rem = run;
        while (rem >= 11) {
          const take = Math.min(138, rem);
          outSyms[k] = 18;
          outExtra[k++] = take - 11;
          rem -= take;
        }
        if (rem >= 3) {
          outSyms[k] = 17;
          outExtra[k++] = rem - 3;
          rem = 0;
        }
        while (rem-- > 0) {
          outSyms[k] = 0;
          outExtra[k++] = 0;
        }
      }
    } else {
      outSyms[k] = v;
      outExtra[k++] = 0;
      let rem = run - 1;
      while (rem >= 3) {
        const take = Math.min(6, rem);
        outSyms[k] = 16;
        outExtra[k++] = take - 3;
        rem -= take;
      }
      while (rem-- > 0) {
        outSyms[k] = v;
        outExtra[k++] = 0;
      }
    }
    i += run;
  }
  return k;
}

const rleSymsTmp = new Uint8Array(320);
const rleExtraTmp = new Uint8Array(320);
const rleDpSymsTmp = new Uint8Array(320);
const rleDpExtraTmp = new Uint8Array(320);
const clDp = new Int32Array(320);
const clPrev = new Int32Array(320);
const clSymC = new Uint8Array(320);
const clExtC = new Uint8Array(320);
const allLensTmp = new Uint8Array(320);
const clFreqsTmp = new Int32Array(19);

function encodeCodeLengthRleDP(
  allLens: Uint8Array,
  total: number,
  outSyms: Uint8Array,
  outExtra: Uint8Array,
): number {
  let k = encodeCodeLengthRle(allLens, total, outSyms, outExtra);
  clFreqsTmp.fill(0);
  for (let i = 0; i < k; i++) clFreqsTmp[outSyms[i]]++;
  let clLens = huffmanLengths(clFreqsTmp, 19, 7);
  const evalHeader = (syms: Uint8Array, count: number, lens: Uint8Array): number => {
    let hclen = 19;
    while (hclen > 4 && lens[CL_ORDER[hclen - 1]] === 0) hclen--;
    let b = hclen * 3;
    for (let i = 0; i < count; i++) {
      const s = syms[i];
      b += lens[s];
      if (s === 16) b += 2;
      else if (s === 17) b += 3;
      else if (s === 18) b += 7;
    }
    return b;
  };
  let bestHdr = evalHeader(outSyms, k, clLens);

  for (let round = 0; round < 2; round++) {
    clDp.fill(1e9, 0, total + 1);
    clDp[0] = 0;
    for (let p = 0; p < total; p++) {
      const d0 = clDp[p];
      if (d0 >= 1e9) continue;
      const v = allLens[p];
      if (clLens[v] > 0 && d0 + clLens[v] < clDp[p + 1]) {
        clDp[p + 1] = d0 + clLens[v];
        clPrev[p + 1] = p;
        clSymC[p + 1] = v;
        clExtC[p + 1] = 0;
      }
      let run = 1;
      while (p + run < total && allLens[p + run] === v) run++;
      if (v === 0) {
        if (clLens[17] > 0) {
          const c17 = d0 + clLens[17] + 3;
          const m17 = Math.min(10, run);
          for (let r = 3; r <= m17; r++) {
            if (c17 < clDp[p + r]) {
              clDp[p + r] = c17;
              clPrev[p + r] = p;
              clSymC[p + r] = 17;
              clExtC[p + r] = r - 3;
            }
          }
        }
        if (clLens[18] > 0) {
          const c18 = d0 + clLens[18] + 7;
          const m18 = Math.min(138, run);
          for (let r = 11; r <= m18; r++) {
            if (c18 < clDp[p + r]) {
              clDp[p + r] = c18;
              clPrev[p + r] = p;
              clSymC[p + r] = 18;
              clExtC[p + r] = r - 11;
            }
          }
        }
      } else if (p > 0 && allLens[p - 1] === v && clLens[16] > 0) {
        const c16 = d0 + clLens[16] + 2;
        const m16 = Math.min(6, run);
        for (let r = 3; r <= m16; r++) {
          if (c16 < clDp[p + r]) {
            clDp[p + r] = c16;
            clPrev[p + r] = p;
            clSymC[p + r] = 16;
            clExtC[p + r] = r - 3;
          }
        }
      }
    }
    let nk = 0;
    for (let p = total; p > 0; p = clPrev[p]) nk++;
    let idx = nk;
    for (let p = total; p > 0; p = clPrev[p]) {
      idx--;
      rleDpSymsTmp[idx] = clSymC[p];
      rleDpExtraTmp[idx] = clExtC[p];
    }
    clFreqsTmp.fill(0);
    for (let i = 0; i < nk; i++) clFreqsTmp[rleDpSymsTmp[i]]++;
    const nextClLens = huffmanLengths(clFreqsTmp, 19, 7);
    const nextHdr = evalHeader(rleDpSymsTmp, nk, nextClLens);
    if (nextHdr < bestHdr) {
      bestHdr = nextHdr;
      k = nk;
      outSyms.set(rleDpSymsTmp.subarray(0, nk), 0);
      outExtra.set(rleDpExtraTmp.subarray(0, nk), 0);
    }
    clLens = nextClLens;
  }
  return k;
}

function prepareDynamicHeader(
  litLens: Uint8Array,
  distLens: Uint8Array,
  useOptRle = false,
): {
  hlit: number;
  hdist: number;
  hclen: number;
  clLens: Uint8Array;
  clCodes: Uint16Array;
  rleCount: number;
  rleSyms: Uint8Array;
  rleExtra: Uint8Array;
  headerBits: number;
} {
  let hlit = 286;
  while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;

  allLensTmp.set(litLens.subarray(0, hlit), 0);
  allLensTmp.set(distLens.subarray(0, hdist), hlit);
  const rleCount = useOptRle
    ? encodeCodeLengthRleDP(allLensTmp, hlit + hdist, rleSymsTmp, rleExtraTmp)
    : encodeCodeLengthRle(allLensTmp, hlit + hdist, rleSymsTmp, rleExtraTmp);

  clFreqsTmp.fill(0);
  for (let i = 0; i < rleCount; i++) clFreqsTmp[rleSymsTmp[i]]++;
  const clLens = huffmanLengths(clFreqsTmp, 19, 7);
  const clCodes = buildCanonicalCodes(clLens, 19);

  let hclen = 19;
  while (hclen > 4 && clLens[CL_ORDER[hclen - 1]] === 0) hclen--;

  let headerBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (let i = 0; i < rleCount; i++) {
    const s = rleSymsTmp[i];
    headerBits += clLens[s];
    if (s === 16) headerBits += 2;
    else if (s === 17) headerBits += 3;
    else if (s === 18) headerBits += 7;
  }

  return {
    hlit,
    hdist,
    hclen,
    clLens,
    clCodes,
    rleCount,
    rleSyms: rleSymsTmp.slice(0, rleCount),
    rleExtra: rleExtraTmp.slice(0, rleCount),
    headerBits,
  };
}

function measureBlockBits(
  litFreqs: Int32Array,
  distFreqs: Int32Array,
  litLens: Uint8Array,
  distLens: Uint8Array,
  headerBits: number,
): number {
  let bits = headerBits;
  for (let i = 0; i < 286; i++) {
    const f = litFreqs[i];
    if (f > 0) {
      bits += f * litLens[i];
      if (i >= 257 && i < 285) bits += f * LEN_EXTRA[i - 257];
    }
  }
  for (let i = 0; i < 30; i++) {
    const f = distFreqs[i];
    if (f > 0) bits += f * (distLens[i] + DIST_EXTRA[i]);
  }
  return bits;
}

export function measureFixedBlockBits(litFreqs: Int32Array, distFreqs: Int32Array): number {
  let bits = 3;
  for (let i = 0; i < 286; i++) {
    const f = litFreqs[i];
    if (f > 0) {
      bits += f * FIXED_LIT_LENS[i];
      if (i >= 257 && i < 285) bits += f * LEN_EXTRA[i - 257];
    }
  }
  for (let i = 0; i < 30; i++) {
    const f = distFreqs[i];
    if (f > 0) bits += f * (5 + DIST_EXTRA[i]);
  }
  return bits;
}

function optimizeHuffmanForRle(freqs: Int32Array, n: number, tol: number, minRun = 3): Int32Array {
  let lastNonZero = n - 1;
  while (lastNonZero >= 0 && freqs[lastNonZero] === 0) lastNonZero--;
  if (lastNonZero <= 2) return freqs;
  const out = new Int32Array(freqs);
  let i = 0;
  while (i <= lastNonZero) {
    if (out[i] === 0) {
      i++;
      continue;
    }
    const base = out[i];
    let j = i + 1;
    let sum = base;
    while (j <= lastNonZero && out[j] > 0) {
      const avg = sum / (j - i);
      if (Math.abs(out[j] - avg) > Math.max(2, avg * tol)) break;
      sum += out[j];
      j++;
    }
    if (j - i >= minRun) {
      const avg = Math.max(1, Math.round(sum / (j - i)));
      for (let k = i; k < j; k++) out[k] = avg;
    }
    i = j;
  }
  return out;
}

const fastLitLensTmp = new Uint8Array(286);
const fastDistLensTmp = new Uint8Array(30);
const fastClLensTmp = new Uint8Array(19);

function measureHeaderBitsOnly(litLens: Uint8Array, distLens: Uint8Array): number {
  let hlit = 286;
  while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  allLensTmp.set(litLens.subarray(0, hlit), 0);
  allLensTmp.set(distLens.subarray(0, hdist), hlit);
  const rleCount = encodeCodeLengthRle(allLensTmp, hlit + hdist, rleSymsTmp, rleExtraTmp);
  clFreqsTmp.fill(0);
  for (let i = 0; i < rleCount; i++) clFreqsTmp[rleSymsTmp[i]]++;
  huffmanLengthsInto(clFreqsTmp, 19, 7, fastClLensTmp);
  let hclen = 19;
  while (hclen > 4 && fastClLensTmp[CL_ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (let i = 0; i < rleCount; i++) {
    const s = rleSymsTmp[i];
    headerBits += fastClLensTmp[s];
    if (s === 16) headerBits += 2;
    else if (s === 17) headerBits += 3;
    else if (s === 18) headerBits += 7;
  }
  return headerBits;
}

export function fastDynamicBlockBits(litFreqs: Int32Array, distFreqs: Int32Array): number {
  huffmanLengthsInto(litFreqs, 286, 15, fastLitLensTmp);
  huffmanLengthsInto(distFreqs, 30, 15, fastDistLensTmp);
  const headerBits = measureHeaderBitsOnly(fastLitLensTmp, fastDistLensTmp);
  let dyn = headerBits;
  let fix = 3;
  for (let i = 0; i < 286; i++) {
    const f = litFreqs[i];
    if (f > 0) {
      const eb = i >= 257 && i < 285 ? LEN_EXTRA[i - 257] : 0;
      dyn += f * (fastLitLensTmp[i] + eb);
      fix += f * (FIXED_LIT_LENS[i] + eb);
    }
  }
  for (let i = 0; i < 30; i++) {
    const f = distFreqs[i];
    if (f > 0) {
      const eb = DIST_EXTRA[i];
      dyn += f * (fastDistLensTmp[i] + eb);
      fix += f * (5 + eb);
    }
  }
  return dyn < fix ? dyn : fix;
}

function polishDynamicTrees(
  litFreqs: Int32Array,
  distFreqs: Int32Array,
  litLens: Uint8Array,
  distLens: Uint8Array,
  initHdr: ReturnType<typeof prepareDynamicHeader>,
  initBits: number,
): {
  litLens: Uint8Array;
  distLens: Uint8Array;
  hdr: ReturnType<typeof prepareDynamicHeader>;
  dynBits: number;
} {
  let bestLit = new Uint8Array(litLens);
  let bestDist = new Uint8Array(distLens);
  let bestHdr = initHdr;
  let bestBits = initBits;

  const tryCand = (cl: Uint8Array, cd: Uint8Array): boolean => {
    const h = prepareDynamicHeader(cl, cd, false);
    const b = measureBlockBits(litFreqs, distFreqs, cl, cd, h.headerBits);
    if (b < bestBits) {
      bestBits = b;
      bestLit = cl;
      bestDist = cd;
      bestHdr = h;
      return true;
    }
    return false;
  };

  const polishOne = (isLit: boolean) => {
    const freqs = isLit ? litFreqs : distFreqs;
    const n = isLit ? 286 : 30;
    let activeCnt = 0;
    for (let i = 0; i < n; i++) if (freqs[i] > 0) activeCnt++;
    if (activeCnt < 3) return;

    for (let pass = 0; pass < 3; pass++) {
      let improved = false;
      const base = isLit ? bestLit : bestDist;

      // 1) Kraft-invariant symbol length swaps reducing data + CL-RLE header bits
      for (let i = 0; i < n && !improved; i++) {
        if (freqs[i] === 0) continue;
        const li = base[i];
        const iInRun = (i > 0 && base[i - 1] === li) || (i + 1 < n && base[i + 1] === li);
        for (let j = i + 1; j < n; j++) {
          if (freqs[j] === 0) continue;
          const lj = base[j];
          if (li === lj || Math.abs(li - lj) > 2) continue;
          const dataDelta = (freqs[i] - freqs[j]) * (lj - li);
          if (dataDelta > 12) continue;
          const joinsRun =
            (i > 0 && base[i - 1] === lj) ||
            (i + 1 < n && base[i + 1] === lj) ||
            (j > 0 && base[j - 1] === li) ||
            (j + 1 < n && base[j + 1] === li);
          if (dataDelta >= 0 && !joinsRun && iInRun) continue;
          const cand = new Uint8Array(base);
          cand[i] = lj;
          cand[j] = li;
          if (tryCand(isLit ? cand : bestLit, isLit ? bestDist : cand)) {
            improved = true;
            break;
          }
        }
      }
      if (improved) continue;

      const byLen: number[][] = Array.from({ length: 16 }, () => []);
      for (let i = 0; i < n; i++) {
        if (freqs[i] > 0 && base[i] >= 1 && base[i] <= 15) byLen[base[i]].push(i);
      }

      // 2) Run-joining 1-down (L -> L+1) + 2-up (L+2 -> L+1), exact zero Kraft delta
      for (let i = 0; i < n && !improved; i++) {
        if (freqs[i] === 0) continue;
        const li = base[i];
        if (li >= 14) continue;
        const wantUp =
          (i > 0 && base[i - 1] === li + 1) ||
          (i + 1 < n && base[i + 1] === li + 1);
        if (!wantUp) continue;
        const bucket = byLen[li + 2];
        if (bucket.length < 2) continue;
        let b1 = -1;
        let b2 = -1;
        for (let k = 0; k < bucket.length; k++) {
          const sym = bucket[k];
          if (b1 === -1 || freqs[sym] > freqs[b1]) {
            b2 = b1;
            b1 = sym;
          } else if (b2 === -1 || freqs[sym] > freqs[b2]) {
            b2 = sym;
          }
        }
        if (b1 !== -1 && b2 !== -1 && freqs[i] - freqs[b1] - freqs[b2] <= 20) {
          const cand = new Uint8Array(base);
          cand[i] = li + 1;
          cand[b1] = li + 1;
          cand[b2] = li + 1;
          if (tryCand(isLit ? cand : bestLit, isLit ? bestDist : cand)) improved = true;
        }
      }
      if (improved) continue;

      // 3) Run-joining 1-up (L -> L-1) + 2-down (L -> L+1), exact zero Kraft delta
      for (let i = 0; i < n && !improved; i++) {
        if (freqs[i] === 0) continue;
        const li = base[i];
        if (li <= 1 || li >= 15) continue;
        const wantDown =
          (i > 0 && base[i - 1] === li - 1) ||
          (i + 1 < n && base[i + 1] === li - 1);
        if (!wantDown) continue;
        const bucket = byLen[li];
        if (bucket.length < 3) continue;
        let c1 = -1;
        let c2 = -1;
        for (let k = 0; k < bucket.length; k++) {
          const sym = bucket[k];
          if (sym === i) continue;
          if (c1 === -1 || freqs[sym] < freqs[c1]) {
            c2 = c1;
            c1 = sym;
          } else if (c2 === -1 || freqs[sym] < freqs[c2]) {
            c2 = sym;
          }
        }
        if (c1 !== -1 && c2 !== -1 && freqs[c1] + freqs[c2] - freqs[i] <= 20) {
          const cand = new Uint8Array(base);
          cand[i] = li - 1;
          cand[c1] = li + 1;
          cand[c2] = li + 1;
          if (tryCand(isLit ? cand : bestLit, isLit ? bestDist : cand)) improved = true;
        }
      }
      if (!improved) break;
    }
  };

  polishOne(true);
  polishOne(false);
  const dpHdr = prepareDynamicHeader(bestLit, bestDist, true);
  const dpBits = measureBlockBits(litFreqs, distFreqs, bestLit, bestDist, dpHdr.headerBits);
  if (dpBits <= bestBits) {
    bestHdr = dpHdr;
    bestBits = dpBits;
  }
  return { litLens: bestLit, distLens: bestDist, hdr: bestHdr, dynBits: bestBits };
}

export function selectBestDynamicTrees(
  litFreqs: Int32Array,
  distFreqs: Int32Array,
  exhaustive = true,
): {
  litLens: Uint8Array;
  distLens: Uint8Array;
  hdr: ReturnType<typeof prepareDynamicHeader>;
  dynBits: number;
} {
  let bestLitLens = huffmanLengths(litFreqs, 286, 15);
  let bestDistLens = huffmanLengths(distFreqs, 30, 15);
  let bestHdr = prepareDynamicHeader(bestLitLens, bestDistLens, exhaustive);
  let bestBits = measureBlockBits(litFreqs, distFreqs, bestLitLens, bestDistLens, bestHdr.headerBits);

  const tols = exhaustive ? [0.01, 0.02, 0.04, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35] : [0.01, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25];
  const minRuns = exhaustive ? [3, 2] : [3];
  for (let ti = 0; ti < tols.length; ti++) {
    const tol = tols[ti];
    for (let mi = 0; mi < minRuns.length; mi++) {
      const mr = minRuns[mi];
      const smL = optimizeHuffmanForRle(litFreqs, 286, tol, mr);
      const smD = optimizeHuffmanForRle(distFreqs, 30, tol, mr);
      const ll = huffmanLengths(smL, 286, 15);
      const dl = huffmanLengths(smD, 30, 15);
      const h = prepareDynamicHeader(ll, dl, exhaustive);
      const b = measureBlockBits(litFreqs, distFreqs, ll, dl, h.headerBits);
      if (b < bestBits) {
        bestBits = b;
        bestLitLens = ll;
        bestDistLens = dl;
        bestHdr = h;
      }
    }
  }

  if (exhaustive) {
    return polishDynamicTrees(litFreqs, distFreqs, bestLitLens, bestDistLens, bestHdr, bestBits);
  }
  return { litLens: bestLitLens, distLens: bestDistLens, hdr: bestHdr, dynBits: bestBits };
}

function writeBlock(
  bw: BitWriter,
  isFinal: boolean,
  raw: Uint8Array,
  bStart: number,
  bEnd: number,
  syms: Uint16Array,
  dists: Uint16Array,
  count: number,
  litFreqs: Int32Array,
  distFreqs: Int32Array,
): void {
  const { litLens, distLens, hdr, dynBits } = selectBestDynamicTrees(litFreqs, distFreqs);
  const fixBits = measureFixedBlockBits(litFreqs, distFreqs);
  const rawLen = bEnd - bStart;
  const storedBlocks = Math.max(1, Math.ceil(rawLen / 65535));
  const alignWaste = (8 - ((bw.bitCnt + 3) & 7)) & 7;
  const storedBits = 3 + alignWaste + storedBlocks * 32 + rawLen * 8;

  if (storedBits <= dynBits && storedBits <= fixBits && rawLen <= 65535) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(0, 2);
    bw.alignByte();
    bw.writeBits(rawLen & 0xffff, 16);
    bw.writeBits((~rawLen) & 0xffff, 16);
    bw.writeBytesRaw(raw, bStart, rawLen);
    return;
  }

  if (fixBits <= dynBits) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2);
    for (let i = 0; i < count; i++) {
      const s = syms[i];
      const d = dists[i];
      if (d === 0) {
        bw.writeBits(FIXED_LIT_CODES[s], FIXED_LIT_LENS[s]);
      } else {
        const lsym = LEN_TO_SYM[s];
        bw.writeBits(FIXED_LIT_CODES[lsym], FIXED_LIT_LENS[lsym]);
        const eb = LEN_TO_EBITS[s];
        if (eb > 0) bw.writeBits(LEN_TO_EVAL[s], eb);
        const dsym = DIST_TO_SYM[d];
        bw.writeBits(FIXED_DIST_CODES[dsym], 5);
        const deb = DIST_TO_EBITS[d];
        if (deb > 0) bw.writeBits(DIST_TO_EVAL[d], deb);
      }
    }
    bw.writeBits(FIXED_LIT_CODES[256], FIXED_LIT_LENS[256]);
    return;
  }

  const litCodes = buildCanonicalCodes(litLens, hdr.hlit);
  const distCodes = buildCanonicalCodes(distLens, hdr.hdist);
  bw.writeBits(isFinal ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(hdr.hlit - 257, 5);
  bw.writeBits(hdr.hdist - 1, 5);
  bw.writeBits(hdr.hclen - 4, 4);
  for (let i = 0; i < hdr.hclen; i++) {
    bw.writeBits(hdr.clLens[CL_ORDER[i]], 3);
  }
  for (let i = 0; i < hdr.rleCount; i++) {
    const s = hdr.rleSyms[i];
    bw.writeBits(hdr.clCodes[s], hdr.clLens[s]);
    if (s === 16) bw.writeBits(hdr.rleExtra[i], 2);
    else if (s === 17) bw.writeBits(hdr.rleExtra[i], 3);
    else if (s === 18) bw.writeBits(hdr.rleExtra[i], 7);
  }
  for (let i = 0; i < count; i++) {
    const s = syms[i];
    const d = dists[i];
    if (d === 0) {
      bw.writeBits(litCodes[s], litLens[s]);
    } else {
      const lsym = LEN_TO_SYM[s];
      bw.writeBits(litCodes[lsym], litLens[lsym]);
      const eb = LEN_TO_EBITS[s];
      if (eb > 0) bw.writeBits(LEN_TO_EVAL[s], eb);
      const dsym = DIST_TO_SYM[d];
      bw.writeBits(distCodes[dsym], distLens[dsym]);
      const deb = DIST_TO_EBITS[d];
      if (deb > 0) bw.writeBits(DIST_TO_EVAL[d], deb);
    }
  }
  bw.writeBits(litCodes[256], litLens[256]);
}

let rle1Scratch = new Uint16Array(0);
let rleBppScratch = new Uint16Array(0);

function computeRle(raw: Uint8Array): Uint16Array {
  const n = raw.length;
  if (rle1Scratch.length < n) rle1Scratch = new Uint16Array(n);
  const rle = rle1Scratch.subarray(0, n);
  if (n === 0) return rle;
  rle[n - 1] = 1;
  for (let i = n - 2; i >= 0; i--) {
    if (raw[i] === raw[i + 1]) {
      const v = rle[i + 1] + 1;
      rle[i] = v > 32768 ? 32768 : v;
    } else {
      rle[i] = 1;
    }
  }
  return rle;
}

function computeStepRle(raw: Uint8Array, step: number): Uint16Array {
  const n = raw.length;
  if (rleBppScratch.length < n) rleBppScratch = new Uint16Array(n);
  const rle = rleBppScratch.subarray(0, n);
  if (n <= step) {
    rle.fill(0);
    return rle;
  }
  rle.fill(0, n - step, n);
  let run = 0;
  for (let i = n - 1 - step; i >= 0; i--) {
    if (raw[i] === raw[i + step]) {
      run = run < 258 ? run + 1 : 258;
      rle[i] = run;
    } else {
      run = 0;
      rle[i] = 0;
    }
  }
  return rle;
}

// Module-level buffers for lazy pre-splitting & WASM Zopfli engine
const BUCKET_LENS = Uint16Array.of(
  10, 12, 14, 16, 20, 26, 34, 44, 58, 76, 102, 134, 178, 226, 257, 258,
);
export const wasmEngine = new WasmDeflateEngine(LEN_TO_SYM, LEN_TO_EBITS, DIST_TO_SYM, DIST_TO_EBITS, BUCKET_LENS);

const lzHead = new Int32Array(1 << 17);
const lzPrev = new Int32Array(32768);
const chunkTmpSyms = new Uint16Array(CHUNK_CAP);
const chunkTmpDists = new Uint16Array(CHUNK_CAP);

let lazySymsBuf = new Uint16Array(0);
let lazyDistsBuf = new Uint16Array(0);
let lazyBytePosBuf = new Int32Array(0);

/**
 * Fast initial lazy LZ77 parse over the full stream for initial block splitting.
 * Uses Math.imul 16-bit hash and RLE/period shortcuts (~25ms on 3.7MB).
 */
function fastLazyParse(
  raw: Uint8Array,
  rle: Uint16Array,
  rleBpp: Uint16Array | null,
  bpp: number,
  maxChain: number,
): { syms: Uint16Array; dists: Uint16Array; bytePos: Int32Array; count: number } {
  const n = raw.length;
  if (lazySymsBuf.length < n) {
    lazySymsBuf = new Uint16Array(n);
    lazyDistsBuf = new Uint16Array(n);
    lazyBytePosBuf = new Int32Array(n + 1);
  }
  const syms = lazySymsBuf;
  const dists = lazyDistsBuf;
  const bytePos = lazyBytePosBuf;
  lzHead.fill(-1);
  lzPrev.fill(-1);

  const insertHash = (p: number): void => {
    if (p + 2 >= n) return;
    if (p > 0 && raw[p - 1] === raw[p] && rle[p] >= 258 && (p & 127) !== 0) return;
    if (rleBpp !== null && p >= bpp && rleBpp[p - bpp] >= 258 && (p & 127) !== 0) return;
    const h = Math.imul((raw[p] << 14) ^ (raw[p + 1] << 7) ^ raw[p + 2], 2654435761) >>> 15;
    lzPrev[p & 32767] = lzHead[h];
    lzHead[h] = p;
  };

  let count = 0;
  let i = 0;
  let prevLen = 0;
  let prevDist = 0;

  while (i < n) {
    let bestLen = 0;
    let bestDist = 0;
    const maxLen = Math.min(258, n - i);

    if (maxLen >= 3) {
      const rl = rle[i];
      const bppMatch = rleBpp !== null && i >= bpp ? Math.min(maxLen, rleBpp[i - bpp]) : 0;
      if (rl >= maxLen && i > 0 && raw[i - 1] === raw[i]) {
        bestLen = maxLen;
        bestDist = 1;
      } else if (bppMatch >= maxLen) {
        bestLen = maxLen;
        bestDist = bpp;
      } else {
        if (rl >= 3 && i > 0 && raw[i - 1] === raw[i]) {
          bestLen = Math.min(rl, maxLen);
          bestDist = 1;
        }
        if (bppMatch > bestLen && bppMatch >= 3) {
          bestLen = bppMatch;
          bestDist = bpp;
        }
        const h = Math.imul((raw[i] << 14) ^ (raw[i + 1] << 7) ^ raw[i + 2], 2654435761) >>> 15;
        let cur = lzHead[h];
        const minPos = Math.max(0, i - 32767);
        let steps = 0;
        const b0 = raw[i];
        const b1 = raw[i + 1];
        const b2 = raw[i + 2];
        while (cur >= minPos && steps < maxChain) {
          steps++;
          if (raw[cur + bestLen] === raw[i + bestLen] && raw[cur] === b0 && raw[cur + 1] === b1 && raw[cur + 2] === b2) {
            let l = 3;
            while (l < maxLen && raw[cur + l] === raw[i + l]) l++;
            if (l > bestLen) {
              bestLen = l;
              bestDist = i - cur;
              if (bestLen === maxLen) break;
            }
          }
          cur = lzPrev[cur & 32767];
        }
      }
      insertHash(i);
    }

    if (prevLen >= 3) {
      if (bestLen > prevLen + 1 || (bestLen === prevLen + 1 && bestDist < prevDist)) {
        bytePos[count] = i - 1;
        syms[count] = raw[i - 1];
        dists[count++] = 0;
        prevLen = bestLen;
        prevDist = bestDist;
        i++;
      } else {
        bytePos[count] = i - 1;
        syms[count] = prevLen;
        dists[count++] = prevDist;
        const end = Math.min(n - 2, i - 1 + prevLen);
        for (let k = i + 1; k < end; k++) insertHash(k);
        i = i - 1 + prevLen;
        prevLen = 0;
        prevDist = 0;
      }
    } else if (bestLen >= 3) {
      if (bestLen === 258 && bestDist <= 4) {
        bytePos[count] = i;
        syms[count] = 258;
        dists[count++] = bestDist;
        const nextI = i + 258;
        for (let k = Math.max(i + 1, nextI - 3); k < Math.min(n - 2, nextI); k++) insertHash(k);
        i = nextI;
      } else {
        prevLen = bestLen;
        prevDist = bestDist;
        i++;
      }
    } else {
      bytePos[count] = i;
      syms[count] = raw[i];
      dists[count++] = 0;
      i++;
    }
  }
  if (prevLen >= 3) {
    bytePos[count] = i - 1;
    syms[count] = prevLen;
    dists[count++] = prevDist;
  }
  bytePos[count] = n;
  return { syms, dists, bytePos, count };
}

const tmpLitF = new Int32Array(286);
const tmpDistF = new Int32Array(30);

function exactSymbolRangeBits(
  syms: Uint16Array,
  dists: Uint16Array,
  start: number,
  end: number,
): number {
  tmpLitF.fill(0);
  tmpDistF.fill(0);
  tmpLitF[256] = 1;
  for (let i = start; i < end; i++) {
    const s = syms[i];
    const d = dists[i];
    if (d === 0) tmpLitF[s]++;
    else {
      tmpLitF[LEN_TO_SYM[s]]++;
      tmpDistF[DIST_TO_SYM[d]]++;
    }
  }
  const litLens = huffmanLengths(tmpLitF, 286, 15);
  const distLens = huffmanLengths(tmpDistF, 30, 15);
  const hdr = prepareDynamicHeader(litLens, distLens);
  const dyn = measureBlockBits(tmpLitF, tmpDistF, litLens, distLens, hdr.headerBits);
  const fix = measureFixedBlockBits(tmpLitF, tmpDistF);
  return dyn < fix ? dyn : fix;
}

function bitsFromFreqs(litF: Int32Array, distF: Int32Array): number {
  return fastDynamicBlockBits(litF, distF);
}

function findBlockSplitsBottomUp(
  syms: Uint16Array,
  dists: Uint16Array,
  count: number,
  maxBlocks: number,
  extraProbes: number[] | null,
  targetSegs = 48,
): number[] {
  if (count < 512) return [0, count];
  const segs: number[] = [0];
  const minSeg = 256;
  const step = Math.max(512, Math.floor(count / targetSegs));
  const rawPts: number[] = [];
  for (let p = step; p < count - minSeg; p += step) rawPts.push(p);
  if (extraProbes !== null && extraProbes.length > 0) {
    for (let i = 0; i < extraProbes.length; i++) rawPts.push(extraProbes[i]);
  }
  rawPts.sort((a, b) => a - b);
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (p - segs[segs.length - 1] >= minSeg && count - p >= minSeg) {
      segs.push(p);
    }
  }
  segs.push(count);
  if (segs.length <= 2) return segs;

  const m = segs.length - 1;
  const segLits: Int32Array[] = [];
  const segDists: Int32Array[] = [];
  const activeCost: number[] = [];

  for (let i = 0; i < m; i++) {
    const lf = new Int32Array(286);
    const df = new Int32Array(30);
    const l = segs[i];
    const r = segs[i + 1];
    for (let k = l; k < r; k++) {
      const s = syms[k];
      const d = dists[k];
      if (d === 0) lf[s]++;
      else {
        lf[LEN_TO_SYM[s]]++;
        df[DIST_TO_SYM[d]]++;
      }
    }
    segLits.push(lf);
    segDists.push(df);
    tmpLitF.set(lf);
    tmpLitF[256] = 1;
    activeCost.push(bitsFromFreqs(tmpLitF, df));
  }

  const pairBits = (i: number): number => {
    const lf0 = segLits[i];
    const lf1 = segLits[i + 1];
    const df0 = segDists[i];
    const df1 = segDists[i + 1];
    for (let j = 0; j < 286; j++) tmpLitF[j] = lf0[j] + lf1[j];
    tmpLitF[256] = 1;
    for (let j = 0; j < 30; j++) tmpDistF[j] = df0[j] + df1[j];
    return bitsFromFreqs(tmpLitF, tmpDistF);
  };

  const activeDelta: number[] = [];
  for (let i = 0; i < m - 1; i++) {
    activeDelta.push(pairBits(i) - (activeCost[i] + activeCost[i + 1]));
  }

  let curM = m;
  while (curM > 1) {
    let bestI = 0;
    let bestD = activeDelta[0];
    for (let i = 1; i < curM - 1; i++) {
      if (activeDelta[i] < bestD) {
        bestD = activeDelta[i];
        bestI = i;
      }
    }
    if (bestD > 0 && curM <= maxBlocks) break;

    activeCost[bestI] = activeCost[bestI] + activeCost[bestI + 1] + bestD;
    const lf0 = segLits[bestI];
    const lf1 = segLits[bestI + 1];
    for (let j = 0; j < 286; j++) lf0[j] += lf1[j];
    const df0 = segDists[bestI];
    const df1 = segDists[bestI + 1];
    for (let j = 0; j < 30; j++) df0[j] += df1[j];

    segLits.splice(bestI + 1, 1);
    segDists.splice(bestI + 1, 1);
    activeCost.splice(bestI + 1, 1);
    segs.splice(bestI + 1, 1);
    activeDelta.splice(bestI, 1);
    curM--;
    if (bestI > 0) {
      activeDelta[bestI - 1] = pairBits(bestI - 1) - (activeCost[bestI - 1] + activeCost[bestI]);
    }
    if (bestI < curM - 1) {
      activeDelta[bestI] = pairBits(bestI) - (activeCost[bestI] + activeCost[bestI + 1]);
    }
  }

  // Slide internal boundaries locally to snap exact symbol transition
  for (let k = 1; k < segs.length - 1; k++) {
    segs[k] = slideBoundary(syms, dists, segs[k - 1], segs[k + 1], segs[k], 32);
  }

  return segs;
}

/**
 * Global O(K^2) shortest-path DP block splitter over the union of candidate split points
 * (filter transitions, >=4 258-runs, top-down splits, bottom-up merge splits, and uniform probes),
 * followed by local boundary sliding.
 */
function findBlockSplitsUnionDP(
  syms: Uint16Array,
  dists: Uint16Array,
  count: number,
  extraCandidates: number[][],
  maxCandidates = 72,
): number[] {
  if (count < 512) return [0, count];
  const minGap = Math.max(192, Math.floor(count / 128));
  const rawPts: number[] = [];
  for (let i = 0; i < extraCandidates.length; i++) {
    const arr = extraCandidates[i];
    for (let j = 0; j < arr.length; j++) {
      const p = arr[j];
      if (p >= minGap && count - p >= minGap) rawPts.push(p);
    }
  }
  const uStep = Math.max(minGap, Math.floor(count / Math.max(28, maxCandidates)));
  for (let p = uStep; p < count - minGap; p += uStep) rawPts.push(p);

  rawPts.sort((a, b) => a - b);
  const dedup: number[] = [];
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (dedup.length === 0 || p - dedup[dedup.length - 1] >= minGap) {
      dedup.push(p);
    }
  }

  let internal = dedup;
  if (internal.length > maxCandidates - 2) {
    const keep: number[] = [];
    const target = maxCandidates - 2;
    for (let i = 0; i < target; i++) {
      keep.push(internal[Math.floor((i * internal.length) / target)]);
    }
    internal = keep;
  }

  const pts = [0, ...internal, count];
  const K = pts.length - 1;
  if (K <= 1) return pts;

  const prefLit = new Int32Array((K + 1) * 286);
  const prefDist = new Int32Array((K + 1) * 30);
  for (let seg = 0; seg < K; seg++) {
    const lOff = seg * 286;
    const nlOff = (seg + 1) * 286;
    const dOff = seg * 30;
    const ndOff = (seg + 1) * 30;
    prefLit.set(prefLit.subarray(lOff, lOff + 286), nlOff);
    prefDist.set(prefDist.subarray(dOff, dOff + 30), ndOff);
    const s0 = pts[seg];
    const s1 = pts[seg + 1];
    for (let i = s0; i < s1; i++) {
      const s = syms[i];
      const d = dists[i];
      if (d === 0) prefLit[nlOff + s]++;
      else {
        prefLit[nlOff + LEN_TO_SYM[s]]++;
        prefDist[ndOff + DIST_TO_SYM[d]]++;
      }
    }
  }

  const dp = new Float64Array(K + 1);
  dp.fill(1e30);
  dp[0] = 0;
  const prev = new Int32Array(K + 1);

  for (let b = 1; b <= K; b++) {
    const blOff = b * 286;
    const bdOff = b * 30;
    let bestCost = 1e30;
    let bestA = 0;
    for (let a = 0; a < b; a++) {
      const alOff = a * 286;
      const adOff = a * 30;
      for (let j = 0; j < 286; j++) tmpLitF[j] = prefLit[blOff + j] - prefLit[alOff + j];
      tmpLitF[256] = 1;
      for (let j = 0; j < 30; j++) tmpDistF[j] = prefDist[bdOff + j] - prefDist[adOff + j];
      const segCost = bitsFromFreqs(tmpLitF, tmpDistF);
      const tot = dp[a] + segCost;
      if (tot < bestCost) {
        bestCost = tot;
        bestA = a;
      }
    }
    dp[b] = bestCost;
    prev[b] = bestA;
  }

  const rev: number[] = [pts[K]];
  let cur = K;
  while (cur > 0) {
    cur = prev[cur];
    rev.push(pts[cur]);
  }
  rev.reverse();

  // Slide internal boundaries locally to snap exact symbol transition
  for (let k = 1; k < rev.length - 1; k++) {
    rev[k] = slideBoundary(syms, dists, rev[k - 1], rev[k + 1], rev[k], 24);
  }
  return rev;
}

function slideBoundary(
  syms: Uint16Array,
  dists: Uint16Array,
  l: number,
  r: number,
  initAt: number,
  minStep: number,
): number {
  splitTotLit.fill(0);
  splitTotDist.fill(0);
  splitLeftLit.fill(0);
  splitLeftDist.fill(0);
  for (let i = l; i < r; i++) {
    const s = syms[i];
    const d = dists[i];
    if (d === 0) {
      splitTotLit[s]++;
      if (i < initAt) splitLeftLit[s]++;
    } else {
      const ls = LEN_TO_SYM[s];
      const ds = DIST_TO_SYM[d];
      splitTotLit[ls]++;
      splitTotDist[ds]++;
      if (i < initAt) {
        splitLeftLit[ls]++;
        splitLeftDist[ds]++;
      }
    }
  }
  for (let j = 0; j < 286; j++) splitRightLit[j] = splitTotLit[j] - splitLeftLit[j];
  for (let j = 0; j < 30; j++) splitRightDist[j] = splitTotDist[j] - splitLeftDist[j];
  let bestAt = initAt;
  let bestC = bitsFromSplit(splitLeftLit, splitLeftDist, splitRightLit, splitRightDist);
  let cur = initAt;
  let slide = Math.min(256, Math.max(minStep, Math.floor(Math.min(bestAt - l, r - bestAt) / 4)));
  while (slide >= minStep) {
    for (const cand of [bestAt - slide, bestAt + slide]) {
      if (cand - l < 128 || r - cand < 128) continue;
      while (cur < cand) {
        const s = syms[cur];
        const d = dists[cur];
        if (d === 0) splitLeftLit[s]++;
        else {
          splitLeftLit[LEN_TO_SYM[s]]++;
          splitLeftDist[DIST_TO_SYM[d]]++;
        }
        cur++;
      }
      while (cur > cand) {
        cur--;
        const s = syms[cur];
        const d = dists[cur];
        if (d === 0) splitLeftLit[s]--;
        else {
          splitLeftLit[LEN_TO_SYM[s]]--;
          splitLeftDist[DIST_TO_SYM[d]]--;
        }
      }
      for (let j = 0; j < 286; j++) splitRightLit[j] = splitTotLit[j] - splitLeftLit[j];
      for (let j = 0; j < 30; j++) splitRightDist[j] = splitTotDist[j] - splitLeftDist[j];
      const c = bitsFromSplit(splitLeftLit, splitLeftDist, splitRightLit, splitRightDist);
      if (c < bestC) {
        bestC = c;
        bestAt = cand;
      }
    }
    slide >>= 1;
  }
  return bestAt;
}

const splitTotLit = new Int32Array(286);
const splitTotDist = new Int32Array(30);
const splitLeftLit = new Int32Array(286);
const splitLeftDist = new Int32Array(30);
const splitRightLit = new Int32Array(286);
const splitRightDist = new Int32Array(30);

function bitsFromSplit(leftLit: Int32Array, leftDist: Int32Array, rightLit: Int32Array, rightDist: Int32Array): number {
  const prevL256 = leftLit[256];
  const prevR256 = rightLit[256];
  leftLit[256] = prevL256 + 1;
  rightLit[256] = prevR256 + 1;
  const c = bitsFromFreqs(leftLit, leftDist) + bitsFromFreqs(rightLit, rightDist);
  leftLit[256] = prevL256;
  rightLit[256] = prevR256;
  return c;
}

function findBlockSplits(
  syms: Uint16Array,
  dists: Uint16Array,
  count: number,
  maxBlocks: number,
  fine = false,
  extraProbes: number[] | null = null,
): number[] {
  const splits = [0, count];
  if (count < 512) return splits;

  const evalSplit = (l: number, r: number): { at: number; gain: number } => {
    if (r - l < 512) return { at: -1, gain: 0 };
    splitTotLit.fill(0);
    splitTotDist.fill(0);
    for (let i = l; i < r; i++) {
      const s = syms[i];
      const d = dists[i];
      if (d === 0) splitTotLit[s]++;
      else {
        splitTotLit[LEN_TO_SYM[s]]++;
        splitTotDist[DIST_TO_SYM[d]]++;
      }
    }
    splitTotLit[256]++;
    const full = bitsFromFreqs(splitTotLit, splitTotDist);
    splitTotLit[256]--;

    const numProbes = r - l > 60000 ? (fine ? 13 : 7) : (fine ? 15 : 9);
    const probes: number[] = [];
    for (let k = 1; k < numProbes; k++) {
      const m = l + Math.floor(((r - l) * k) / numProbes);
      if (m - l >= 128 && r - m >= 128) probes.push(m);
    }
    if (extraProbes !== null && extraProbes.length > 0) {
      let lo = 0;
      let hi = extraProbes.length;
      const loBound = l + 128;
      const hiBound = r - 128;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (extraProbes[mid] < loBound) lo = mid + 1;
        else hi = mid;
      }
      let endIdx = lo;
      while (endIdx < extraProbes.length && extraProbes[endIdx] <= hiBound) endIdx++;
      const span = endIdx - lo;
      const stride = span > 20 ? Math.ceil(span / 20) : 1;
      for (let pi = lo; pi < endIdx; pi += stride) {
        probes.push(extraProbes[pi]);
      }
    }
    probes.sort((a, b) => a - b);

    let bestAt = -1;
    let bestCost = full;
    splitLeftLit.fill(0);
    splitLeftDist.fill(0);
    let cur = l;
    for (let pi = 0; pi < probes.length; pi++) {
      const m = probes[pi];
      if (pi > 0 && m === probes[pi - 1]) continue;
      while (cur < m) {
        const s = syms[cur];
        const d = dists[cur];
        if (d === 0) splitLeftLit[s]++;
        else {
          splitLeftLit[LEN_TO_SYM[s]]++;
          splitLeftDist[DIST_TO_SYM[d]]++;
        }
        cur++;
      }
      for (let j = 0; j < 286; j++) splitRightLit[j] = splitTotLit[j] - splitLeftLit[j];
      for (let j = 0; j < 30; j++) splitRightDist[j] = splitTotDist[j] - splitLeftDist[j];
      const c = bitsFromSplit(splitLeftLit, splitLeftDist, splitRightLit, splitRightDist);
      if (c < bestCost) {
        bestCost = c;
        bestAt = m;
      }
    }

    if (bestAt < 0) return { at: -1, gain: 0 };
    // Advance cur to bestAt so local slide updates left/right in O(step)
    while (cur < bestAt) {
      const s = syms[cur];
      const d = dists[cur];
      if (d === 0) splitLeftLit[s]++;
      else {
        splitLeftLit[LEN_TO_SYM[s]]++;
        splitLeftDist[DIST_TO_SYM[d]]++;
      }
      cur++;
    }
    while (cur > bestAt) {
      cur--;
      const s = syms[cur];
      const d = dists[cur];
      if (d === 0) splitLeftLit[s]--;
      else {
        splitLeftLit[LEN_TO_SYM[s]]--;
        splitLeftDist[DIST_TO_SYM[d]]--;
      }
    }
    const minStep = r - l > 60000 ? (fine ? 64 : 256) : (fine ? 24 : 64);
    let step = Math.max(minStep, Math.floor((r - l) / (numProbes * 2)));
    while (step >= minStep) {
      for (const cand of [bestAt - step, bestAt + step]) {
        if (cand - l < 128 || r - cand < 128) continue;
        while (cur < cand) {
          const s = syms[cur];
          const d = dists[cur];
          if (d === 0) splitLeftLit[s]++;
          else {
            splitLeftLit[LEN_TO_SYM[s]]++;
            splitLeftDist[DIST_TO_SYM[d]]++;
          }
          cur++;
        }
        while (cur > cand) {
          cur--;
          const s = syms[cur];
          const d = dists[cur];
          if (d === 0) splitLeftLit[s]--;
          else {
            splitLeftLit[LEN_TO_SYM[s]]--;
            splitLeftDist[DIST_TO_SYM[d]]--;
          }
        }
        for (let j = 0; j < 286; j++) splitRightLit[j] = splitTotLit[j] - splitLeftLit[j];
        for (let j = 0; j < 30; j++) splitRightDist[j] = splitTotDist[j] - splitLeftDist[j];
        const c = bitsFromSplit(splitLeftLit, splitLeftDist, splitRightLit, splitRightDist);
        if (c < bestCost) {
          bestCost = c;
          bestAt = cand;
        }
      }
      step >>= 1;
    }
    const gain = full - bestCost;
    return gain > (fine ? 24 : 48) ? { at: bestAt, gain } : { at: -1, gain: 0 };
  };

  // Cache interval split evaluations so untouched segments are never re-probed
  const cache: Array<{ at: number; gain: number }> = [evalSplit(0, count)];

  while (splits.length - 1 < maxBlocks) {
    let bestGain = 0;
    let bestIdx = -1;
    let bestPos = -1;
    for (let i = 0; i < cache.length; i++) {
      if (cache[i].gain > bestGain) {
        bestGain = cache[i].gain;
        bestIdx = i;
        bestPos = cache[i].at;
      }
    }
    if (bestPos < 0) break;
    const l = splits[bestIdx];
    const r = splits[bestIdx + 1];
    splits.splice(bestIdx + 1, 0, bestPos);
    cache.splice(bestIdx, 1, evalSplit(l, bestPos), evalSplit(bestPos, r));
  }
  return splits;
}

function optimizeChunkWithSeed(
  raw: Uint8Array,
  bStart: number,
  bEnd: number,
  initLitFreqs: Int32Array | null,
  initDistFreqs: Int32Array | null,
  iterations: number,
  jitterSeed: number,
  fullSublenLimit: number,
  exactOnly = false,
  rmqLastIters = 999,
  rleModel = false,
  mBase = 0,
): {
  syms: Uint16Array;
  dists: Uint16Array;
  count: number;
  litFreqs: Int32Array;
  distFreqs: Int32Array;
  bits: number;
} {
  const B = bEnd - bStart;
  const litCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  const litCostU32 = new Uint32Array(286);
  const distCostU32 = new Uint32Array(30);
  const lenCostU32 = new Uint32Array(259);

  let curLitFreqs = initLitFreqs !== null ? new Int32Array(initLitFreqs) : new Int32Array(286);
  let curDistFreqs = initDistFreqs !== null ? new Int32Array(initDistFreqs) : new Int32Array(30);
  const smoothedLit = new Float64Array(286);
  const smoothedDist = new Float64Array(30);

  let bestSyms = new Uint16Array(0);
  let bestDists = new Uint16Array(0);
  let bestCount = 0;
  let bestLitFreqs = new Int32Array(286);
  let bestDistFreqs = new Int32Array(30);
  let bestBits = Infinity;

  let prevIterBits = -1;
  let prevIterCnt = -1;
  let stableRounds = 0;
  let rngState = jitterSeed >>> 0;

  wasmEngine.prepareRun258(B, mBase);

  for (let iter = 0; iter < iterations; iter++) {
    if (iter === 0 && initLitFreqs === null) {
      for (let i = 0; i < 286; i++) litCost[i] = FIXED_LIT_LENS[i] || 9;
      for (let i = 0; i < 30; i++) distCost[i] = 5;
    } else {
      if (iter === 0 || iter === 1 || (iter === 2 && initLitFreqs === null)) {
        for (let i = 0; i < 286; i++) smoothedLit[i] = curLitFreqs[i];
        for (let i = 0; i < 30; i++) smoothedDist[i] = curDistFreqs[i];
      } else {
        for (let i = 0; i < 286; i++) smoothedLit[i] = 0.15 * smoothedLit[i] + 0.85 * curLitFreqs[i];
        for (let i = 0; i < 30; i++) smoothedDist[i] = 0.15 * smoothedDist[i] + 0.85 * curDistFreqs[i];
      }

      const useExactHuffman = exactOnly || (iter >= iterations - 2 && iterations >= 3);
      if (useExactHuffman) {
        const modelLitLens = huffmanLengths(rleModel ? optimizeHuffmanForRle(smoothedLit, 286, 0.05) : smoothedLit, 286, 15);
        const modelDistLens = huffmanLengths(rleModel ? optimizeHuffmanForRle(smoothedDist, 30, 0.05) : smoothedDist, 30, 15);
        let lSum = 1;
        for (let i = 0; i < 286; i++) lSum += smoothedLit[i];
        let dSum = 1;
        for (let i = 0; i < 30; i++) dSum += smoothedDist[i];
        const defLit = Math.min(14, Math.max(6, Math.log2(lSum)));
        const defDist = Math.min(12, Math.max(4, Math.log2(dSum)));
        for (let i = 0; i < 286; i++) litCost[i] = modelLitLens[i] > 0 ? modelLitLens[i] : defLit;
        for (let i = 0; i < 30; i++) distCost[i] = modelDistLens[i] > 0 ? modelDistLens[i] : defDist;
      } else {
        let lSum = 0;
        for (let i = 0; i < 286; i++) lSum += smoothedLit[i];
        let dSum = 0;
        for (let i = 0; i < 30; i++) dSum += smoothedDist[i];
        if (lSum < 1) lSum = 1;
        if (dSum < 1) dSum = 1;
        const logLSum = Math.log2(lSum);
        const logDSum = Math.log2(dSum);
        const defLit = Math.min(14, Math.max(6, logLSum + 0.5));
        const defDist = Math.min(12, Math.max(4, logDSum + 0.5));
        for (let i = 0; i < 286; i++) {
          const f = smoothedLit[i];
          litCost[i] = f > 0 ? Math.max(0.5, logLSum - Math.log2(f)) : (iter === 0 ? Math.min(FIXED_LIT_LENS[i] || 9, defLit) : defLit);
        }
        for (let i = 0; i < 30; i++) {
          const f = smoothedDist[i];
          distCost[i] = f > 0 ? Math.max(0.5, logDSum - Math.log2(f)) : (iter === 0 ? Math.min(6, defDist) : defDist);
        }
      }
    }

    if (rngState !== 0 && iter < 2) {
      for (let i = 0; i < 286; i++) {
        rngState ^= rngState << 13;
        rngState ^= rngState >>> 17;
        rngState ^= rngState << 5;
        litCost[i] += ((rngState & 255) - 128) * 0.0004;
      }
    }

    for (let i = 0; i < 286; i++) litCostU32[i] = Math.max(1, Math.round(litCost[i] * 256));
    for (let i = 0; i < 30; i++) distCostU32[i] = Math.max(1, Math.round(distCost[i] * 256));
    for (let l = 3; l <= 258; l++) {
      lenCostU32[l] = litCostU32[LEN_TO_SYM[l]] + (LEN_TO_EBITS[l] << 8);
    }

    let minLitCostU32 = 0xffffffff;
    for (let i = 0; i < 256; i++) {
      if (litCostU32[i] < minLitCostU32) minLitCostU32 = litCostU32[i];
    }

    const useRmq = (exactOnly || (fullSublenLimit > 10 && iter >= iterations - rmqLastIters))
      ? 1
      : (!exactOnly && rmqLastIters === 2 ? 2 : 0);
    const dpRes = wasmEngine.optimizeDP(
      bStart,
      B,
      litCostU32,
      distCostU32,
      lenCostU32,
      minLitCostU32,
      useRmq,
      BUCKET_LENS.length,
      mBase,
    );
    const backLen = dpRes.backLen;
    const backDist = dpRes.backDist;
    const backJump = dpRes.backJump;

    let cnt = 0;
    let pos = 0;
    while (pos < B) {
      const jmp = backJump[pos];
      if (jmp > 0) {
        const d = backDist[pos];
        for (let t = 0; t < jmp; t++) {
          chunkTmpSyms[cnt] = 258;
          chunkTmpDists[cnt++] = d;
        }
        pos += jmp * 258;
        continue;
      }
      const l = backLen[pos];
      const d = backDist[pos];
      if (d === 0) {
        chunkTmpSyms[cnt] = raw[bStart + pos];
        chunkTmpDists[cnt++] = 0;
        pos += 1;
      } else {
        chunkTmpSyms[cnt] = l;
        chunkTmpDists[cnt++] = d;
        pos += l;
      }
    }

    curLitFreqs = new Int32Array(286);
    curDistFreqs = new Int32Array(30);
    curLitFreqs[256] = 1;
    for (let i = 0; i < cnt; i++) {
      const s = chunkTmpSyms[i];
      const d = chunkTmpDists[i];
      if (d === 0) curLitFreqs[s]++;
      else {
        curLitFreqs[LEN_TO_SYM[s]]++;
        curDistFreqs[DIST_TO_SYM[d]]++;
      }
    }

    const litLens = huffmanLengths(curLitFreqs, 286, 15);
    const distLens = huffmanLengths(curDistFreqs, 30, 15);
    const hdr = prepareDynamicHeader(litLens, distLens);
    const dynBits = measureBlockBits(curLitFreqs, curDistFreqs, litLens, distLens, hdr.headerBits);
    const fixBits = measureFixedBlockBits(curLitFreqs, curDistFreqs);
    const actualBits = Math.min(dynBits, fixBits);

    if (actualBits < bestBits) {
      bestBits = actualBits;
      bestCount = cnt;
      bestSyms = chunkTmpSyms.slice(0, cnt);
      bestDists = chunkTmpDists.slice(0, cnt);
      bestLitFreqs = curLitFreqs;
      bestDistFreqs = curDistFreqs;
    }
    if (
      actualBits === prevIterBits && cnt === prevIterCnt ||
      (iter >= 5 && iter < iterations - 2 && Math.abs(actualBits - prevIterBits) <= 8 && Math.abs(cnt - prevIterCnt) <= 2)
    ) {
      stableRounds++;
      if (stableRounds >= 2 && iter >= 2 && iter < iterations - 3) {
        iter = iterations - 3;
      } else if (stableRounds >= 2 && iter >= iterations - 2 && actualBits === prevIterBits) {
        break;
      }
    } else {
      stableRounds = 0;
      prevIterBits = actualBits;
      prevIterCnt = cnt;
    }
  }

  return {
    syms: bestSyms,
    dists: bestDists,
    count: bestCount,
    litFreqs: bestLitFreqs,
    distFreqs: bestDistFreqs,
    bits: bestBits,
  };
}

export interface ZopfliOptions {
  iterations: number;
  btDepth: number;
  maxBlocks: number;
  rowLen: number;
  bpp: number;
  dualSeed: boolean;
  fullSublenLimit: number;
  reDpIters?: number;
  basins?: number;
  bottomUpSplit?: boolean;
  rmqLastIters?: number;
  chunkCap?: number;
  fineSplit?: boolean;
  rleModel?: boolean;
  refItersCap?: number;
}

function findBytePosSym(bytePos: Int32Array, count: number, targetByte: number): number {
  let lo = 0;
  let hi = count;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (bytePos[mid] < targetByte) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function collectSplitProbes(
  raw: Uint8Array,
  rowLen: number,
  syms: Uint16Array,
  dists: Uint16Array,
  bytePos: Int32Array,
  count: number,
): number[] {
  const probes: number[] = [];
  if (rowLen > 1) {
    for (let off = rowLen; off < raw.length; off += rowLen) {
      if (raw[off] !== raw[off - rowLen]) {
        const sIdx = findBytePosSym(bytePos, count, off);
        if (sIdx > 0 && sIdx < count) probes.push(sIdx);
      }
    }
  }
  let i = 0;
  while (i < count) {
    if (dists[i] > 0 && syms[i] === 258) {
      let j = i + 1;
      while (j < count && dists[j] > 0 && syms[j] === 258) j++;
      if (j - i >= 4) {
        if (i > 0) probes.push(i);
        if (j < count) probes.push(j);
      }
      i = j;
    } else {
      i++;
    }
  }
  if (probes.length <= 1) return probes;
  probes.sort((a, b) => a - b);
  const uniq = [probes[0]];
  for (let k = 1; k < probes.length; k++) {
    if (probes[k] !== probes[k - 1]) uniq.push(probes[k]);
  }
  return uniq;
}

/**
 * WASM L2-cache-resident Chunked BT4+HC3 + Multi-Basin Zopfli RFC 1950 zlib encoder.
 */
export function zopfliZlib(raw: Uint8Array, opts: ZopfliOptions): Uint8Array {
  const n = raw.length;
  const rle = computeRle(raw);
  const rleBpp = opts.bpp > 1 ? computeStepRle(raw, opts.bpp) : null;
  const lazy = fastLazyParse(raw, rle, rleBpp, opts.bpp, 24);
  const effChunkCap = Math.min(CHUNK_CAP, opts.chunkCap ?? 524288);
  const isSmall = n <= 1000000;
  const useFine = isSmall || opts.fineSplit === true;
  const rleModel = opts.rleModel === true;
  const initProbes = useFine ? collectSplitProbes(raw, opts.rowLen, lazy.syms, lazy.dists, lazy.bytePos, lazy.count) : null;
  const rawSplits = findBlockSplits(lazy.syms, lazy.dists, lazy.count, opts.maxBlocks, opts.fineSplit === true, initProbes);

  const blockRanges: Array<[number, number, number, number]> = [];
  for (let bi = 0; bi < rawSplits.length - 1; bi++) {
    const sStart = rawSplits[bi];
    const sEnd = rawSplits[bi + 1];
    const bStart = lazy.bytePos[sStart];
    const bEnd = lazy.bytePos[sEnd];
    if (bEnd - bStart <= effChunkCap) {
      blockRanges.push([bStart, bEnd, sStart, sEnd]);
    } else {
      let curS = sStart;
      while (curS < sEnd) {
        const curB = lazy.bytePos[curS];
        const limitB = curB + effChunkCap;
        if (bEnd <= limitB) {
          blockRanges.push([curB, bEnd, curS, sEnd]);
          break;
        }
        let nextS = curS + 1;
        while (nextS < sEnd && lazy.bytePos[nextS + 1] <= limitB) nextS++;
        blockRanges.push([curB, lazy.bytePos[nextS], curS, nextS]);
        curS = nextS;
      }
    }
  }

  const probeDists: number[] = [];
  if (opts.rowLen > 0 && opts.bpp > 0) {
    const rawProbes = [
      opts.bpp,
      opts.bpp * 2,
      opts.rowLen - opts.bpp,
      opts.rowLen,
      opts.rowLen + opts.bpp,
      opts.rowLen * 2,
      opts.rowLen * 3,
      opts.rowLen * 4,
      opts.rowLen * 5,
      opts.rowLen * 6,
      opts.rowLen * 8,
      opts.rowLen * 11,
      opts.rowLen * 12,
      opts.rowLen * 15,
      opts.rowLen * 16,
    ];
    for (let i = 0; i < rawProbes.length; i++) {
      const d = rawProbes[i];
      if (d > 4 && d <= 32767 && !probeDists.includes(d)) probeDists.push(d);
    }
    probeDists.sort((a, b) => a - b);
  }

  wasmEngine.loadStream(raw, rle, rleBpp, probeDists);

  const optBlocks: Array<{
    bStart: number;
    bEnd: number;
    syms: Uint16Array;
    dists: Uint16Array;
    count: number;
    litFreqs: Int32Array;
    distFreqs: Int32Array;
    bits: number;
  }> = [];

  let totalOptSyms = 0;
  let origTotalBits = 0;

  let fullMatchesCached = false;
  let needResetAfterFull = false;
  if (n <= CHUNK_CAP && (blockRanges.length > 1 || (opts.reDpIters ?? 0) > 0)) {
    const fullM = wasmEngine.findChunkMatches(n, opts.bpp, 0, n, opts.btDepth, probeDists.length, false);
    if (fullM < MAX_MATCHES) {
      fullMatchesCached = true;
    } else {
      needResetAfterFull = true;
    }
  }

  for (let bi = 0; bi < blockRanges.length; bi++) {
    const [bStart, bEnd, sStart, sEnd] = blockRanges[bi];
    if (!fullMatchesCached) {
      wasmEngine.findChunkMatches(n, opts.bpp, bStart, bEnd, opts.btDepth, probeDists.length, bi === 0 && needResetAfterFull);
    }
    const chunkMBase = fullMatchesCached ? bStart : 0;

    const initLitF = new Int32Array(286);
    const initDistF = new Int32Array(30);
    initLitF[256] = 1;
    let chunkLits = 0;
    for (let s = sStart; s < sEnd; s++) {
      const sym = lazy.syms[s];
      const d = lazy.dists[s];
      if (d === 0) {
        initLitF[sym]++;
        chunkLits++;
      } else {
        initLitF[LEN_TO_SYM[sym]]++;
        initDistF[DIST_TO_SYM[d]]++;
      }
    }

    const numBasinsRaw = opts.basins ?? (opts.dualSeed ? 2 : 1);
    const isMatchHeavy = chunkLits * 12 < (sEnd - sStart);
    const numBasins = numBasinsRaw >= 3 && isMatchHeavy && bEnd - bStart < 250000 ? 1 : numBasinsRaw;
    const rmqLast = opts.rmqLastIters ?? 999;
    const useMultiScout = numBasins >= 3 && opts.iterations >= 4;
    let opt = optimizeChunkWithSeed(
      raw,
      bStart,
      bEnd,
      initLitF,
      initDistF,
      useMultiScout ? Math.min(3, opts.iterations) : opts.iterations,
      0,
      useMultiScout ? Math.min(opts.fullSublenLimit, 10) : opts.fullSublenLimit,
      false,
      useMultiScout ? 1 : rmqLast,
      rleModel,
      chunkMBase,
    );

    if (numBasins >= 2 && opts.iterations >= 4) {
      const scoutIters = numBasins >= 3 ? Math.min(3, opts.iterations) : Math.min(8, opts.iterations);
      const scoutSub = numBasins >= 3 ? Math.min(opts.fullSublenLimit, 10) : opts.fullSublenLimit;
      const candSeeds: Array<[Int32Array | null, Int32Array | null, number]> =
        numBasins === 3 ? [] : [[null, null, 0x9e3779b9]];
      if (numBasins >= 3 && opts.iterations >= 4) {
        if (isMatchHeavy) {
          // Match-heavy blocks (e.g. len3=0 from fastLazyParse): scout Fixed-Huffman basin so dead short symbols unlock
          candSeeds.push([null, null, 0]);
        } else {
          const litHeavyF = new Int32Array(286);
          const distHeavyF = new Int32Array(30);
          litHeavyF[256] = 1;
          for (let p = bStart; p < bEnd; p++) litHeavyF[raw[p]]++;
          for (let s = 257; s < 286; s++) litHeavyF[s] = 1;
          distHeavyF.fill(1);
          candSeeds.push([litHeavyF, distHeavyF, 0x85ebca6b]);
        }
      }

      let bestAlt: ReturnType<typeof optimizeChunkWithSeed> | null = null;
      for (let si = 0; si < candSeeds.length; si++) {
        const [lf, df, seed] = candSeeds[si];
        const sc = optimizeChunkWithSeed(raw, bStart, bEnd, lf, df, scoutIters, seed, scoutSub, false, 999, rleModel, chunkMBase);
        if (bestAlt === null || sc.bits < bestAlt.bits) bestAlt = sc;
      }
      if (bestAlt !== null) {
        const origOpt = opt;
        const scoutWon = bestAlt.bits < opt.bits;
        if (scoutWon) opt = bestAlt;
        if (numBasins >= 3) {
          const refIters = useFine ? Math.min(opts.refItersCap ?? 8, opts.iterations) : Math.min(5, opts.iterations);
          const ref = optimizeChunkWithSeed(
            raw,
            bStart,
            bEnd,
            opt.litFreqs,
            opt.distFreqs,
            refIters,
            0,
            opts.fullSublenLimit,
            false,
            rmqLast,
            rleModel,
            chunkMBase,
          );
          if (ref.bits < opt.bits) opt = ref;
          const runnerUp = scoutWon ? origOpt : bestAlt;
          if (n <= 2000000 && runnerUp.bits <= Math.floor(opt.bits * 1.0005)) {
            const ref2 = optimizeChunkWithSeed(
              raw,
              bStart,
              bEnd,
              runnerUp.litFreqs,
              runnerUp.distFreqs,
              Math.min(3, refIters),
              0,
              opts.fullSublenLimit,
              false,
              rmqLast,
              rleModel,
              chunkMBase,
            );
            if (ref2.bits < opt.bits) opt = ref2;
          }
        }
      }
    }

    optBlocks.push({ bStart, bEnd, ...opt });
    totalOptSyms += opt.count;
    origTotalBits += opt.bits;
  }

  let finalBlocks = optBlocks;
  if (optBlocks.length > 1 || totalOptSyms >= 1024) {
    const allSyms = new Uint16Array(totalOptSyms);
    const allDists = new Uint16Array(totalOptSyms);
    const allBytePos = new Int32Array(totalOptSyms + 1);
    let at = 0;
    for (let bi = 0; bi < optBlocks.length; bi++) {
      const ob = optBlocks[bi];
      allSyms.set(ob.syms, at);
      allDists.set(ob.dists, at);
      let bp = ob.bStart;
      for (let k = 0; k < ob.count; k++) {
        allBytePos[at + k] = bp;
        bp += ob.dists[k] === 0 ? 1 : ob.syms[k];
      }
      at += ob.count;
    }
    allBytePos[totalOptSyms] = n;

    const useFineSplit = useFine;
    const reProbes = collectSplitProbes(raw, opts.rowLen, allSyms, allDists, allBytePos, totalOptSyms);
    const topSplits = findBlockSplits(allSyms, allDists, totalOptSyms, Math.max(opts.maxBlocks, 32), useFineSplit, useFineSplit ? reProbes : null);
    const evalSplitsExact = (sp: number[]) => {
      let tot = 0;
      const blks: typeof optBlocks = [];
      for (let bi = 0; bi < sp.length - 1; bi++) {
        const l = sp[bi];
        const r = sp[bi + 1];
        const lf = new Int32Array(286);
        const df = new Int32Array(30);
        lf[256] = 1;
        for (let i = l; i < r; i++) {
          const s = allSyms[i];
          const d = allDists[i];
          if (d === 0) lf[s]++;
          else {
            lf[LEN_TO_SYM[s]]++;
            df[DIST_TO_SYM[d]]++;
          }
        }
        const { dynBits } = selectBestDynamicTrees(lf, df, false);
        const fixBits = measureFixedBlockBits(lf, df);
        const bits = Math.min(dynBits, fixBits);
        tot += bits;
        blks.push({
          bStart: allBytePos[l],
          bEnd: allBytePos[r],
          syms: allSyms.subarray(l, r),
          dists: allDists.subarray(l, r),
          count: r - l,
          litFreqs: lf,
          distFreqs: df,
          bits,
        });
      }
      return { tot, blks };
    };
    const topEval = evalSplitsExact(topSplits);
    let chosen = topEval;
    let botSplits: number[] = [];
    if (opts.bottomUpSplit !== false) {
      botSplits = findBlockSplitsBottomUp(allSyms, allDists, totalOptSyms, Math.max(opts.maxBlocks, 32), reProbes, opts.fineSplit ? 64 : 48);
      const botEval = evalSplitsExact(botSplits);
      if (botEval.tot < chosen.tot) chosen = botEval;
    }
    if (opts.bottomUpSplit !== false && totalOptSyms >= 4096) {
      const unionSplits = findBlockSplitsUnionDP(allSyms, allDists, totalOptSyms, [topSplits, botSplits, reProbes], opts.fineSplit ? 48 : 28);
      const unionEval = evalSplitsExact(unionSplits);
      if (unionEval.tot < chosen.tot) chosen = unionEval;
    }
    const reTotalBits = chosen.tot;
    const candBlocks = chosen.blks;
    if (reTotalBits < origTotalBits) {
      finalBlocks = candBlocks;
    }
    let reOptImproved = false;
    if ((opts.reDpIters ?? 0) > 0 && finalBlocks.length > 1) {
      const reIters = opts.reDpIters!;
      const reOptBlocks: typeof optBlocks = [];
      let reOptBits = 0;
      let prevEnd = -1;
      const reBt = Math.min(opts.btDepth, isSmall ? 256 : 128);
      for (let bi = 0; bi < finalBlocks.length; bi++) {
        const fb = finalBlocks[bi];
        const bLen = fb.bEnd - fb.bStart;
        const matchOrig = optBlocks.some((ob) => {
          if (ob.bStart === fb.bStart && ob.bEnd === fb.bEnd) return true;
          if ((useFine && opts.dualSeed) || bLen > effChunkCap) return false;
          const ov = Math.min(fb.bEnd, ob.bEnd) - Math.max(fb.bStart, ob.bStart);
          return ov > 0 && ov * 100 >= Math.max(bLen, ob.bEnd - ob.bStart) * 99;
        });
        if (matchOrig) {
          reOptBlocks.push(fb);
          reOptBits += fb.bits;
        } else if (bLen > effChunkCap) {
          // Re-DP large merged block in <= effChunkCap slices seeded with the merged block's global symbol frequencies
          const subSymsAll: Uint16Array[] = [];
          const subDistsAll: Uint16Array[] = [];
          let subTotCount = 0;
          const slf = new Int32Array(286);
          const sdf = new Int32Array(30);
          slf[256] = 1;
          let curB = fb.bStart;
          while (curB < fb.bEnd) {
            const subEnd = Math.min(fb.bEnd, curB + effChunkCap);
            if (!fullMatchesCached) {
              const needReset = prevEnd !== curB;
              wasmEngine.findChunkMatches(n, opts.bpp, curB, subEnd, reBt, probeDists.length, needReset);
              prevEnd = subEnd;
            }
            const subOpt = optimizeChunkWithSeed(
              raw,
              curB,
              subEnd,
              fb.litFreqs,
              fb.distFreqs,
              Math.min(reIters, 2),
              0,
              opts.fullSublenLimit,
              true,
              999,
              rleModel,
              fullMatchesCached ? curB : 0,
            );
            subSymsAll.push(subOpt.syms);
            subDistsAll.push(subOpt.dists);
            subTotCount += subOpt.count;
            for (let k = 0; k < subOpt.count; k++) {
              const s = subOpt.syms[k];
              const d = subOpt.dists[k];
              if (d === 0) slf[s]++;
              else {
                slf[LEN_TO_SYM[s]]++;
                sdf[DIST_TO_SYM[d]]++;
              }
            }
            curB = subEnd;
          }
          const { dynBits } = selectBestDynamicTrees(slf, sdf, false);
          const fixBits = measureFixedBlockBits(slf, sdf);
          const mBits = Math.min(dynBits, fixBits);
          if (mBits < fb.bits) {
            const mSyms = new Uint16Array(subTotCount);
            const mDists = new Uint16Array(subTotCount);
            let mAt = 0;
            for (let k = 0; k < subSymsAll.length; k++) {
              mSyms.set(subSymsAll[k], mAt);
              mDists.set(subDistsAll[k], mAt);
              mAt += subSymsAll[k].length;
            }
            reOptBlocks.push({
              bStart: fb.bStart,
              bEnd: fb.bEnd,
              syms: mSyms,
              dists: mDists,
              count: subTotCount,
              litFreqs: slf,
              distFreqs: sdf,
              bits: mBits,
            });
            reOptBits += mBits;
          } else {
            reOptBlocks.push(fb);
            reOptBits += fb.bits;
          }
        } else {
          if (!fullMatchesCached) {
            const needReset = prevEnd !== fb.bStart;
            wasmEngine.findChunkMatches(n, opts.bpp, fb.bStart, fb.bEnd, reBt, probeDists.length, needReset);
            prevEnd = fb.bEnd;
          }
          const reOpt = optimizeChunkWithSeed(
            raw,
            fb.bStart,
            fb.bEnd,
            fb.litFreqs,
            fb.distFreqs,
            reIters,
            0,
            opts.fullSublenLimit,
            false,
            999,
            rleModel,
            fullMatchesCached ? fb.bStart : 0,
          );
          if (reOpt.bits < fb.bits) {
            reOptBlocks.push({ bStart: fb.bStart, bEnd: fb.bEnd, ...reOpt });
            reOptBits += reOpt.bits;
          } else {
            reOptBlocks.push(fb);
            reOptBits += fb.bits;
          }
        }
      }
      if (reOptBits < (reTotalBits < origTotalBits ? reTotalBits : origTotalBits)) {
        finalBlocks = reOptBlocks;
        reOptImproved = true;
      }
    }
    if (finalBlocks.length > 1 && reOptImproved) {
      let curBestBits = 0;
      let reSymCount = 0;
      const curSymSplits = [0];
      for (let bi = 0; bi < finalBlocks.length; bi++) {
        curBestBits += finalBlocks[bi].bits;
        reSymCount += finalBlocks[bi].count;
        curSymSplits.push(reSymCount);
      }
      const reSyms = new Uint16Array(reSymCount);
      const reDists = new Uint16Array(reSymCount);
      const reBytePos = new Int32Array(reSymCount + 1);
      let rat = 0;
      for (let bi = 0; bi < finalBlocks.length; bi++) {
        const fb = finalBlocks[bi];
        reSyms.set(fb.syms, rat);
        reDists.set(fb.dists, rat);
        let bp = fb.bStart;
        for (let k = 0; k < fb.count; k++) {
          reBytePos[rat + k] = bp;
          bp += fb.dists[k] === 0 ? 1 : fb.syms[k];
        }
        rat += fb.count;
      }
      reBytePos[reSymCount] = n;
      const reProbes2 = collectSplitProbes(raw, opts.rowLen, reSyms, reDists, reBytePos, reSymCount);
      const pass2Splits = findBlockSplitsUnionDP(reSyms, reDists, reSymCount, [curSymSplits, reProbes2], opts.fineSplit ? 40 : 28);
      let pass2Tot = 0;
      const pass2Blks: typeof optBlocks = [];
      for (let bi = 0; bi < pass2Splits.length - 1; bi++) {
        const l = pass2Splits[bi];
        const r = pass2Splits[bi + 1];
        const lf = new Int32Array(286);
        const df = new Int32Array(30);
        lf[256] = 1;
        for (let i = l; i < r; i++) {
          const s = reSyms[i];
          const d = reDists[i];
          if (d === 0) lf[s]++;
          else {
            lf[LEN_TO_SYM[s]]++;
            df[DIST_TO_SYM[d]]++;
          }
        }
        const { dynBits } = selectBestDynamicTrees(lf, df, false);
        const fixBits = measureFixedBlockBits(lf, df);
        const bits = Math.min(dynBits, fixBits);
        pass2Tot += bits;
        pass2Blks.push({
          bStart: reBytePos[l],
          bEnd: reBytePos[r],
          syms: reSyms.subarray(l, r),
          dists: reDists.subarray(l, r),
          count: r - l,
          litFreqs: lf,
          distFreqs: df,
          bits,
        });
      }
      if (pass2Tot < curBestBits) {
        finalBlocks = pass2Blks;
      }
    }
  }

  const bw = new BitWriter(Math.max(1024, Math.floor(n / 4)));
  bw.writeBits(0x78, 8);
  bw.writeBits(0xda, 8);

  for (let bi = 0; bi < finalBlocks.length; bi++) {
    const fb = finalBlocks[bi];
    writeBlock(bw, bi === finalBlocks.length - 1, raw, fb.bStart, fb.bEnd, fb.syms, fb.dists, fb.count, fb.litFreqs, fb.distFreqs);
  }

  const adl = adler32(raw);
  bw.alignByte();
  bw.writeBits((adl >>> 24) & 0xff, 8);
  bw.writeBits((adl >>> 16) & 0xff, 8);
  bw.writeBits((adl >>> 8) & 0xff, 8);
  bw.writeBits(adl & 0xff, 8);

  return bw.toUint8Array();
}
