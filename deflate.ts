import { adler32 } from './png.ts';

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

export function huffmanLengths(freqs: Int32Array | Float64Array, n: number, maxBits: number): Uint8Array {
  const lens = new Uint8Array(n);
  const active: number[] = [];
  for (let i = 0; i < n; i++) {
    if (freqs[i] > 0) active.push(i);
  }
  const m = active.length;
  if (m === 0) return lens;
  if (m === 1) {
    lens[active[0]] = 1;
    return lens;
  }
  if (m === 2) {
    lens[active[0]] = 1;
    lens[active[1]] = 1;
    return lens;
  }

  active.sort((a, b) => freqs[a] - freqs[b] || a - b);

  type PkgNode = { w: number; sym: number; left: PkgNode | null; right: PkgNode | null };
  const leaves: PkgNode[] = active.map((s) => ({ w: freqs[s], sym: s, left: null, right: null }));
  let current: PkgNode[] = leaves.slice();

  for (let level = 1; level < maxBits; level++) {
    const packaged: PkgNode[] = [];
    for (let i = 0; i + 1 < current.length; i += 2) {
      packaged.push({
        w: current[i].w + current[i + 1].w,
        sym: -1,
        left: current[i],
        right: current[i + 1],
      });
    }
    const merged: PkgNode[] = [];
    let il = 0;
    let ip = 0;
    while (il < leaves.length && ip < packaged.length) {
      if (leaves[il].w <= packaged[ip].w) merged.push(leaves[il++]);
      else merged.push(packaged[ip++]);
    }
    while (il < leaves.length) merged.push(leaves[il++]);
    while (ip < packaged.length) merged.push(packaged[ip++]);
    current = merged;
  }

  const take = 2 * m - 2;
  const stack: PkgNode[] = [];
  for (let i = 0; i < take; i++) stack.push(current[i]);
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (node.sym >= 0) lens[node.sym]++;
    else stack.push(node.left!, node.right!);
  }
  return lens;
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
const allLensTmp = new Uint8Array(320);
const clFreqsTmp = new Int32Array(19);

function prepareDynamicHeader(
  litLens: Uint8Array,
  distLens: Uint8Array,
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
  const rleCount = encodeCodeLengthRle(allLensTmp, hlit + hdist, rleSymsTmp, rleExtraTmp);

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

function measureFixedBlockBits(litFreqs: Int32Array, distFreqs: Int32Array): number {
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

function optimizeHuffmanForRle(freqs: Int32Array, n: number, tol: number): Int32Array {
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
    if (j - i >= 3) {
      const avg = Math.max(1, Math.round(sum / (j - i)));
      for (let k = i; k < j; k++) out[k] = avg;
    }
    i = j;
  }
  return out;
}

function selectBestDynamicTrees(litFreqs: Int32Array, distFreqs: Int32Array): {
  litLens: Uint8Array;
  distLens: Uint8Array;
  hdr: ReturnType<typeof prepareDynamicHeader>;
  dynBits: number;
} {
  let bestLitLens = huffmanLengths(litFreqs, 286, 15);
  let bestDistLens = huffmanLengths(distFreqs, 30, 15);
  let bestHdr = prepareDynamicHeader(bestLitLens, bestDistLens);
  let bestBits = measureBlockBits(litFreqs, distFreqs, bestLitLens, bestDistLens, bestHdr.headerBits);

  for (const tol of [0.05, 0.1, 0.18]) {
    const smL = optimizeHuffmanForRle(litFreqs, 286, tol);
    const smD = optimizeHuffmanForRle(distFreqs, 30, tol);
    const ll = huffmanLengths(smL, 286, 15);
    const dl = huffmanLengths(smD, 30, 15);
    const h = prepareDynamicHeader(ll, dl);
    const b = measureBlockBits(litFreqs, distFreqs, ll, dl, h.headerBits);
    if (b < bestBits) {
      bestBits = b;
      bestLitLens = ll;
      bestDistLens = dl;
      bestHdr = h;
    }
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

function computeRle(raw: Uint8Array): Uint16Array {
  const n = raw.length;
  const rle = new Uint16Array(n);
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
  const rle = new Uint16Array(n);
  if (n <= step) return rle;
  let run = 0;
  for (let i = n - 1 - step; i >= 0; i--) {
    if (raw[i] === raw[i + step]) {
      run = run < 258 ? run + 1 : 258;
      rle[i] = run;
    } else {
      run = 0;
    }
  }
  return rle;
}

// Cache-friendly module-level buffers (total ~15 MB, zero per-image GC)
const CHUNK_CAP = 524288;
const BT_HEAD_SIZE = 1 << 19; // 2 MB (L3-resident, 8x fewer collisions than 1<<16)
const btHead = new Int32Array(BT_HEAD_SIZE);
const btSon = new Int32Array(2 * 32768); // 256 KB (indexed by p & 32767, max dist 32767 -> zero aliasing)
const lzHead = new Int32Array(1 << 17);
const lzPrev = new Int32Array(32768);

const chunkMatchStart = new Int32Array(CHUNK_CAP + 1);
let chunkMCap = CHUNK_CAP * 4;
let chunkMLen = new Uint16Array(chunkMCap);
let chunkMDist = new Uint16Array(chunkMCap);

const chunkDpCost = new Float64Array(CHUNK_CAP + 1);
const chunkBackLen = new Uint16Array(CHUNK_CAP + 1);
const chunkBackDist = new Uint16Array(CHUNK_CAP + 1);
const chunkBackJump = new Int32Array(CHUNK_CAP + 1);
const chunkRun258Len = new Int32Array(CHUNK_CAP + 1);
const chunkRun258Dist = new Uint8Array(CHUNK_CAP + 1);
const chunkTmpSyms = new Uint16Array(CHUNK_CAP);
const chunkTmpDists = new Uint16Array(CHUNK_CAP);

function ensureChunkMatchCap(need: number): void {
  if (need <= chunkMCap) return;
  while (need > chunkMCap) chunkMCap *= 2;
  const nl = new Uint16Array(chunkMCap);
  nl.set(chunkMLen);
  chunkMLen = nl;
  const nd = new Uint16Array(chunkMCap);
  nd.set(chunkMDist);
  chunkMDist = nd;
}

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
  const syms = new Uint16Array(n);
  const dists = new Uint16Array(n);
  const bytePos = new Int32Array(n + 1);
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

/**
 * Populate BT3 matches for chunk [bStart, bEnd) into preallocated module-level chunk arrays,
 * maintaining btHead/btSon seamlessly across chunk boundaries.
 */
function findChunkMatchesBT3(
  raw: Uint8Array,
  rle: Uint16Array,
  rleBpp: Uint16Array | null,
  bpp: number,
  bStart: number,
  bEnd: number,
  maxDepth: number,
  probeDists: number[],
): number {
  const B = bEnd - bStart;
  const n = raw.length;
  let mCount = 0;

  for (let rel = 0; rel < B; rel++) {
    chunkMatchStart[rel] = mCount;
    const p = bStart + rel;
    const maxLen = Math.min(258, B - rel);
    if (maxLen < 3) continue;

    const rl = rle[p];
    const inLongRle1 = rl >= maxLen && p > 0 && raw[p - 1] === raw[p];
    if (inLongRle1) {
      ensureChunkMatchCap(mCount + 1);
      chunkMLen[mCount] = maxLen;
      chunkMDist[mCount++] = 1;
      if ((p & 127) !== 0) continue;
    }

    const bppLen = rleBpp !== null && p >= bpp ? Math.min(maxLen, rleBpp[p - bpp]) : 0;
    const inLongRleBpp = !inLongRle1 && bppLen >= maxLen;
    if (inLongRleBpp) {
      let bestPd = bpp;
      const b0 = raw[p];
      const b1 = raw[p + 1];
      const b2 = raw[p + 2];
      for (let pd = 2; pd < bpp; pd++) {
        if (p >= pd && raw[p - pd] === b0 && raw[p - pd + 1] === b1 && raw[p - pd + 2] === b2 && raw[p - pd + maxLen - 1] === raw[p + maxLen - 1]) {
          let l = 3;
          const cur = p - pd;
          while (l < maxLen && raw[cur + l] === raw[p + l]) l++;
          if (l === maxLen) {
            bestPd = pd;
            break;
          }
        }
      }
      ensureChunkMatchCap(mCount + 1);
      chunkMLen[mCount] = maxLen;
      chunkMDist[mCount++] = bestPd;
      if ((p & 127) !== 0) continue;
    }

    const inLongPeriodic = inLongRle1 || inLongRleBpp;
    let bestLen = inLongPeriodic ? maxLen : 2;
    if (!inLongPeriodic && rl >= 3 && p > 0 && raw[p - 1] === raw[p]) {
      const l = Math.min(rl, maxLen);
      ensureChunkMatchCap(mCount + 1);
      chunkMLen[mCount] = l;
      chunkMDist[mCount++] = 1;
      bestLen = l;
    }

    if (p + 2 >= n) continue;
    const b0 = raw[p];
    const b1 = raw[p + 1];
    const b2 = raw[p + 2];

    if (!inLongPeriodic) {
      for (let pd = 2; pd <= 4; pd++) {
        if (pd === bpp && bppLen >= 3) {
          if (bppLen > bestLen) {
            bestLen = bppLen;
            ensureChunkMatchCap(mCount + 1);
            chunkMLen[mCount] = bppLen;
            chunkMDist[mCount++] = bpp;
            if (bestLen === maxLen) break;
          }
          continue;
        }
        if (p >= pd && raw[p - pd] === b0 && raw[p - pd + 1] === b1 && raw[p - pd + 2] === b2) {
          if (bestLen < 3 || raw[p - pd + bestLen] === raw[p + bestLen]) {
            let l = 3;
            const cur = p - pd;
            while (l < maxLen && raw[cur + l] === raw[p + l]) l++;
            if (l > bestLen) {
              bestLen = l;
              ensureChunkMatchCap(mCount + 1);
              chunkMLen[mCount] = l;
              chunkMDist[mCount++] = pd;
              if (bestLen === maxLen) break;
            }
          }
        }
      }
    }

    const h = Math.imul((b0 << 14) ^ (b1 << 7) ^ b2, 2654435761) >>> 13;
    let cur = btHead[h];
    btHead[h] = p;

    // Max dist 32767 guarantees p & 32767 !== cur & 32767 (zero aliasing)
    const minPos = Math.max(0, p - 32767);
    const treeMax = Math.min(258, n - p);
    let ptr0 = (p & 32767) * 2 + 1;
    let ptr1 = (p & 32767) * 2;
    let len0 = 0;
    let len1 = 0;
    let depth = 0;
    const effDepth = bestLen === maxLen ? 4 : maxDepth;

    while (true) {
      if (cur < minPos || depth++ >= effDepth) {
        btSon[ptr0] = -1;
        btSon[ptr1] = -1;
        break;
      }
      let l = len0 < len1 ? len0 : len1;
      while (l < treeMax && raw[cur + l] === raw[p + l]) l++;
      const emitL = l < maxLen ? l : maxLen;
      if (emitL >= 3 && emitL > bestLen) {
        bestLen = emitL;
        ensureChunkMatchCap(mCount + 1);
        chunkMLen[mCount] = emitL;
        chunkMDist[mCount++] = p - cur;
      }
      if (l === treeMax) {
        if (treeMax === 258) {
          btSon[ptr1] = btSon[(cur & 32767) * 2];
          btSon[ptr0] = btSon[(cur & 32767) * 2 + 1];
        } else {
          btSon[ptr0] = -1;
          btSon[ptr1] = -1;
        }
        break;
      }
      if (raw[cur + l] < raw[p + l]) {
        btSon[ptr1] = cur;
        ptr1 = (cur & 32767) * 2 + 1;
        cur = btSon[ptr1];
        len1 = l;
      } else {
        btSon[ptr0] = cur;
        ptr0 = (cur & 32767) * 2;
        cur = btSon[ptr0];
        len0 = l;
      }
    }

    if (bestLen < maxLen && probeDists.length > 0) {
      for (let pi = 0; pi < probeDists.length; pi++) {
        const pd = probeDists[pi];
        if (pd > p) break;
        const cPos = p - pd;
        if (raw[cPos] === b0 && raw[cPos + 1] === b1 && raw[cPos + 2] === b2 && raw[cPos + bestLen] === raw[p + bestLen]) {
          let l = 3;
          while (l < maxLen && raw[cPos + l] === raw[p + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            ensureChunkMatchCap(mCount + 1);
            chunkMLen[mCount] = l;
            chunkMDist[mCount++] = pd;
            if (bestLen === maxLen) break;
          }
        }
      }
    }
  }
  chunkMatchStart[B] = mCount;
  return mCount;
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

function findBlockSplits(
  syms: Uint16Array,
  dists: Uint16Array,
  count: number,
  maxBlocks: number,
): number[] {
  const splits = [0, count];
  if (count < 512) return splits;

  const evalSplit = (l: number, r: number): { at: number; gain: number } => {
    if (r - l < 512) return { at: -1, gain: 0 };
    const full = exactSymbolRangeBits(syms, dists, l, r);
    const numProbes = r - l > 60000 ? 7 : 9;
    let bestAt = -1;
    let bestCost = full;
    for (let k = 1; k < numProbes; k++) {
      const m = l + Math.floor(((r - l) * k) / numProbes);
      if (m - l < 128 || r - m < 128) continue;
      const c = exactSymbolRangeBits(syms, dists, l, m) + exactSymbolRangeBits(syms, dists, m, r);
      if (c < bestCost) {
        bestCost = c;
        bestAt = m;
      }
    }
    if (bestAt < 0) return { at: -1, gain: 0 };
    const minStep = r - l > 60000 ? 256 : 64;
    let step = Math.max(minStep, Math.floor((r - l) / (numProbes * 2)));
    while (step >= minStep) {
      for (const cand of [bestAt - step, bestAt + step]) {
        if (cand - l < 128 || r - cand < 128) continue;
        const c = exactSymbolRangeBits(syms, dists, l, cand) + exactSymbolRangeBits(syms, dists, cand, r);
        if (c < bestCost) {
          bestCost = c;
          bestAt = cand;
        }
      }
      step >>= 1;
    }
    const gain = full - bestCost;
    return gain > 48 ? { at: bestAt, gain } : { at: -1, gain: 0 };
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

const BUCKET_LENS = Uint16Array.of(
  10, 12, 14, 16, 20, 26, 34, 44, 58, 76, 102, 134, 178, 226, 257, 258,
);

function optimizeChunkWithSeed(
  raw: Uint8Array,
  bStart: number,
  bEnd: number,
  initLitFreqs: Int32Array | null,
  initDistFreqs: Int32Array | null,
  iterations: number,
  jitterSeed: number,
  fullSublenLimit: number,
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
  const lenCostArr = new Float64Array(259);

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

  chunkRun258Len[B] = 0;
  chunkRun258Dist[B] = 0;
  for (let rel = B - 1; rel >= 0; rel--) {
    const ms = chunkMatchStart[rel];
    const me = chunkMatchStart[rel + 1];
    if (me - ms === 1 && chunkMLen[ms] === 258 && chunkMDist[ms] <= 4) {
      const d = chunkMDist[ms];
      chunkRun258Dist[rel] = d;
      chunkRun258Len[rel] = chunkRun258Dist[rel + 1] === d ? chunkRun258Len[rel + 1] + 1 : 1;
    } else {
      chunkRun258Dist[rel] = 0;
      chunkRun258Len[rel] = 0;
    }
  }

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

      const useExactHuffman = iter >= iterations - 2 && iterations >= 3;
      if (useExactHuffman) {
        const modelLitLens = huffmanLengths(smoothedLit, 286, 15);
        const modelDistLens = huffmanLengths(smoothedDist, 30, 15);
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

    for (let l = 3; l <= 258; l++) {
      lenCostArr[l] = litCost[LEN_TO_SYM[l]] + LEN_TO_EBITS[l];
    }

    const effFullSublen = iter >= iterations - 2 ? fullSublenLimit : Math.min(fullSublenLimit, 10);

    let minLitCost = 1e9;
    for (let i = 0; i < 256; i++) {
      if (litCost[i] < minLitCost) minLitCost = litCost[i];
    }

    chunkDpCost.fill(1e30, 0, B + 1);
    chunkBackJump.fill(0, 0, B + 1);
    chunkDpCost[0] = 0;

    for (let rel = 0; rel < B; rel++) {
      const rLen = chunkRun258Len[rel];
      if (rLen >= 780) {
        const d0 = chunkRun258Dist[rel];
        const dc0 = distCost[DIST_TO_SYM[d0]] + DIST_TO_EBITS[d0];
        const c258 = dc0 + lenCostArr[258];
        const c257 = dc0 + lenCostArr[257];
        const c3 = dc0 + lenCostArr[3];
        if (c258 <= minLitCost * 258 && c258 * 257 <= c257 * 258 && c258 * 3 <= c3 * 258) {
          const endHead = rel + 516;
          for (let q = rel; q < endHead; q++) {
            const qb = chunkDpCost[q];
            const qLit = qb + litCost[raw[bStart + q]];
            if (qLit < chunkDpCost[q + 1]) {
              chunkDpCost[q + 1] = qLit;
              chunkBackLen[q + 1] = 1;
              chunkBackDist[q + 1] = 0;
            }
            let c = qb + c258;
            if (c < chunkDpCost[q + 258]) {
              chunkDpCost[q + 258] = c;
              chunkBackLen[q + 258] = 258;
              chunkBackDist[q + 258] = d0;
            }
            c = qb + c257;
            if (c < chunkDpCost[q + 257]) {
              chunkDpCost[q + 257] = c;
              chunkBackLen[q + 257] = 257;
              chunkBackDist[q + 257] = d0;
            }
            c = qb + c3;
            if (c < chunkDpCost[q + 3]) {
              chunkDpCost[q + 3] = c;
              chunkBackLen[q + 3] = 3;
              chunkBackDist[q + 3] = d0;
            }
          }
          const E = rel + rLen;
          for (let k = 0; k < 258; k++) {
            const q = rel + 258 + k;
            const steps = Math.floor((E - 1 - q) / 258);
            const qDest = q + steps * 258;
            const destCost = chunkDpCost[q] + steps * c258;
            if (destCost < chunkDpCost[qDest]) {
              chunkDpCost[qDest] = destCost;
              chunkBackLen[qDest] = 258;
              chunkBackDist[qDest] = d0;
              chunkBackJump[qDest] = steps;
            }
          }
          rel = E - 259;
          continue;
        }
      }

      const base = chunkDpCost[rel];
      const cLit = base + litCost[raw[bStart + rel]];
      if (cLit < chunkDpCost[rel + 1]) {
        chunkDpCost[rel + 1] = cLit;
        chunkBackLen[rel + 1] = 1;
        chunkBackDist[rel + 1] = 0;
        chunkBackJump[rel + 1] = 0;
      }

      const ms = chunkMatchStart[rel];
      const me = chunkMatchStart[rel + 1];
      if (ms === me) continue;

      const lastM = me - 1;
      const lastLen = chunkMLen[lastM];
      const lastDist = chunkMDist[lastM];

      if (
        me - ms === 1 &&
        lastDist <= 4 &&
        lastLen === 258 &&
        rel + 1 < B &&
        chunkMatchStart[rel + 2] - chunkMatchStart[rel + 1] === 1 &&
        chunkMDist[chunkMatchStart[rel + 1]] <= 4 &&
        chunkMLen[chunkMatchStart[rel + 1]] === 258
      ) {
        const dc = base + distCost[DIST_TO_SYM[lastDist]] + DIST_TO_EBITS[lastDist];
        let c = dc + lenCostArr[258];
        if (c < chunkDpCost[rel + 258]) {
          chunkDpCost[rel + 258] = c;
          chunkBackLen[rel + 258] = 258;
          chunkBackDist[rel + 258] = lastDist;
          chunkBackJump[rel + 258] = 0;
        }
        c = dc + lenCostArr[257];
        if (c < chunkDpCost[rel + 257]) {
          chunkDpCost[rel + 257] = c;
          chunkBackLen[rel + 257] = 257;
          chunkBackDist[rel + 257] = lastDist;
          chunkBackJump[rel + 257] = 0;
        }
        c = dc + lenCostArr[3];
        if (c < chunkDpCost[rel + 3]) {
          chunkDpCost[rel + 3] = c;
          chunkBackLen[rel + 3] = 3;
          chunkBackDist[rel + 3] = lastDist;
          chunkBackJump[rel + 3] = 0;
        }
        continue;
      }

      let prevL = 2;
      for (let m = ms; m < me; m++) {
        const lMax = chunkMLen[m];
        const d = chunkMDist[m];
        const dc = base + distCost[DIST_TO_SYM[d]] + DIST_TO_EBITS[d];

        if (lMax <= effFullSublen) {
          for (let l = prevL + 1; l <= lMax; l++) {
            const c = dc + lenCostArr[l];
            if (c < chunkDpCost[rel + l]) {
              chunkDpCost[rel + l] = c;
              chunkBackLen[rel + l] = l;
              chunkBackDist[rel + l] = d;
              chunkBackJump[rel + l] = 0;
            }
          }
        } else {
          const denseEnd = Math.min(7, lMax);
          for (let l = prevL + 1; l <= denseEnd; l++) {
            const c = dc + lenCostArr[l];
            if (c < chunkDpCost[rel + l]) {
              chunkDpCost[rel + l] = c;
              chunkBackLen[rel + l] = l;
              chunkBackDist[rel + l] = d;
              chunkBackJump[rel + l] = 0;
            }
          }
          for (let bi = 0; bi < BUCKET_LENS.length; bi++) {
            const l = BUCKET_LENS[bi];
            if (l <= Math.max(prevL, denseEnd)) continue;
            if (l >= lMax) break;
            const c = dc + lenCostArr[l];
            if (c < chunkDpCost[rel + l]) {
              chunkDpCost[rel + l] = c;
              chunkBackLen[rel + l] = l;
              chunkBackDist[rel + l] = d;
              chunkBackJump[rel + l] = 0;
            }
          }
          for (let l = Math.max(prevL + 1, lMax - 1); l <= lMax; l++) {
            const c = dc + lenCostArr[l];
            if (c < chunkDpCost[rel + l]) {
              chunkDpCost[rel + l] = c;
              chunkBackLen[rel + l] = l;
              chunkBackDist[rel + l] = d;
              chunkBackJump[rel + l] = 0;
            }
          }
        }
        prevL = lMax;
      }
    }

    let cnt = 0;
    let pos = B;
    while (pos > 0) {
      const jmp = chunkBackJump[pos];
      if (jmp > 0) {
        const d = chunkBackDist[pos];
        for (let t = 0; t < jmp; t++) {
          chunkTmpSyms[cnt] = 258;
          chunkTmpDists[cnt++] = d;
        }
        pos -= jmp * 258;
        continue;
      }
      const l = chunkBackLen[pos];
      const d = chunkBackDist[pos];
      if (d === 0) {
        chunkTmpSyms[cnt] = raw[bStart + pos - 1];
        chunkTmpDists[cnt++] = 0;
        pos -= 1;
      } else {
        chunkTmpSyms[cnt] = l;
        chunkTmpDists[cnt++] = d;
        pos -= l;
      }
    }
    for (let l = 0, r = cnt - 1; l < r; l++, r--) {
      const ts = chunkTmpSyms[l];
      chunkTmpSyms[l] = chunkTmpSyms[r];
      chunkTmpSyms[r] = ts;
      const td = chunkTmpDists[l];
      chunkTmpDists[l] = chunkTmpDists[r];
      chunkTmpDists[r] = td;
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
    if (actualBits === prevIterBits && cnt === prevIterCnt) {
      stableRounds++;
      if (stableRounds >= 2 && iter >= 3 && iter < iterations - 2) {
        iter = Math.max(iter, iterations - 3);
      } else if (stableRounds >= 2 && iter >= iterations - 2) {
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
}

/**
 * Pure-TS L2-cache-resident Chunked BT3 + Dual-Seed Zopfli RFC 1950 zlib encoder.
 */
export function zopfliZlib(raw: Uint8Array, opts: ZopfliOptions): Uint8Array {
  const n = raw.length;
  const rle = computeRle(raw);
  const rleBpp = opts.bpp > 1 ? computeStepRle(raw, opts.bpp) : null;
  const lazy = fastLazyParse(raw, rle, rleBpp, opts.bpp, 24);
  const rawSplits = findBlockSplits(lazy.syms, lazy.dists, lazy.count, opts.maxBlocks);

  const blockRanges: Array<[number, number, number, number]> = [];
  for (let bi = 0; bi < rawSplits.length - 1; bi++) {
    const sStart = rawSplits[bi];
    const sEnd = rawSplits[bi + 1];
    const bStart = lazy.bytePos[sStart];
    const bEnd = lazy.bytePos[sEnd];
    if (bEnd - bStart <= CHUNK_CAP) {
      blockRanges.push([bStart, bEnd, sStart, sEnd]);
    } else {
      let curS = sStart;
      while (curS < sEnd) {
        const curB = lazy.bytePos[curS];
        const limitB = curB + CHUNK_CAP;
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
    const rawProbes = [opts.bpp, opts.bpp * 2, opts.rowLen - opts.bpp, opts.rowLen, opts.rowLen + opts.bpp, opts.rowLen * 2];
    for (let i = 0; i < rawProbes.length; i++) {
      const d = rawProbes[i];
      if (d > 4 && d <= 32767 && !probeDists.includes(d)) probeDists.push(d);
    }
    probeDists.sort((a, b) => a - b);
  }

  btHead.fill(-1);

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

  for (let bi = 0; bi < blockRanges.length; bi++) {
    const [bStart, bEnd, sStart, sEnd] = blockRanges[bi];
    findChunkMatchesBT3(raw, rle, rleBpp, opts.bpp, bStart, bEnd, opts.btDepth, probeDists);

    const initLitF = new Int32Array(286);
    const initDistF = new Int32Array(30);
    initLitF[256] = 1;
    for (let s = sStart; s < sEnd; s++) {
      const sym = lazy.syms[s];
      const d = lazy.dists[s];
      if (d === 0) initLitF[sym]++;
      else {
        initLitF[LEN_TO_SYM[sym]]++;
        initDistF[DIST_TO_SYM[d]]++;
      }
    }

    let opt = optimizeChunkWithSeed(
      raw,
      bStart,
      bEnd,
      initLitF,
      initDistF,
      opts.iterations,
      0,
      opts.fullSublenLimit,
    );

    if (opts.dualSeed) {
      const opt2 = optimizeChunkWithSeed(
        raw,
        bStart,
        bEnd,
        null,
        null,
        Math.min(5, opts.iterations),
        0x9e3779b9,
        opts.fullSublenLimit,
      );
      if (opt2.bits < opt.bits) opt = opt2;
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

    const reSplits = findBlockSplits(allSyms, allDists, totalOptSyms, Math.max(opts.maxBlocks, 24));
    let reTotalBits = 0;
    const candBlocks: typeof optBlocks = [];
    for (let bi = 0; bi < reSplits.length - 1; bi++) {
      const l = reSplits[bi];
      const r = reSplits[bi + 1];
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
      const { dynBits } = selectBestDynamicTrees(lf, df);
      const fixBits = measureFixedBlockBits(lf, df);
      const bits = Math.min(dynBits, fixBits);
      reTotalBits += bits;
      candBlocks.push({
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
    if (reTotalBits < origTotalBits) {
      finalBlocks = candBlocks;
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
