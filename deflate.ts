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

// Precompute len -> sym, extraBits, extraVal for len in [3..258]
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

// Precompute dist -> sym, extraBits, extraVal for dist in [1..32768]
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

// Fixed Huffman code lengths (RFC 1951 section 3.2.6)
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
    if (l > 0) {
      codes[i] = reverseBits(nextCode[l]++, l);
    }
  }
  return codes;
}

const FIXED_LIT_CODES = buildCanonicalCodes(FIXED_LIT_LENS, 288);
const FIXED_DIST_CODES = buildCanonicalCodes(FIXED_DIST_LENS, 32);

/**
 * Exact optimal length-limited Huffman code lengths via Package-Merge (Larmore-Hirschberg).
 * Guaranteed max length <= maxBits. Deterministic tie-break on symbol index.
 */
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

  // Sort active symbols ascending by frequency, then ascending by symbol index
  active.sort((a, b) => freqs[a] - freqs[b] || a - b);

  // If 2^(maxBits) > m, Package-Merge is always valid. Here m <= 286 and maxBits >= 7 (2^7=128 >= 19).
  // Node representation: weight (float64), leaf index (-1 if internal package), left/right child indices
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
    // Merge leaves and packaged sorted by weight ascending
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
    if (node.sym >= 0) {
      lens[node.sym]++;
    } else {
      stack.push(node.left!, node.right!);
    }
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

/** Encode code-lengths array [0..total-1] into RFC 1951 RLE symbols (0..18) + extra values. */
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

/**
 * Zopfli-style RLE optimization on lit/dist frequencies before Huffman tree generation:
 * nudges adjacent symbols with nearly identical frequencies that yield nearly identical lengths
 * to reduce header CL-code bits if beneficial. Here we also compute exact total block bits directly.
 */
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

/**
 * Zopfli-style RLE frequency smoothing: if adjacent non-zero symbol frequencies are close enough,
 * equalizing them yields identical Huffman code lengths so CL-code 16 compresses the header better.
 */
function optimizeHuffmanForRle(freqs: Int32Array, n: number): Int32Array {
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
      if (Math.abs(out[j] - avg) > Math.max(2, avg * 0.08)) break;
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
  let litLens = huffmanLengths(litFreqs, 286, 15);
  let distLens = huffmanLengths(distFreqs, 30, 15);
  let hdr = prepareDynamicHeader(litLens, distLens);
  let dynBits = measureBlockBits(litFreqs, distFreqs, litLens, distLens, hdr.headerBits);

  // Try RLE-smoothed frequencies to see if dynamic header shrinks enough to beat raw
  const smLitF = optimizeHuffmanForRle(litFreqs, 286);
  const smDistF = optimizeHuffmanForRle(distFreqs, 30);
  const smLitLens = huffmanLengths(smLitF, 286, 15);
  const smDistLens = huffmanLengths(smDistF, 30, 15);
  const smHdr = prepareDynamicHeader(smLitLens, smDistLens);
  const smDynBits = measureBlockBits(litFreqs, distFreqs, smLitLens, smDistLens, smHdr.headerBits);
  if (smDynBits < dynBits) {
    dynBits = smDynBits;
    litLens = smLitLens;
    distLens = smDistLens;
    hdr = smHdr;
  }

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

  // Dynamic Huffman (BTYPE = 2)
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

/**
 * Fast lazy LZ77 parse over the entire raw stream to determine initial symbols and block splits.
 */
function lazyLz77(
  raw: Uint8Array,
  rle: Uint16Array,
  maxChain: number,
): { syms: Uint16Array; dists: Uint16Array; bytePos: Int32Array; count: number } {
  const n = raw.length;
  const syms = new Uint16Array(n);
  const dists = new Uint16Array(n);
  const bytePos = new Int32Array(n + 1);
  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(32768).fill(-1);

  const hash3 = (p: number): number => ((raw[p] << 10) ^ (raw[p + 1] << 5) ^ raw[p + 2]) & 0xffff;

  const insertHash = (p: number): void => {
    if (p + 2 >= n) return;
    if (p > 0 && raw[p - 1] === raw[p] && rle[p] >= 258 && (p & 127) !== 0) return;
    const h = hash3(p);
    prev[p & 32767] = head[h];
    head[h] = p;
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
      if (rl >= maxLen && i > 0 && raw[i - 1] === raw[i]) {
        bestLen = maxLen;
        bestDist = 1;
      }
      if (!(bestDist === 1 && bestLen === maxLen)) {
        if (rl >= 3 && i > 0 && raw[i - 1] === raw[i]) {
          bestLen = Math.min(rl, maxLen);
          bestDist = 1;
        }
        const h = hash3(i);
        let cur = head[h];
        const minPos = Math.max(0, i - 32768);
        let steps = 0;
        const b0 = raw[i];
        const b1 = raw[i + 1];
        const b2 = raw[i + 2];
        while (cur >= minPos && steps < maxChain) {
          steps++;
          if (rl >= 3 && raw[cur] === b0 && rle[cur] >= 3) {
            const rc = rle[cur];
            const minR = rc < rl ? rc : rl;
            if (minR >= maxLen) {
              bestLen = maxLen;
              bestDist = i - cur;
              break;
            }
            if (rc !== rl) {
              if (minR > bestLen) {
                bestLen = minR;
                bestDist = i - cur;
              }
              cur = prev[cur & 32767];
              continue;
            }
            if (minR >= bestLen) {
              let l = minR;
              while (l < maxLen && raw[cur + l] === raw[i + l]) l++;
              if (l > bestLen) {
                bestLen = l;
                bestDist = i - cur;
                if (bestLen === maxLen) break;
              }
            }
          } else if (
            raw[cur + bestLen] === raw[i + bestLen] &&
            raw[cur] === b0 &&
            raw[cur + 1] === b1 &&
            raw[cur + 2] === b2
          ) {
            let l = 3;
            while (l < maxLen && raw[cur + l] === raw[i + l]) l++;
            if (l > bestLen) {
              bestLen = l;
              bestDist = i - cur;
              if (bestLen === maxLen) break;
            }
          }
          cur = prev[cur & 32767];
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
      if (bestLen === 258 && bestDist === 1) {
        bytePos[count] = i;
        syms[count] = 258;
        dists[count++] = 1;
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

function estimateSymbolRangeBits(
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
    if (d === 0) {
      tmpLitF[s]++;
    } else {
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

/** Find dynamic block split points (in symbol indices) minimizing total dynamic block bits. */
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
    const full = estimateSymbolRangeBits(syms, dists, l, r);
    const numProbes = r - l > 100000 ? 9 : 15;
    let bestAt = -1;
    let bestCost = full;
    for (let k = 1; k < numProbes; k++) {
      const m = l + Math.floor(((r - l) * k) / numProbes);
      if (m - l < 128 || r - m < 128) continue;
      const c = estimateSymbolRangeBits(syms, dists, l, m) + estimateSymbolRangeBits(syms, dists, m, r);
      if (c < bestCost) {
        bestCost = c;
        bestAt = m;
      }
    }
    if (bestAt < 0) return { at: -1, gain: 0 };
    // Local refinement around bestAt
    const minStep = r - l > 100000 ? 64 : 16;
    let step = Math.max(minStep, Math.floor((r - l) / (numProbes * 2)));
    while (step >= minStep) {
      for (const cand of [bestAt - step, bestAt + step]) {
        if (cand - l < 128 || r - cand < 128) continue;
        const c = estimateSymbolRangeBits(syms, dists, l, cand) + estimateSymbolRangeBits(syms, dists, cand, r);
        if (c < bestCost) {
          bestCost = c;
          bestAt = cand;
        }
      }
      step >>= 1;
    }
    const gain = full - bestCost;
    // Require meaningful gain (> 64 bits = 8 bytes) to avoid tiny noisy splits
    return gain > 64 ? { at: bestAt, gain } : { at: -1, gain: 0 };
  };

  while (splits.length - 1 < maxBlocks) {
    let bestGain = 0;
    let bestInsert = -1;
    let bestPos = -1;
    for (let i = 0; i < splits.length - 1; i++) {
      const res = evalSplit(splits[i], splits[i + 1]);
      if (res.gain > bestGain) {
        bestGain = res.gain;
        bestInsert = i + 1;
        bestPos = res.at;
      }
    }
    if (bestPos < 0) break;
    splits.splice(bestInsert, 0, bestPos);
  }
  return splits;
}

const BUCKET_LENS = Uint16Array.of(
  3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18,
  22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257, 258,
);

/**
 * Optimize a single block [bStart, bEnd) using Zopfli iterative Viterbi DP.
 * Hash chains `head` and `prev` must already be populated up to `bStart - 1`.
 */
function zopfliOptimizeBlock(
  raw: Uint8Array,
  rle: Uint16Array,
  bStart: number,
  bEnd: number,
  head: Int32Array,
  prev: Int32Array,
  initLitFreqs: Int32Array,
  initDistFreqs: Int32Array,
  iterations: number,
  maxChain: number,
): {
  syms: Uint16Array;
  dists: Uint16Array;
  count: number;
  litFreqs: Int32Array;
  distFreqs: Int32Array;
  bits: number;
} {
  const B = bEnd - bStart;
  const hash3 = (p: number): number => ((raw[p] << 10) ^ (raw[p + 1] << 5) ^ raw[p + 2]) & 0xffff;

  // Precompute Pareto-optimal matches for every position in [bStart, bEnd)
  const matchStart = new Int32Array(B + 1);
  let mCap = Math.max(256, B * 2);
  let mLen = new Uint16Array(mCap);
  let mDist = new Uint16Array(mCap);
  let mCount = 0;

  const ensureMatchCap = (need: number): void => {
    if (mCount + need <= mCap) return;
    while (mCount + need > mCap) mCap *= 2;
    const nl = new Uint16Array(mCap);
    nl.set(mLen.subarray(0, mCount));
    mLen = nl;
    const nd = new Uint16Array(mCap);
    nd.set(mDist.subarray(0, mCount));
    mDist = nd;
  };

  for (let rel = 0; rel < B; rel++) {
    matchStart[rel] = mCount;
    const p = bStart + rel;
    const maxLen = Math.min(258, B - rel);
    if (maxLen < 3) continue;

    const rl = rle[p];
    const inMidRun = p > 0 && raw[p - 1] === raw[p] && rl >= 258 && (p & 127) !== 0;
    // Fast path inside long constant RLE runs (period 1)
    if (rl >= maxLen && p > 0 && raw[p - 1] === raw[p]) {
      ensureMatchCap(1);
      mLen[mCount] = maxLen;
      mDist[mCount++] = 1;
      if (!inMidRun) {
        const h = hash3(p);
        prev[p & 32767] = head[h];
        head[h] = p;
      }
      continue;
    }

    let bestLen = 2;
    if (rl >= 3 && p > 0 && raw[p - 1] === raw[p]) {
      const l = Math.min(rl, maxLen);
      ensureMatchCap(1);
      mLen[mCount] = l;
      mDist[mCount++] = 1;
      bestLen = l;
    }

    // Fast path for period-3 (RGB solid fills) and period-4 (RGBA solid fills)
    if (bestLen < maxLen) {
      const b0 = raw[p];
      const b1 = raw[p + 1];
      const b2 = raw[p + 2];
      for (const pd of [2, 3, 4]) {
        if (p >= pd && raw[p - pd] === b0 && raw[p - pd + 1] === b1 && raw[p - pd + 2] === b2) {
          let l = 3;
          const cur = p - pd;
          while (l < maxLen && raw[cur + l] === raw[p + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            ensureMatchCap(1);
            mLen[mCount] = l;
            mDist[mCount++] = pd;
            if (bestLen === maxLen) break;
          }
        }
      }
    }

    // Skip hash insertion inside deep period-3/4 uniform runs as well
    const inPeriodRun =
      bestLen === maxLen &&
      mCount > 0 &&
      mDist[mCount - 1] <= 4 &&
      p >= 4 &&
      (p & 127) !== 0;

    if (bestLen < maxLen) {
      const h = hash3(p);
      let cur = head[h];
      const minPos = Math.max(0, p - 32768);
      let steps = 0;
      const b0 = raw[p];
      const b1 = raw[p + 1];
      const b2 = raw[p + 2];
      while (cur >= minPos && steps < maxChain) {
        steps++;
        if (rl >= 3 && raw[cur] === b0 && rle[cur] >= 3) {
          const rc = rle[cur];
          const minR = rc < rl ? rc : rl;
          if (minR >= maxLen) {
            bestLen = maxLen;
            ensureMatchCap(1);
            mLen[mCount] = maxLen;
            mDist[mCount++] = p - cur;
            break;
          }
          if (rc !== rl) {
            if (minR > bestLen) {
              bestLen = minR;
              ensureMatchCap(1);
              mLen[mCount] = minR;
              mDist[mCount++] = p - cur;
            }
            cur = prev[cur & 32767];
            continue;
          }
          if (minR >= bestLen) {
            let l = minR;
            while (l < maxLen && raw[cur + l] === raw[p + l]) l++;
            if (l > bestLen) {
              bestLen = l;
              ensureMatchCap(1);
              mLen[mCount] = l;
              mDist[mCount++] = p - cur;
              if (bestLen === maxLen) break;
            }
          }
        } else if (
          raw[cur + bestLen] === raw[p + bestLen] &&
          raw[cur] === b0 &&
          raw[cur + 1] === b1 &&
          raw[cur + 2] === b2
        ) {
          let l = 3;
          while (l < maxLen && raw[cur + l] === raw[p + l]) l++;
          if (l > bestLen) {
            bestLen = l;
            ensureMatchCap(1);
            mLen[mCount] = l;
            mDist[mCount++] = p - cur;
            if (bestLen === maxLen) break;
          }
        }
        cur = prev[cur & 32767];
      }
      if (!inMidRun) {
        prev[p & 32767] = head[h];
        head[h] = p;
      }
    } else if (!inMidRun && !inPeriodRun) {
      const h = hash3(p);
      prev[p & 32767] = head[h];
      head[h] = p;
    }
  }
  matchStart[B] = mCount;

  // Viterbi DP arrays
  const dpCost = new Float64Array(B + 1);
  const backLen = new Uint16Array(B + 1);
  const backDist = new Uint16Array(B + 1);

  const litCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  const lenCostArr = new Float64Array(259);

  let curLitFreqs = new Int32Array(initLitFreqs);
  let curDistFreqs = new Int32Array(initDistFreqs);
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

  const tmpSyms = new Uint16Array(B);
  const tmpDists = new Uint16Array(B);

  for (let iter = 0; iter < iterations; iter++) {
    // Compute symbol bit costs from current model:
    // Use continuous Shannon entropy (-log2(p)) for most rounds so Viterbi escapes step plateaus,
    // and exact Huffman bit-lengths on the last two rounds to fine-tune exact tie breaks.
    if (iter === 0) {
      for (let i = 0; i < 286; i++) smoothedLit[i] = curLitFreqs[i];
      for (let i = 0; i < 30; i++) smoothedDist[i] = curDistFreqs[i];
    } else {
      for (let i = 0; i < 286; i++) smoothedLit[i] = 0.2 * smoothedLit[i] + 0.8 * curLitFreqs[i];
      for (let i = 0; i < 30; i++) smoothedDist[i] = 0.2 * smoothedDist[i] + 0.8 * curDistFreqs[i];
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
      for (let i = 0; i < 286; i++) {
        litCost[i] = modelLitLens[i] > 0 ? modelLitLens[i] : defLit;
      }
      for (let i = 0; i < 30; i++) {
        distCost[i] = modelDistLens[i] > 0 ? modelDistLens[i] : defDist;
      }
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
    for (let l = 3; l <= 258; l++) {
      lenCostArr[l] = litCost[LEN_TO_SYM[l]] + LEN_TO_EBITS[l];
    }

    // Forward shortest-path Viterbi
    dpCost.fill(1e30);
    dpCost[0] = 0;

    for (let rel = 0; rel < B; rel++) {
      const base = dpCost[rel];
      // Literal edge
      const cLit = base + litCost[raw[bStart + rel]];
      if (cLit < dpCost[rel + 1]) {
        dpCost[rel + 1] = cLit;
        backLen[rel + 1] = 1;
        backDist[rel + 1] = 0;
      }

      const ms = matchStart[rel];
      const me = matchStart[rel + 1];
      if (ms === me) continue;

      // Fast path when inside >= 259-byte match (any distance) or short-dist <= 4 run
      const lastM = me - 1;
      const lastLen = mLen[lastM];
      const lastDist = mDist[lastM];
      if (
        lastLen === 258 &&
        rel + 1 < B &&
        matchStart[rel + 2] > matchStart[rel + 1] &&
        mLen[matchStart[rel + 2] - 1] === 258
      ) {
        const dc = base + distCost[DIST_TO_SYM[lastDist]] + DIST_TO_EBITS[lastDist];
        let c = dc + lenCostArr[258];
        if (c < dpCost[rel + 258]) {
          dpCost[rel + 258] = c;
          backLen[rel + 258] = 258;
          backDist[rel + 258] = lastDist;
        }
        c = dc + lenCostArr[257];
        if (c < dpCost[rel + 257]) {
          dpCost[rel + 257] = c;
          backLen[rel + 257] = 257;
          backDist[rel + 257] = lastDist;
        }
        c = dc + lenCostArr[3];
        if (c < dpCost[rel + 3]) {
          dpCost[rel + 3] = c;
          backLen[rel + 3] = 3;
          backDist[rel + 3] = lastDist;
        }
        continue;
      }

      if (me - ms === 1 && lastDist <= 4 && lastLen >= 16) {
        const dc = base + distCost[DIST_TO_SYM[lastDist]] + DIST_TO_EBITS[lastDist];
        for (let l = 3; l <= 10; l++) {
          const c = dc + lenCostArr[l];
          if (c < dpCost[rel + l]) {
            dpCost[rel + l] = c;
            backLen[rel + l] = l;
            backDist[rel + l] = lastDist;
          }
        }
        for (let bi = 8; bi < BUCKET_LENS.length; bi++) {
          const l = BUCKET_LENS[bi];
          if (l >= lastLen) break;
          const c = dc + lenCostArr[l];
          if (c < dpCost[rel + l]) {
            dpCost[rel + l] = c;
            backLen[rel + l] = l;
            backDist[rel + l] = lastDist;
          }
        }
        for (let l = lastLen - 1; l <= lastLen; l++) {
          const c = dc + lenCostArr[l];
          if (c < dpCost[rel + l]) {
            dpCost[rel + l] = c;
            backLen[rel + l] = l;
            backDist[rel + l] = lastDist;
          }
        }
        continue;
      }

      // General Pareto match edges + strategic sublengths
      let prevL = 2;
      for (let m = ms; m < me; m++) {
        const lMax = mLen[m];
        const d = mDist[m];
        const dc = base + distCost[DIST_TO_SYM[d]] + DIST_TO_EBITS[d];

        if (lMax <= 12) {
          for (let l = prevL + 1; l <= lMax; l++) {
            const c = dc + lenCostArr[l];
            if (c < dpCost[rel + l]) {
              dpCost[rel + l] = c;
              backLen[rel + l] = l;
              backDist[rel + l] = d;
            }
          }
        } else {
          const denseEnd = 10;
          for (let l = prevL + 1; l <= denseEnd; l++) {
            const c = dc + lenCostArr[l];
            if (c < dpCost[rel + l]) {
              dpCost[rel + l] = c;
              backLen[rel + l] = l;
              backDist[rel + l] = d;
            }
          }
          for (let bi = 8; bi < BUCKET_LENS.length; bi++) {
            const l = BUCKET_LENS[bi];
            if (l <= prevL) continue;
            if (l >= lMax) break;
            const c = dc + lenCostArr[l];
            if (c < dpCost[rel + l]) {
              dpCost[rel + l] = c;
              backLen[rel + l] = l;
              backDist[rel + l] = d;
            }
          }
          for (let l = Math.max(prevL + 1, lMax - 1); l <= lMax; l++) {
            const c = dc + lenCostArr[l];
            if (c < dpCost[rel + l]) {
              dpCost[rel + l] = c;
              backLen[rel + l] = l;
              backDist[rel + l] = d;
            }
          }
        }
        prevL = lMax;
      }
    }

    // Reconstruct path backwards
    let cnt = 0;
    let pos = B;
    while (pos > 0) {
      const l = backLen[pos];
      const d = backDist[pos];
      if (d === 0) {
        tmpSyms[cnt] = raw[bStart + pos - 1];
        tmpDists[cnt++] = 0;
        pos -= 1;
      } else {
        tmpSyms[cnt] = l;
        tmpDists[cnt++] = d;
        pos -= l;
      }
    }
    // Reverse path in-place
    for (let l = 0, r = cnt - 1; l < r; l++, r--) {
      const ts = tmpSyms[l];
      tmpSyms[l] = tmpSyms[r];
      tmpSyms[r] = ts;
      const td = tmpDists[l];
      tmpDists[l] = tmpDists[r];
      tmpDists[r] = td;
    }

    // Measure exact encoded block bits
    curLitFreqs = new Int32Array(286);
    curDistFreqs = new Int32Array(30);
    curLitFreqs[256] = 1;
    for (let i = 0; i < cnt; i++) {
      const s = tmpSyms[i];
      const d = tmpDists[i];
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
      bestSyms = tmpSyms.slice(0, cnt);
      bestDists = tmpDists.slice(0, cnt);
      bestLitFreqs = curLitFreqs;
      bestDistFreqs = curDistFreqs;
    }
    if (actualBits === prevIterBits && cnt === prevIterCnt) {
      stableRounds++;
      if (stableRounds >= 2 && iter >= 4 && iter < iterations - 2) {
        // Jump straight to final exact-Huffman refinement or finish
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
  maxChain: number;
  maxBlocks: number;
}

/**
 * Pure-TS Zopfli-style optimal RFC 1950 zlib stream encoder.
 */
export function zopfliZlib(raw: Uint8Array, opts: ZopfliOptions): Uint8Array {
  const n = raw.length;
  const rle = computeRle(raw);
  const lazy = lazyLz77(raw, rle, Math.min(32, opts.maxChain));
  const rawSplits = findBlockSplits(lazy.syms, lazy.dists, lazy.count, opts.maxBlocks);

  // Split any oversized block (> 256 KB raw) so DP memory stays tight and cache-friendly
  const blockRanges: Array<[number, number, number, number]> = []; // [bStart, bEnd, sStart, sEnd]
  for (let bi = 0; bi < rawSplits.length - 1; bi++) {
    const sStart = rawSplits[bi];
    const sEnd = rawSplits[bi + 1];
    const bStart = lazy.bytePos[sStart];
    const bEnd = lazy.bytePos[sEnd];
    if (bEnd - bStart <= 262144) {
      blockRanges.push([bStart, bEnd, sStart, sEnd]);
    } else {
      let curS = sStart;
      while (curS < sEnd) {
        const curB = lazy.bytePos[curS];
        const targetB = Math.min(bEnd, curB + 262144);
        let nextS = curS + 1;
        while (nextS < sEnd && lazy.bytePos[nextS] < targetB) nextS++;
        blockRanges.push([curB, lazy.bytePos[nextS], curS, nextS]);
        curS = nextS;
      }
    }
  }

  const head = new Int32Array(65536).fill(-1);
  const prev = new Int32Array(32768).fill(-1);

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

    const opt = zopfliOptimizeBlock(
      raw,
      rle,
      bStart,
      bEnd,
      head,
      prev,
      initLitF,
      initDistF,
      opts.iterations,
      opts.maxChain,
    );

    optBlocks.push({ bStart, bEnd, ...opt });
    totalOptSyms += opt.count;
    origTotalBits += opt.bits;
  }

  // Post-optimal re-splitting across the full optimal symbol stream (merges/re-splits blocks cleanly)
  let finalBlocks = optBlocks;
  if ((optBlocks.length > 1 || totalOptSyms >= 1024) && totalOptSyms <= 200000) {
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
      const bits = estimateSymbolRangeBits(allSyms, allDists, l, r);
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
  // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0xDA (FLEVEL=3, FDICT=0, FCHECK=26 -> 0x78DA % 31 === 0)
  bw.writeBits(0x78, 8);
  bw.writeBits(0xda, 8);

  for (let bi = 0; bi < finalBlocks.length; bi++) {
    const fb = finalBlocks[bi];
    const isFinal = bi === finalBlocks.length - 1;
    writeBlock(bw, isFinal, raw, fb.bStart, fb.bEnd, fb.syms, fb.dists, fb.count, fb.litFreqs, fb.distFreqs);
  }

  // Big-endian Adler-32 trailer
  const adl = adler32(raw);
  bw.alignByte();
  bw.writeBits((adl >>> 24) & 0xff, 8);
  bw.writeBits((adl >>> 16) & 0xff, 8);
  bw.writeBits((adl >>> 8) & 0xff, 8);
  bw.writeBits(adl & 0xff, 8);

  return bw.toUint8Array();
}
