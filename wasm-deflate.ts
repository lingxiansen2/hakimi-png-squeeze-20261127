/**
 * Readable hand-authored WebAssembly bytecode builder for the two hot inner loops
 * of DEFLATE optimization:
 *   1) findChunkMatchesBT3 (3-byte Binary-Tree LZ77 match finder + periodic RLE + stride probes)
 *   2) optimizeChunkDP (Zopfli forward Viterbi DP with exact run258 plateau skip)
 *
 * Zero external dependencies, zero opaque blobs, 100% deterministic.
 */

const OP = {
  unreachable: 0x00,
  nop: 0x01,
  block: 0x02,
  loop: 0x03,
  if_: 0x04,
  else_: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  ret: 0x0f,
  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  i32_load: 0x28,
  f64_load: 0x2b,
  i32_load8_u: 0x2d,
  i32_load16_u: 0x2f,
  i32_store: 0x36,
  f64_store: 0x39,
  i32_store8: 0x3a,
  i32_store16: 0x3b,
  i32_const: 0x41,
  f64_const: 0x44,
  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_s: 0x48,
  i32_lt_u: 0x49,
  i32_gt_s: 0x4a,
  i32_gt_u: 0x4b,
  i32_le_s: 0x4c,
  i32_le_u: 0x4d,
  i32_ge_s: 0x4e,
  i32_ge_u: 0x4f,
  f64_eq: 0x61,
  f64_lt: 0x63,
  f64_gt: 0x64,
  f64_le: 0x65,
  f64_ge: 0x66,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_mul: 0x6c,
  i32_div_s: 0x6d,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_xor: 0x73,
  i32_shl: 0x74,
  i32_shr_s: 0x75,
  i32_shr_u: 0x76,
  f64_add: 0xa0,
  f64_sub: 0xa1,
  f64_mul: 0xa2,
  f64_convert_i32_s: 0xb7,
} as const;

const VAL_I32 = 0x7f;
const VAL_F64 = 0x7c;
const TYPE_VOID = 0x40;

function pushUleb(out: number[], v: number): void {
  let u = v >>> 0;
  do {
    let b = u & 0x7f;
    u >>>= 7;
    if (u !== 0) b |= 0x80;
    out.push(b);
  } while (u !== 0);
}

function pushSleb(out: number[], v: number): void {
  let x = v | 0;
  while (true) {
    const b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
}

function pushF64(out: number[], v: number): void {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, v, true);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < 8; i++) out.push(u8[i]);
}

function pushStr(out: number[], s: string): void {
  pushUleb(out, s.length);
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
}

function pushSection(out: number[], id: number, payload: number[]): void {
  out.push(id);
  pushUleb(out, payload.length);
  for (let i = 0; i < payload.length; i++) out.push(payload[i]);
}

class CodeEmit {
  c: number[] = [];

  op(o: number): void {
    this.c.push(o);
  }
  i32(v: number): void {
    this.c.push(OP.i32_const);
    pushSleb(this.c, v);
  }
  f64(v: number): void {
    this.c.push(OP.f64_const);
    pushF64(this.c, v);
  }
  get(idx: number): void {
    this.c.push(OP.local_get);
    pushUleb(this.c, idx);
  }
  set(idx: number): void {
    this.c.push(OP.local_set);
    pushUleb(this.c, idx);
  }
  tee(idx: number): void {
    this.c.push(OP.local_tee);
    pushUleb(this.c, idx);
  }
  load8u(offset = 0): void {
    this.c.push(OP.i32_load8_u, 0);
    pushUleb(this.c, offset);
  }
  load16u(offset = 0): void {
    this.c.push(OP.i32_load16_u, 1);
    pushUleb(this.c, offset);
  }
  load32(offset = 0): void {
    this.c.push(OP.i32_load, 2);
    pushUleb(this.c, offset);
  }
  loadF64(offset = 0): void {
    this.c.push(OP.f64_load, 3);
    pushUleb(this.c, offset);
  }
  store8(offset = 0): void {
    this.c.push(OP.i32_store8, 0);
    pushUleb(this.c, offset);
  }
  store16(offset = 0): void {
    this.c.push(OP.i32_store16, 1);
    pushUleb(this.c, offset);
  }
  store32(offset = 0): void {
    this.c.push(OP.i32_store, 2);
    pushUleb(this.c, offset);
  }
  storeF64(offset = 0): void {
    this.c.push(OP.f64_store, 3);
    pushUleb(this.c, offset);
  }
  block(fn: () => void): void {
    this.c.push(OP.block, TYPE_VOID);
    fn();
    this.c.push(OP.end);
  }
  loop(fn: () => void): void {
    this.c.push(OP.loop, TYPE_VOID);
    fn();
    this.c.push(OP.end);
  }
  if_(thenFn: () => void, elseFn?: () => void): void {
    this.c.push(OP.if_, TYPE_VOID);
    thenFn();
    if (elseFn !== undefined) {
      this.c.push(OP.else_);
      elseFn();
    }
    this.c.push(OP.end);
  }
  br(depth: number): void {
    this.c.push(OP.br);
    pushUleb(this.c, depth);
  }
  brIf(depth: number): void {
    this.c.push(OP.br_if);
    pushUleb(this.c, depth);
  }
}

export const CHUNK_CAP = 524288;
export const BT_HEAD_SIZE = 1 << 20;
export const HC3_HEAD_SIZE = 1 << 16;
const MAX_MATCHES = CHUNK_CAP * 4;

// Fixed memory layout (for streams up to 4.5 MB; grows raw area if larger)
const BT_HEAD_PTR = 0; // i32[1<<20] = 4,194,304 B
const BT_SON_PTR = BT_HEAD_PTR + BT_HEAD_SIZE * 4; // i32[65536] = 262,144 B
const HC3_HEAD_PTR = BT_SON_PTR + 65536 * 4; // i32[65536] = 262,144 B
const HC3_PREV_PTR = HC3_HEAD_PTR + HC3_HEAD_SIZE * 4; // i32[32768] = 131,072 B
const MSTART_PTR = HC3_PREV_PTR + 32768 * 4; // i32[CHUNK_CAP + 1]
const MLEN_PTR = MSTART_PTR + (CHUNK_CAP + 1) * 4; // u16[MAX_MATCHES]
const MDIST_PTR = MLEN_PTR + MAX_MATCHES * 2; // u16[MAX_MATCHES]
const DP_COST_PTR = (MDIST_PTR + MAX_MATCHES * 2 + 7) & ~7; // f64[CHUNK_CAP + 1] (8-byte aligned)
const BACK_LEN_PTR = DP_COST_PTR + (CHUNK_CAP + 1) * 8; // u16[CHUNK_CAP + 1] = 1,048,578 B
const BACK_DIST_PTR = BACK_LEN_PTR + (CHUNK_CAP + 1) * 2 + 2; // u16[CHUNK_CAP + 1] = 1,048,578 B
const BACK_JUMP_PTR = BACK_DIST_PTR + (CHUNK_CAP + 1) * 2 + 2; // i32[CHUNK_CAP + 1] = 2,097,156 B
const RUN258_LEN_PTR = BACK_JUMP_PTR + (CHUNK_CAP + 1) * 4; // i32[CHUNK_CAP + 1] = 2,097,156 B
const RUN258_DIST_PTR = RUN258_LEN_PTR + (CHUNK_CAP + 1) * 4; // u8[CHUNK_CAP + 1] = 524,289 B
const LIT_COST_PTR = (RUN258_DIST_PTR + CHUNK_CAP + 1 + 7) & ~7; // f64[286] = 2,288 B
const DIST_COST_PTR = LIT_COST_PTR + 286 * 8; // f64[30] = 240 B
const LEN_COST_PTR = DIST_COST_PTR + 30 * 8; // f64[259] = 2,072 B
const LEN_TO_SYM_PTR = LEN_COST_PTR + 259 * 8; // u16[259] = 518 B
const LEN_TO_EBITS_PTR = LEN_TO_SYM_PTR + 260 * 2; // u8[259] = 259 B
const DIST_TO_SYM_PTR = LEN_TO_EBITS_PTR + 264; // u8[32769]
const DIST_TO_EBITS_PTR = DIST_TO_SYM_PTR + 32776; // u8[32769]
const BUCKET_LENS_PTR = (DIST_TO_EBITS_PTR + 32776 + 3) & ~3; // u16[32]
const PROBE_PTR = BUCKET_LENS_PTR + 64; // i32[16]
const RAW_BASE_PTR = (PROBE_PTR + 64 + 7) & ~7; // dynamic stream region starts here

/**
 * Compile the WASM module once at import time (< 2ms).
 */
function buildWasmModule(): WebAssembly.Module {
  // Signatures:
  // type 0: resetHead() -> void
  // type 1: warmAndFindMatchesBT3(rawPtr, rle1Ptr, rleBppPtr, n, bpp, warmStart, bStart, bEnd, maxDepth, numProbes) -> i32 mCount
  // type 2: prepareRun258(B) -> void
  // type 3: optimizeChunkDP(rawPtr, bStart, B, effFullSublen, numBuckets, minLitCost: f64) -> void
  const typePayload: number[] = [];
  pushUleb(typePayload, 4);
  // type 0
  typePayload.push(0x60, 0, 0);
  // type 1: 10 i32 -> 1 i32
  typePayload.push(0x60, 10, ...Array(10).fill(VAL_I32), 1, VAL_I32);
  // type 2: 1 i32 -> 0
  typePayload.push(0x60, 1, VAL_I32, 0);
  // type 3: 5 i32 + 1 f64 -> 0
  typePayload.push(0x60, 6, VAL_I32, VAL_I32, VAL_I32, VAL_I32, VAL_I32, VAL_F64, 0);

  // Import env.mem (memory min 400 pages = 25.6MB, no max)
  const importPayload: number[] = [];
  pushUleb(importPayload, 1);
  pushStr(importPayload, 'env');
  pushStr(importPayload, 'mem');
  importPayload.push(0x02, 0x00);
  pushUleb(importPayload, 400);

  const funcPayload: number[] = [];
  pushUleb(funcPayload, 4);
  funcPayload.push(0, 1, 2, 3);

  const exportPayload: number[] = [];
  pushUleb(exportPayload, 4);
  pushStr(exportPayload, 'resetHead');
  exportPayload.push(0x00, 0);
  pushStr(exportPayload, 'findMatches');
  exportPayload.push(0x00, 1);
  pushStr(exportPayload, 'prepareRun258');
  exportPayload.push(0x00, 2);
  pushStr(exportPayload, 'optimizeDP');
  exportPayload.push(0x00, 3);

  // ---- Function 0: resetHead() ----
  const f0 = new CodeEmit();
  {
    const i = 0;
    f0.i32(0);
    f0.set(i);
    f0.block(() => {
      f0.loop(() => {
        f0.get(i);
        f0.i32(BT_HEAD_SIZE * 4);
        f0.op(OP.i32_ge_u);
        f0.brIf(1);
        f0.get(i);
        f0.i32(-1);
        f0.store32(BT_HEAD_PTR);
        f0.get(i);
        f0.i32(4);
        f0.op(OP.i32_add);
        f0.set(i);
        f0.br(0);
      });
    });
    f0.i32(0);
    f0.set(i);
    f0.block(() => {
      f0.loop(() => {
        f0.get(i);
        f0.i32(HC3_HEAD_SIZE * 4);
        f0.op(OP.i32_ge_u);
        f0.brIf(1);
        f0.get(i);
        f0.i32(-1);
        f0.store32(HC3_HEAD_PTR);
        f0.get(i);
        f0.i32(4);
        f0.op(OP.i32_add);
        f0.set(i);
        f0.br(0);
      });
    });
  }

  // ---- Function 1: findMatches(...) ----
  // Params: 0:rawPtr, 1:rle1Ptr, 2:rleBppPtr, 3:n, 4:bpp, 5:warmStart, 6:bStart, 7:bEnd, 8:maxDepth, 9:numProbes
  const f1 = new CodeEmit();
  {
    const rawPtr = 0, rle1Ptr = 1, rleBppPtr = 2, n = 3, bpp = 4;
    const warmStart = 5, bStart = 6, bEnd = 7, maxDepth = 8, numProbes = 9;
    // Locals (i32): 10..40 (31 locals)
    const p = 10, B = 11, rel = 12, mCount = 13, maxLen = 14, rl = 15;
    const inLongRle1 = 16, bppLen = 17, inLongRleBpp = 18, inLongPer = 19, bestLen = 20;
    const b0 = 21, b1 = 22, b2 = 23, pd = 24, cur = 25, l = 26;
    const h = 27, minPos = 28, treeMax = 29, ptr0 = 30, ptr1 = 31;
    const len0 = 32, len1 = 33, depth = 34, effDepth = 35, emitL = 36, pi = 37;
    const b3 = 38, hcDepth = 39, h3 = 40;

    const emitMatch = (lenLocal: number, distExpr: () => void) => {
      f1.get(mCount);
      f1.i32(MAX_MATCHES);
      f1.op(OP.i32_lt_s);
      f1.if_(() => {
        f1.get(mCount);
        f1.i32(1);
        f1.op(OP.i32_shl);
        f1.get(lenLocal);
        f1.store16(MLEN_PTR);
        f1.get(mCount);
        f1.i32(1);
        f1.op(OP.i32_shl);
        distExpr();
        f1.store16(MDIST_PTR);
        f1.get(mCount);
        f1.i32(1);
        f1.op(OP.i32_add);
        f1.set(mCount);
      });
    };

    const rawAt = (idxExpr: () => void) => {
      f1.get(rawPtr);
      idxExpr();
      f1.op(OP.i32_add);
      f1.load8u(0);
    };

    // Optional warmup loop: for (p = warmStart; p < bStart; p++)
    f1.get(warmStart);
    f1.get(bStart);
    f1.op(OP.i32_lt_s);
    f1.if_(() => {
      f1.get(warmStart);
      f1.set(p);
      f1.block(() => {
        f1.loop(() => {
          f1.get(p);
          f1.get(bStart);
          f1.op(OP.i32_ge_s);
          f1.brIf(1);
          f1.get(p);
          f1.i32(2);
          f1.op(OP.i32_add);
          f1.get(n);
          f1.op(OP.i32_ge_s);
          f1.brIf(1);

          f1.block(() => {
            // Skip interior of long RLE1
            f1.get(p);
            f1.i32(0);
            f1.op(OP.i32_gt_s);
            f1.if_(() => {
              f1.get(p);
              f1.i32(127);
              f1.op(OP.i32_and);
              f1.i32(0);
              f1.op(OP.i32_ne);
              f1.if_(() => {
                f1.get(rle1Ptr);
                f1.get(p);
                f1.i32(1);
                f1.op(OP.i32_shl);
                f1.op(OP.i32_add);
                f1.load16u(0);
                f1.i32(258);
                f1.op(OP.i32_ge_s);
                f1.if_(() => {
                  rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_sub); });
                  rawAt(() => f1.get(p));
                  f1.op(OP.i32_eq);
                  f1.brIf(3);
                });
                f1.get(rleBppPtr);
                f1.i32(0);
                f1.op(OP.i32_ne);
                f1.if_(() => {
                  f1.get(p);
                  f1.get(bpp);
                  f1.op(OP.i32_ge_s);
                  f1.if_(() => {
                    f1.get(rleBppPtr);
                    f1.get(p);
                    f1.get(bpp);
                    f1.op(OP.i32_sub);
                    f1.i32(1);
                    f1.op(OP.i32_shl);
                    f1.op(OP.i32_add);
                    f1.load16u(0);
                    f1.i32(258);
                    f1.op(OP.i32_ge_s);
                    f1.brIf(4);
                  });
                });
              });
            });

            // Warmup HC3
            rawAt(() => f1.get(p));
            f1.i32(14);
            f1.op(OP.i32_shl);
            rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_add); });
            f1.i32(7);
            f1.op(OP.i32_shl);
            f1.op(OP.i32_xor);
            rawAt(() => { f1.get(p); f1.i32(2); f1.op(OP.i32_add); });
            f1.op(OP.i32_xor);
            f1.i32(-1640531527);
            f1.op(OP.i32_mul);
            f1.i32(16);
            f1.op(OP.i32_shr_u);
            f1.i32(2);
            f1.op(OP.i32_shl);
            f1.set(h3);

            f1.get(h3);
            f1.load32(HC3_HEAD_PTR);
            f1.set(cur);
            f1.get(h3);
            f1.get(p);
            f1.store32(HC3_HEAD_PTR);
            f1.get(p);
            f1.i32(32767);
            f1.op(OP.i32_and);
            f1.i32(2);
            f1.op(OP.i32_shl);
            f1.get(cur);
            f1.store32(HC3_PREV_PTR);

            // Warmup BT4 if p + 3 < n
            f1.get(p);
            f1.i32(3);
            f1.op(OP.i32_add);
            f1.get(n);
            f1.op(OP.i32_lt_s);
            f1.if_(() => {
              rawAt(() => f1.get(p));
              f1.i32(18);
              f1.op(OP.i32_shl);
              rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_add); });
              f1.i32(12);
              f1.op(OP.i32_shl);
              f1.op(OP.i32_xor);
              rawAt(() => { f1.get(p); f1.i32(2); f1.op(OP.i32_add); });
              f1.i32(6);
              f1.op(OP.i32_shl);
              f1.op(OP.i32_xor);
              rawAt(() => { f1.get(p); f1.i32(3); f1.op(OP.i32_add); });
              f1.op(OP.i32_xor);
              f1.i32(-1640531527); // 2654435761 | 0
              f1.op(OP.i32_mul);
              f1.i32(12);
              f1.op(OP.i32_shr_u);
              f1.i32(2);
              f1.op(OP.i32_shl);
              f1.set(h);

              f1.get(h);
              f1.load32(BT_HEAD_PTR);
              f1.set(cur);
              f1.get(h);
              f1.get(p);
              f1.store32(BT_HEAD_PTR);

              f1.get(p);
              f1.i32(32767);
              f1.op(OP.i32_sub);
              f1.tee(minPos);
              f1.i32(0);
              f1.op(OP.i32_lt_s);
              f1.if_(() => { f1.i32(0); f1.set(minPos); });

              f1.get(n);
              f1.get(p);
              f1.op(OP.i32_sub);
              f1.tee(treeMax);
              f1.i32(258);
              f1.op(OP.i32_gt_s);
              f1.if_(() => { f1.i32(258); f1.set(treeMax); });

              f1.get(p);
              f1.i32(32767);
              f1.op(OP.i32_and);
              f1.i32(3);
              f1.op(OP.i32_shl);
              f1.tee(ptr1);
              f1.i32(4);
              f1.op(OP.i32_add);
              f1.set(ptr0);
              f1.i32(0);
              f1.set(len0);
              f1.i32(0);
              f1.set(len1);
              f1.i32(0);
              f1.set(depth);

              f1.block(() => {
                f1.loop(() => {
                  f1.get(cur);
                  f1.get(minPos);
                  f1.op(OP.i32_lt_s);
                  f1.if_(() => {
                    f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                    f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                    f1.br(2);
                  });
                  f1.get(depth);
                  f1.i32(8);
                  f1.op(OP.i32_ge_s);
                  f1.if_(() => {
                    f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                    f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                    f1.br(2);
                  });
                  f1.get(depth); f1.i32(1); f1.op(OP.i32_add); f1.set(depth);

                  f1.get(len0);
                  f1.get(len1);
                  f1.op(OP.i32_lt_s);
                  f1.if_(() => { f1.get(len0); f1.set(l); }, () => { f1.get(len1); f1.set(l); });

                  f1.block(() => {
                    f1.loop(() => {
                      f1.get(l); f1.get(treeMax); f1.op(OP.i32_ge_s); f1.brIf(1);
                      rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                      rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                      f1.op(OP.i32_ne);
                      f1.brIf(1);
                      f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                      f1.br(0);
                    });
                  });

                  f1.get(l);
                  f1.get(treeMax);
                  f1.op(OP.i32_eq);
                  f1.if_(() => {
                    f1.get(treeMax);
                    f1.i32(258);
                    f1.op(OP.i32_eq);
                    f1.if_(() => {
                      f1.get(ptr1);
                      f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl);
                      f1.load32(BT_SON_PTR);
                      f1.store32(BT_SON_PTR);
                      f1.get(ptr0);
                      f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl); f1.i32(4); f1.op(OP.i32_add);
                      f1.load32(BT_SON_PTR);
                      f1.store32(BT_SON_PTR);
                    }, () => {
                      f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                      f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                    });
                    f1.br(2);
                  });

                  rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                  rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                  f1.op(OP.i32_lt_u);
                  f1.if_(() => {
                    f1.get(ptr1); f1.get(cur); f1.store32(BT_SON_PTR);
                    f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl); f1.i32(4); f1.op(OP.i32_add);
                    f1.tee(ptr1);
                    f1.load32(BT_SON_PTR);
                    f1.set(cur);
                    f1.get(l); f1.set(len1);
                  }, () => {
                    f1.get(ptr0); f1.get(cur); f1.store32(BT_SON_PTR);
                    f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl);
                    f1.tee(ptr0);
                    f1.load32(BT_SON_PTR);
                    f1.set(cur);
                    f1.get(l); f1.set(len0);
                  });
                  f1.br(0);
                });
              });
            });
          });

          f1.get(p); f1.i32(1); f1.op(OP.i32_add); f1.set(p);
          f1.br(0);
        });
      });
    });

    // Main chunk loop: for (rel = 0; rel < B; rel++)
    f1.get(bEnd);
    f1.get(bStart);
    f1.op(OP.i32_sub);
    f1.set(B);
    f1.i32(0);
    f1.set(mCount);
    f1.i32(0);
    f1.set(rel);

    f1.block(() => {
      f1.loop(() => {
        f1.get(rel); f1.get(B); f1.op(OP.i32_ge_s); f1.brIf(1);

        // chunkMatchStart[rel] = mCount
        f1.get(rel); f1.i32(2); f1.op(OP.i32_shl);
        f1.get(mCount);
        f1.store32(MSTART_PTR);

        f1.get(bStart); f1.get(rel); f1.op(OP.i32_add); f1.set(p);
        f1.get(B); f1.get(rel); f1.op(OP.i32_sub);
        f1.tee(maxLen);
        f1.i32(258);
        f1.op(OP.i32_gt_s);
        f1.if_(() => { f1.i32(258); f1.set(maxLen); });

        f1.block(() => {
          f1.get(maxLen); f1.i32(3); f1.op(OP.i32_lt_s); f1.brIf(0);

          // rl = rle1[p]
          f1.get(rle1Ptr); f1.get(p); f1.i32(1); f1.op(OP.i32_shl); f1.op(OP.i32_add); f1.load16u(0);
          f1.set(rl);

          // inLongRle1 = rl >= maxLen && p > 0 && raw[p-1] === raw[p]
          f1.i32(0); f1.set(inLongRle1);
          f1.get(rl); f1.get(maxLen); f1.op(OP.i32_ge_s);
          f1.if_(() => {
            f1.get(p); f1.i32(0); f1.op(OP.i32_gt_s);
            f1.if_(() => {
              rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_sub); });
              rawAt(() => f1.get(p));
              f1.op(OP.i32_eq);
              f1.if_(() => {
                f1.i32(1); f1.set(inLongRle1);
                emitMatch(maxLen, () => f1.i32(1));
                f1.get(p); f1.i32(127); f1.op(OP.i32_and); f1.brIf(3);
              });
            });
          });

          // bppLen = (rleBppPtr !== 0 && p >= bpp) ? min(maxLen, rleBpp[p - bpp]) : 0
          f1.i32(0); f1.set(bppLen);
          f1.get(rleBppPtr); f1.i32(0); f1.op(OP.i32_ne);
          f1.if_(() => {
            f1.get(p); f1.get(bpp); f1.op(OP.i32_ge_s);
            f1.if_(() => {
              f1.get(rleBppPtr);
              f1.get(p); f1.get(bpp); f1.op(OP.i32_sub); f1.i32(1); f1.op(OP.i32_shl);
              f1.op(OP.i32_add);
              f1.load16u(0);
              f1.tee(bppLen);
              f1.get(maxLen);
              f1.op(OP.i32_gt_s);
              f1.if_(() => { f1.get(maxLen); f1.set(bppLen); });
            });
          });

          rawAt(() => f1.get(p)); f1.set(b0);
          rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_add); }); f1.set(b1);
          rawAt(() => { f1.get(p); f1.i32(2); f1.op(OP.i32_add); }); f1.set(b2);

          // inLongRleBpp = !inLongRle1 && bppLen >= maxLen
          f1.i32(0); f1.set(inLongRleBpp);
          f1.get(inLongRle1); f1.op(OP.i32_eqz);
          f1.if_(() => {
            f1.get(bppLen); f1.get(maxLen); f1.op(OP.i32_ge_s);
            f1.if_(() => {
              f1.i32(1); f1.set(inLongRleBpp);
              f1.get(bpp); f1.set(bestLen); // reuse bestLen temporarily as bestPd!
              f1.i32(2); f1.set(pd);
              f1.block(() => {
                f1.loop(() => {
                  f1.get(pd); f1.get(bpp); f1.op(OP.i32_ge_s); f1.brIf(1);
                  f1.get(p); f1.get(pd); f1.op(OP.i32_ge_s);
                  f1.if_(() => {
                    rawAt(() => { f1.get(p); f1.get(pd); f1.op(OP.i32_sub); }); f1.get(b0); f1.op(OP.i32_eq);
                    f1.if_(() => {
                      rawAt(() => { f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.i32(1); f1.op(OP.i32_add); }); f1.get(b1); f1.op(OP.i32_eq);
                      f1.if_(() => {
                        rawAt(() => { f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.i32(2); f1.op(OP.i32_add); }); f1.get(b2); f1.op(OP.i32_eq);
                        f1.if_(() => {
                          rawAt(() => { f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.get(maxLen); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_sub); });
                          rawAt(() => { f1.get(p); f1.get(maxLen); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_sub); });
                          f1.op(OP.i32_eq);
                          f1.if_(() => {
                            f1.i32(3); f1.set(l);
                            f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.set(cur);
                            f1.block(() => {
                              f1.loop(() => {
                                f1.get(l); f1.get(maxLen); f1.op(OP.i32_ge_s); f1.brIf(1);
                                rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                                rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                                f1.op(OP.i32_ne); f1.brIf(1);
                                f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                                f1.br(0);
                              });
                            });
                            f1.get(l); f1.get(maxLen); f1.op(OP.i32_eq);
                            f1.if_(() => { f1.get(pd); f1.set(bestLen); f1.br(7); });
                          });
                        });
                      });
                    });
                  });
                  f1.get(pd); f1.i32(1); f1.op(OP.i32_add); f1.set(pd);
                  f1.br(0);
                });
              });
              emitMatch(maxLen, () => f1.get(bestLen));
              f1.get(p); f1.i32(127); f1.op(OP.i32_and); f1.brIf(2);
            });
          });

          f1.get(inLongRle1); f1.get(inLongRleBpp); f1.op(OP.i32_or); f1.set(inLongPer);
          f1.get(inLongPer);
          f1.if_(
            () => { f1.get(maxLen); f1.set(bestLen); },
            () => {
              f1.i32(2); f1.set(bestLen);
              f1.get(rl); f1.i32(3); f1.op(OP.i32_ge_s);
              f1.if_(() => {
                f1.get(p); f1.i32(0); f1.op(OP.i32_gt_s);
                f1.if_(() => {
                  rawAt(() => { f1.get(p); f1.i32(1); f1.op(OP.i32_sub); });
                  f1.get(b0);
                  f1.op(OP.i32_eq);
                  f1.if_(() => {
                    f1.get(rl); f1.get(maxLen); f1.op(OP.i32_lt_s);
                    f1.if_(() => { f1.get(rl); f1.set(l); }, () => { f1.get(maxLen); f1.set(l); });
                    emitMatch(l, () => f1.i32(1));
                    f1.get(l); f1.set(bestLen);
                  });
                });
              });
            },
          );

          f1.get(p); f1.i32(2); f1.op(OP.i32_add); f1.get(n); f1.op(OP.i32_ge_s); f1.brIf(0);

          // Check pd = 2..4 when !inLongPer
          f1.get(inLongPer); f1.op(OP.i32_eqz);
          f1.if_(() => {
            f1.i32(2); f1.set(pd);
            f1.block(() => {
              f1.loop(() => {
                f1.get(pd); f1.i32(4); f1.op(OP.i32_gt_s); f1.brIf(1);
                f1.get(pd); f1.get(bpp); f1.op(OP.i32_eq);
                f1.if_(
                  () => {
                    f1.get(bppLen); f1.i32(3); f1.op(OP.i32_ge_s);
                    f1.if_(() => {
                      f1.get(bppLen); f1.get(bestLen); f1.op(OP.i32_gt_s);
                      f1.if_(() => {
                        f1.get(bppLen); f1.set(bestLen);
                        emitMatch(bppLen, () => f1.get(bpp));
                        f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_eq); f1.brIf(4);
                      });
                    });
                  },
                  () => {
                    f1.get(p); f1.get(pd); f1.op(OP.i32_ge_s);
                    f1.if_(() => {
                      f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.set(cur);
                      rawAt(() => f1.get(cur)); f1.get(b0); f1.op(OP.i32_eq);
                      f1.if_(() => {
                        rawAt(() => { f1.get(cur); f1.i32(1); f1.op(OP.i32_add); }); f1.get(b1); f1.op(OP.i32_eq);
                        f1.if_(() => {
                          rawAt(() => { f1.get(cur); f1.i32(2); f1.op(OP.i32_add); }); f1.get(b2); f1.op(OP.i32_eq);
                          f1.if_(() => {
                            f1.i32(0); f1.set(l); // flag pass
                            f1.get(bestLen); f1.i32(3); f1.op(OP.i32_lt_s);
                            f1.if_(() => { f1.i32(1); f1.set(l); }, () => {
                              rawAt(() => { f1.get(cur); f1.get(bestLen); f1.op(OP.i32_add); });
                              rawAt(() => { f1.get(p); f1.get(bestLen); f1.op(OP.i32_add); });
                              f1.op(OP.i32_eq);
                              f1.if_(() => { f1.i32(1); f1.set(l); });
                            });
                            f1.get(l);
                            f1.if_(() => {
                              f1.i32(3); f1.set(l);
                              f1.block(() => {
                                f1.loop(() => {
                                  f1.get(l); f1.get(maxLen); f1.op(OP.i32_ge_s); f1.brIf(1);
                                  rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                                  rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                                  f1.op(OP.i32_ne); f1.brIf(1);
                                  f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                                  f1.br(0);
                                });
                              });
                              f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                              f1.if_(() => {
                                f1.get(l); f1.set(bestLen);
                                emitMatch(l, () => f1.get(pd));
                                f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_eq); f1.brIf(8);
                              });
                            });
                          });
                        });
                      });
                    });
                  },
                );
                f1.get(pd); f1.i32(1); f1.op(OP.i32_add); f1.set(pd);
                f1.br(0);
              });
            });
          });

          f1.get(p); f1.i32(32767); f1.op(OP.i32_sub); f1.tee(minPos);
          f1.i32(0); f1.op(OP.i32_lt_s); f1.if_(() => { f1.i32(0); f1.set(minPos); });

          // HC3 lookup & insert (catches closest len == 3 quickly before BT4)
          f1.get(b0); f1.i32(14); f1.op(OP.i32_shl);
          f1.get(b1); f1.i32(7); f1.op(OP.i32_shl);
          f1.op(OP.i32_xor);
          f1.get(b2);
          f1.op(OP.i32_xor);
          f1.i32(-1640531527);
          f1.op(OP.i32_mul);
          f1.i32(16);
          f1.op(OP.i32_shr_u);
          f1.i32(2);
          f1.op(OP.i32_shl);
          f1.set(h3);

          f1.get(h3); f1.load32(HC3_HEAD_PTR); f1.set(cur);
          f1.get(h3); f1.get(p); f1.store32(HC3_HEAD_PTR);
          f1.get(p); f1.i32(32767); f1.op(OP.i32_and); f1.i32(2); f1.op(OP.i32_shl);
          f1.get(cur);
          f1.store32(HC3_PREV_PTR);

          f1.get(bestLen); f1.i32(3); f1.op(OP.i32_lt_s);
          f1.if_(() => {
            f1.get(maxDepth); f1.i32(32); f1.op(OP.i32_le_s);
            f1.if_(() => { f1.i32(2); f1.set(effDepth); }, () => { f1.i32(4); f1.set(effDepth); });
            f1.i32(0); f1.set(hcDepth);
            f1.block(() => {
              f1.loop(() => {
                f1.get(cur); f1.get(minPos); f1.op(OP.i32_lt_s); f1.brIf(1);
                f1.get(hcDepth); f1.get(effDepth); f1.op(OP.i32_ge_s); f1.brIf(1);
                f1.get(hcDepth); f1.i32(1); f1.op(OP.i32_add); f1.set(hcDepth);
                rawAt(() => f1.get(cur)); f1.get(b0); f1.op(OP.i32_eq);
                f1.if_(() => {
                  rawAt(() => { f1.get(cur); f1.i32(1); f1.op(OP.i32_add); }); f1.get(b1); f1.op(OP.i32_eq);
                  f1.if_(() => {
                    rawAt(() => { f1.get(cur); f1.i32(2); f1.op(OP.i32_add); }); f1.get(b2); f1.op(OP.i32_eq);
                    f1.if_(() => {
                      f1.i32(3); f1.set(l);
                      f1.block(() => {
                        f1.loop(() => {
                          f1.get(l); f1.get(maxLen); f1.op(OP.i32_ge_s); f1.brIf(1);
                          rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                          rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                          f1.op(OP.i32_ne); f1.brIf(1);
                          f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                          f1.br(0);
                        });
                      });
                      f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                      f1.if_(() => {
                        f1.get(l); f1.set(bestLen);
                        emitMatch(l, () => { f1.get(p); f1.get(cur); f1.op(OP.i32_sub); });
                      });
                      f1.br(4);
                    });
                  });
                });
                f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(2); f1.op(OP.i32_shl);
                f1.load32(HC3_PREV_PTR);
                f1.set(cur);
                f1.br(0);
              });
            });
          });

          // BT4 lookup & insert (requires maxLen >= 4, which also guarantees p + 3 < n)
          f1.get(maxLen); f1.i32(4); f1.op(OP.i32_ge_s);
          f1.if_(() => {
            rawAt(() => { f1.get(p); f1.i32(3); f1.op(OP.i32_add); }); f1.set(b3);
            f1.get(b0); f1.i32(18); f1.op(OP.i32_shl);
            f1.get(b1); f1.i32(12); f1.op(OP.i32_shl);
            f1.op(OP.i32_xor);
            f1.get(b2); f1.i32(6); f1.op(OP.i32_shl);
            f1.op(OP.i32_xor);
            f1.get(b3);
            f1.op(OP.i32_xor);
            f1.i32(-1640531527);
            f1.op(OP.i32_mul);
            f1.i32(12);
            f1.op(OP.i32_shr_u);
            f1.i32(2);
            f1.op(OP.i32_shl);
            f1.set(h);

            f1.get(h); f1.load32(BT_HEAD_PTR); f1.set(cur);
            f1.get(h); f1.get(p); f1.store32(BT_HEAD_PTR);

            f1.get(n); f1.get(p); f1.op(OP.i32_sub); f1.tee(treeMax);
            f1.i32(258); f1.op(OP.i32_gt_s); f1.if_(() => { f1.i32(258); f1.set(treeMax); });

            f1.get(p); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl);
            f1.tee(ptr1);
            f1.i32(4); f1.op(OP.i32_add); f1.set(ptr0);
            f1.i32(0); f1.set(len0);
            f1.i32(0); f1.set(len1);
            f1.i32(0); f1.set(depth);

            f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_eq);
            f1.if_(() => { f1.i32(4); f1.set(effDepth); }, () => { f1.get(maxDepth); f1.set(effDepth); });

            f1.block(() => {
              f1.loop(() => {
                f1.get(cur); f1.get(minPos); f1.op(OP.i32_lt_s);
                f1.if_(() => {
                  f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                  f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                  f1.br(2);
                });
                f1.get(depth); f1.get(effDepth); f1.op(OP.i32_ge_s);
                f1.if_(() => {
                  f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                  f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                  f1.br(2);
                });
                f1.get(depth); f1.i32(1); f1.op(OP.i32_add); f1.set(depth);

                f1.get(len0); f1.get(len1); f1.op(OP.i32_lt_s);
                f1.if_(() => { f1.get(len0); f1.set(l); }, () => { f1.get(len1); f1.set(l); });

                f1.block(() => {
                  f1.loop(() => {
                    f1.get(l); f1.get(treeMax); f1.op(OP.i32_ge_s); f1.brIf(1);
                    rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                    rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                    f1.op(OP.i32_ne); f1.brIf(1);
                    f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                    f1.br(0);
                  });
                });

                f1.get(l); f1.get(maxLen); f1.op(OP.i32_lt_s);
                f1.if_(() => { f1.get(l); f1.set(emitL); }, () => { f1.get(maxLen); f1.set(emitL); });

                f1.get(emitL); f1.i32(3); f1.op(OP.i32_ge_s);
                f1.if_(() => {
                  f1.get(emitL); f1.get(bestLen); f1.op(OP.i32_gt_s);
                  f1.if_(() => {
                    f1.get(emitL); f1.set(bestLen);
                    emitMatch(emitL, () => { f1.get(p); f1.get(cur); f1.op(OP.i32_sub); });
                  });
                });

                f1.get(l); f1.get(treeMax); f1.op(OP.i32_eq);
                f1.if_(() => {
                  f1.get(treeMax); f1.i32(258); f1.op(OP.i32_eq);
                  f1.if_(() => {
                    f1.get(ptr1);
                    f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl);
                    f1.load32(BT_SON_PTR);
                    f1.store32(BT_SON_PTR);
                    f1.get(ptr0);
                    f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl); f1.i32(4); f1.op(OP.i32_add);
                    f1.load32(BT_SON_PTR);
                    f1.store32(BT_SON_PTR);
                  }, () => {
                    f1.get(ptr0); f1.i32(-1); f1.store32(BT_SON_PTR);
                    f1.get(ptr1); f1.i32(-1); f1.store32(BT_SON_PTR);
                  });
                  f1.br(2);
                });

                rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                f1.op(OP.i32_lt_u);
                f1.if_(() => {
                  f1.get(ptr1); f1.get(cur); f1.store32(BT_SON_PTR);
                  f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl); f1.i32(4); f1.op(OP.i32_add);
                  f1.tee(ptr1);
                  f1.load32(BT_SON_PTR);
                  f1.set(cur);
                  f1.get(l); f1.set(len1);
                }, () => {
                  f1.get(ptr0); f1.get(cur); f1.store32(BT_SON_PTR);
                  f1.get(cur); f1.i32(32767); f1.op(OP.i32_and); f1.i32(3); f1.op(OP.i32_shl);
                  f1.tee(ptr0);
                  f1.load32(BT_SON_PTR);
                  f1.set(cur);
                  f1.get(l); f1.set(len0);
                });
                f1.br(0);
              });
            });
          });

          // probeDists
          f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_lt_s);
          f1.if_(() => {
            f1.get(numProbes); f1.i32(0); f1.op(OP.i32_gt_s);
            f1.if_(() => {
              f1.i32(0); f1.set(pi);
              f1.block(() => {
                f1.loop(() => {
                  f1.get(pi); f1.get(numProbes); f1.op(OP.i32_ge_s); f1.brIf(1);
                  f1.get(pi); f1.i32(2); f1.op(OP.i32_shl); f1.load32(PROBE_PTR); f1.set(pd);
                  f1.get(pd); f1.get(p); f1.op(OP.i32_gt_s); f1.brIf(1);
                  f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.set(cur);
                  rawAt(() => f1.get(cur)); f1.get(b0); f1.op(OP.i32_eq);
                  f1.if_(() => {
                    rawAt(() => { f1.get(cur); f1.i32(1); f1.op(OP.i32_add); }); f1.get(b1); f1.op(OP.i32_eq);
                    f1.if_(() => {
                      rawAt(() => { f1.get(cur); f1.i32(2); f1.op(OP.i32_add); }); f1.get(b2); f1.op(OP.i32_eq);
                      f1.if_(() => {
                        rawAt(() => { f1.get(cur); f1.get(bestLen); f1.op(OP.i32_add); });
                        rawAt(() => { f1.get(p); f1.get(bestLen); f1.op(OP.i32_add); });
                        f1.op(OP.i32_eq);
                        f1.if_(() => {
                          f1.i32(3); f1.set(l);
                          f1.block(() => {
                            f1.loop(() => {
                              f1.get(l); f1.get(maxLen); f1.op(OP.i32_ge_s); f1.brIf(1);
                              rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
                              rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
                              f1.op(OP.i32_ne); f1.brIf(1);
                              f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
                              f1.br(0);
                            });
                          });
                          f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                          f1.if_(() => {
                            f1.get(l); f1.set(bestLen);
                            emitMatch(l, () => f1.get(pd));
                            f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_eq); f1.brIf(6);
                          });
                        });
                      });
                    });
                  });
                  f1.get(pi); f1.i32(1); f1.op(OP.i32_add); f1.set(pi);
                  f1.br(0);
                });
              });
            });
          });
        });

        f1.get(rel); f1.i32(1); f1.op(OP.i32_add); f1.set(rel);
        f1.br(0);
      });
    });

    f1.get(B); f1.i32(2); f1.op(OP.i32_shl); f1.get(mCount); f1.store32(MSTART_PTR);
    f1.get(mCount);
  }

  // ---- Function 2: prepareRun258(B) ----
  const f2 = new CodeEmit();
  {
    const B = 0;
    const rel = 1, ms = 2, me = 3, d = 4;
    f2.get(B); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
    f2.get(B); f2.i32(0); f2.store8(RUN258_DIST_PTR);
    f2.get(B); f2.i32(1); f2.op(OP.i32_sub); f2.set(rel);
    f2.block(() => {
      f2.loop(() => {
        f2.get(rel); f2.i32(0); f2.op(OP.i32_lt_s); f2.brIf(1);
        f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.load32(MSTART_PTR); f2.set(ms);
        f2.get(rel); f2.i32(1); f2.op(OP.i32_add); f2.i32(2); f2.op(OP.i32_shl); f2.load32(MSTART_PTR); f2.set(me);

        f2.i32(0); f2.set(d);
        f2.get(me); f2.get(ms); f2.op(OP.i32_sub); f2.i32(1); f2.op(OP.i32_eq);
        f2.if_(() => {
          f2.get(ms); f2.i32(1); f2.op(OP.i32_shl); f2.load16u(MLEN_PTR); f2.i32(258); f2.op(OP.i32_eq);
          f2.if_(() => {
            f2.get(ms); f2.i32(1); f2.op(OP.i32_shl); f2.load16u(MDIST_PTR); f2.tee(d);
            f2.i32(4); f2.op(OP.i32_le_s);
            f2.if_(
              () => {
                f2.get(rel); f2.get(d); f2.store8(RUN258_DIST_PTR);
                f2.get(rel); f2.i32(2); f2.op(OP.i32_shl);
                f2.get(rel); f2.i32(1); f2.op(OP.i32_add); f2.load8u(RUN258_DIST_PTR);
                f2.get(d);
                f2.op(OP.i32_eq);
                f2.if_(
                  () => {
                    f2.get(rel); f2.i32(1); f2.op(OP.i32_add); f2.i32(2); f2.op(OP.i32_shl);
                    f2.load32(RUN258_LEN_PTR); f2.i32(1); f2.op(OP.i32_add); f2.set(ms);
                  },
                  () => { f2.i32(1); f2.set(ms); },
                );
                f2.get(ms);
                f2.store32(RUN258_LEN_PTR);
              },
              () => {
                f2.get(rel); f2.i32(0); f2.store8(RUN258_DIST_PTR);
                f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
              },
            );
          }, () => {
            f2.get(rel); f2.i32(0); f2.store8(RUN258_DIST_PTR);
            f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
          });
        }, () => {
          f2.get(rel); f2.i32(0); f2.store8(RUN258_DIST_PTR);
          f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
        });

        f2.get(rel); f2.i32(1); f2.op(OP.i32_sub); f2.set(rel);
        f2.br(0);
      });
    });
  }

  // ---- Function 3: optimizeDP(rawPtr, bStart, B, effFullSublen, numBuckets, minLitCost) ----
  const f3 = new CodeEmit();
  {
    const rawPtr = 0, bStart = 1, B = 2, effFullSublen = 3, numBuckets = 4, minLitCost = 5;
    // Locals i32: 6..25, f64: 26..33
    const rel = 6, rLen = 7, d0 = 8, q = 9, endHead = 10, E = 11, k = 12, steps = 13, qDest = 14;
    const ms = 15, me = 16, lastLen = 17, lastDist = 18, prevL = 19, m = 20, lMax = 21, d = 22;
    const l = 23, denseEnd = 24, bi = 25;
    const base = 26, cLit = 27, dc = 28, c = 29, c258 = 30, c257 = 31, c3 = 32;

    const relaxEdge = (posExpr: () => void, costLocal: number, lenExpr: () => void, distExpr: () => void, clearJump: boolean) => {
      f3.get(costLocal);
      posExpr(); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DP_COST_PTR);
      f3.op(OP.f64_lt);
      f3.if_(() => {
        posExpr(); f3.i32(3); f3.op(OP.i32_shl); f3.get(costLocal); f3.storeF64(DP_COST_PTR);
        posExpr(); f3.i32(1); f3.op(OP.i32_shl); lenExpr(); f3.store16(BACK_LEN_PTR);
        posExpr(); f3.i32(1); f3.op(OP.i32_shl); distExpr(); f3.store16(BACK_DIST_PTR);
        if (clearJump) {
          posExpr(); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(BACK_JUMP_PTR);
        }
      });
    };

    const distCostExpr = (dExpr: () => void) => {
      // distCost[DIST_TO_SYM[d]] + DIST_TO_EBITS[d]
      dExpr(); f3.load8u(DIST_TO_SYM_PTR); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DIST_COST_PTR);
      dExpr(); f3.load8u(DIST_TO_EBITS_PTR); f3.op(OP.f64_convert_i32_s);
      f3.op(OP.f64_add);
    };

    // Init dpCost[0..B] = 1e30, backJump[0..B] = 0
    f3.i32(0); f3.set(rel);
    f3.block(() => {
      f3.loop(() => {
        f3.get(rel); f3.get(B); f3.op(OP.i32_gt_s); f3.brIf(1);
        f3.get(rel); f3.i32(3); f3.op(OP.i32_shl); f3.f64(1e30); f3.storeF64(DP_COST_PTR);
        f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(BACK_JUMP_PTR);
        f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.set(rel);
        f3.br(0);
      });
    });
    f3.i32(0); f3.f64(0.0); f3.storeF64(DP_COST_PTR);

    f3.i32(0); f3.set(rel);
    f3.block(() => {
      f3.loop(() => {
        f3.get(rel); f3.get(B); f3.op(OP.i32_ge_s); f3.brIf(1);

        f3.block(() => {
          // Run258 plateau skip
          f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.load32(RUN258_LEN_PTR); f3.tee(rLen);
          f3.i32(780); f3.op(OP.i32_ge_s);
          f3.if_(() => {
            f3.get(rel); f3.load8u(RUN258_DIST_PTR); f3.set(d0);
            distCostExpr(() => f3.get(d0)); f3.set(dc);
            f3.get(dc); f3.i32(258 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c258);
            f3.get(dc); f3.i32(257 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c257);
            f3.get(dc); f3.i32(3 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c3);

            f3.get(c258); f3.get(minLitCost); f3.f64(258.0); f3.op(OP.f64_mul); f3.op(OP.f64_le);
            f3.if_(() => {
              f3.get(c258); f3.f64(257.0); f3.op(OP.f64_mul);
              f3.get(c257); f3.f64(258.0); f3.op(OP.f64_mul);
              f3.op(OP.f64_le);
              f3.if_(() => {
                f3.get(c258); f3.f64(3.0); f3.op(OP.f64_mul);
                f3.get(c3); f3.f64(258.0); f3.op(OP.f64_mul);
                f3.op(OP.f64_le);
                f3.if_(() => {
                  f3.get(rel); f3.i32(516); f3.op(OP.i32_add); f3.set(endHead);
                  f3.get(rel); f3.set(q);
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(q); f3.get(endHead); f3.op(OP.i32_ge_s); f3.brIf(1);
                      f3.get(q); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DP_COST_PTR); f3.set(base);
                      // lit
                      f3.get(base);
                      f3.get(rawPtr); f3.get(bStart); f3.get(q); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
                      f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LIT_COST_PTR);
                      f3.op(OP.f64_add); f3.set(cLit);
                      relaxEdge(() => { f3.get(q); f3.i32(1); f3.op(OP.i32_add); }, cLit, () => f3.i32(1), () => f3.i32(0), false);
                      // 258
                      f3.get(base); f3.get(c258); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(q); f3.i32(258); f3.op(OP.i32_add); }, c, () => f3.i32(258), () => f3.get(d0), false);
                      // 257
                      f3.get(base); f3.get(c257); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(q); f3.i32(257); f3.op(OP.i32_add); }, c, () => f3.i32(257), () => f3.get(d0), false);
                      // 3
                      f3.get(base); f3.get(c3); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(q); f3.i32(3); f3.op(OP.i32_add); }, c, () => f3.i32(3), () => f3.get(d0), false);

                      f3.get(q); f3.i32(1); f3.op(OP.i32_add); f3.set(q);
                      f3.br(0);
                    });
                  });

                  f3.get(rel); f3.get(rLen); f3.op(OP.i32_add); f3.set(E);
                  f3.i32(0); f3.set(k);
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(k); f3.i32(258); f3.op(OP.i32_ge_s); f3.brIf(1);
                      f3.get(rel); f3.i32(258); f3.op(OP.i32_add); f3.get(k); f3.op(OP.i32_add); f3.set(q);
                      f3.get(E); f3.i32(1); f3.op(OP.i32_sub); f3.get(q); f3.op(OP.i32_sub);
                      f3.i32(258); f3.op(OP.i32_div_s); f3.set(steps);
                      f3.get(q); f3.get(steps); f3.i32(258); f3.op(OP.i32_mul); f3.op(OP.i32_add); f3.set(qDest);
                      f3.get(q); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DP_COST_PTR);
                      f3.get(steps); f3.op(OP.f64_convert_i32_s); f3.get(c258); f3.op(OP.f64_mul);
                      f3.op(OP.f64_add); f3.set(c);
                      f3.get(c); f3.get(qDest); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DP_COST_PTR); f3.op(OP.f64_lt);
                      f3.if_(() => {
                        f3.get(qDest); f3.i32(3); f3.op(OP.i32_shl); f3.get(c); f3.storeF64(DP_COST_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.i32(258); f3.store16(BACK_LEN_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.get(d0); f3.store16(BACK_DIST_PTR);
                        f3.get(qDest); f3.i32(2); f3.op(OP.i32_shl); f3.get(steps); f3.store32(BACK_JUMP_PTR);
                      });
                      f3.get(k); f3.i32(1); f3.op(OP.i32_add); f3.set(k);
                      f3.br(0);
                    });
                  });

                  f3.get(E); f3.i32(259); f3.op(OP.i32_sub); f3.set(rel);
                  f3.br(4);
                });
              });
            });
          });

          // Normal literal transition
          f3.get(rel); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(DP_COST_PTR); f3.set(base);
          f3.get(base);
          f3.get(rawPtr); f3.get(bStart); f3.get(rel); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
          f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LIT_COST_PTR);
          f3.op(OP.f64_add); f3.set(cLit);
          relaxEdge(() => { f3.get(rel); f3.i32(1); f3.op(OP.i32_add); }, cLit, () => f3.i32(1), () => f3.i32(0), true);

          f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.load32(MSTART_PTR); f3.set(ms);
          f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(MSTART_PTR); f3.set(me);
          f3.get(ms); f3.get(me); f3.op(OP.i32_eq); f3.brIf(0);

          // Fast single-258-RLE check
          f3.get(me); f3.get(ms); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_eq);
          f3.if_(() => {
            f3.get(ms); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MLEN_PTR); f3.tee(lastLen); f3.i32(258); f3.op(OP.i32_eq);
            f3.if_(() => {
              f3.get(ms); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MDIST_PTR); f3.tee(lastDist); f3.i32(4); f3.op(OP.i32_le_s);
              f3.if_(() => {
                f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.get(B); f3.op(OP.i32_lt_s);
                f3.if_(() => {
                  f3.get(rel); f3.i32(2); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(MSTART_PTR);
                  f3.get(me);
                  f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_eq);
                  f3.if_(() => {
                    f3.get(me); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MLEN_PTR); f3.i32(258); f3.op(OP.i32_eq);
                    f3.if_(() => {
                      f3.get(me); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MDIST_PTR); f3.i32(4); f3.op(OP.i32_le_s);
                      f3.if_(() => {
                        f3.get(base); distCostExpr(() => f3.get(lastDist)); f3.op(OP.f64_add); f3.set(dc);
                        f3.get(dc); f3.i32(258 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                        relaxEdge(() => { f3.get(rel); f3.i32(258); f3.op(OP.i32_add); }, c, () => f3.i32(258), () => f3.get(lastDist), true);
                        f3.get(dc); f3.i32(257 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                        relaxEdge(() => { f3.get(rel); f3.i32(257); f3.op(OP.i32_add); }, c, () => f3.i32(257), () => f3.get(lastDist), true);
                        f3.get(dc); f3.i32(3 * 8); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                        relaxEdge(() => { f3.get(rel); f3.i32(3); f3.op(OP.i32_add); }, c, () => f3.i32(3), () => f3.get(lastDist), true);
                        f3.br(7);
                      });
                    });
                  });
                });
              });
            });
          });

          // General matches loop
          f3.i32(2); f3.set(prevL);
          f3.get(ms); f3.set(m);
          f3.block(() => {
            f3.loop(() => {
              f3.get(m); f3.get(me); f3.op(OP.i32_ge_s); f3.brIf(1);
              f3.get(m); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MLEN_PTR); f3.set(lMax);
              f3.get(m); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MDIST_PTR); f3.set(d);
              f3.get(base); distCostExpr(() => f3.get(d)); f3.op(OP.f64_add); f3.set(dc);

              f3.get(lMax); f3.get(effFullSublen); f3.op(OP.i32_le_s);
              f3.if_(
                () => {
                  f3.get(prevL); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(l); f3.get(lMax); f3.op(OP.i32_gt_s); f3.brIf(1);
                      f3.get(dc); f3.get(l); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(rel); f3.get(l); f3.op(OP.i32_add); }, c, () => f3.get(l), () => f3.get(d), true);
                      f3.get(l); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                      f3.br(0);
                    });
                  });
                },
                () => {
                  f3.get(lMax); f3.i32(7); f3.op(OP.i32_lt_s);
                  f3.if_(() => { f3.get(lMax); f3.set(denseEnd); }, () => { f3.i32(7); f3.set(denseEnd); });
                  f3.get(prevL); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(l); f3.get(denseEnd); f3.op(OP.i32_gt_s); f3.brIf(1);
                      f3.get(dc); f3.get(l); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(rel); f3.get(l); f3.op(OP.i32_add); }, c, () => f3.get(l), () => f3.get(d), true);
                      f3.get(l); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                      f3.br(0);
                    });
                  });

                  // Buckets: threshold = max(prevL, denseEnd)
                  f3.get(prevL); f3.get(denseEnd); f3.op(OP.i32_gt_s);
                  f3.if_(() => { f3.get(prevL); f3.set(lastLen); }, () => { f3.get(denseEnd); f3.set(lastLen); });
                  f3.i32(0); f3.set(bi);
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(bi); f3.get(numBuckets); f3.op(OP.i32_ge_s); f3.brIf(1);
                      f3.get(bi); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(BUCKET_LENS_PTR); f3.set(l);
                      f3.get(l); f3.get(lMax); f3.op(OP.i32_ge_s); f3.brIf(1);
                      f3.get(l); f3.get(lastLen); f3.op(OP.i32_gt_s);
                      f3.if_(() => {
                        f3.get(dc); f3.get(l); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                        relaxEdge(() => { f3.get(rel); f3.get(l); f3.op(OP.i32_add); }, c, () => f3.get(l), () => f3.get(d), true);
                      });
                      f3.get(bi); f3.i32(1); f3.op(OP.i32_add); f3.set(bi);
                      f3.br(0);
                    });
                  });

                  // l = max(prevL + 1, lMax - 1) .. lMax
                  f3.get(prevL); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                  f3.get(lMax); f3.i32(1); f3.op(OP.i32_sub); f3.tee(lastDist);
                  f3.get(l); f3.op(OP.i32_gt_s);
                  f3.if_(() => { f3.get(lastDist); f3.set(l); });
                  f3.block(() => {
                    f3.loop(() => {
                      f3.get(l); f3.get(lMax); f3.op(OP.i32_gt_s); f3.brIf(1);
                      f3.get(dc); f3.get(l); f3.i32(3); f3.op(OP.i32_shl); f3.loadF64(LEN_COST_PTR); f3.op(OP.f64_add); f3.set(c);
                      relaxEdge(() => { f3.get(rel); f3.get(l); f3.op(OP.i32_add); }, c, () => f3.get(l), () => f3.get(d), true);
                      f3.get(l); f3.i32(1); f3.op(OP.i32_add); f3.set(l);
                      f3.br(0);
                    });
                  });
                },
              );

              f3.get(lMax); f3.set(prevL);
              f3.get(m); f3.i32(1); f3.op(OP.i32_add); f3.set(m);
              f3.br(0);
            });
          });
        });

        f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.set(rel);
        f3.br(0);
      });
    });
  }

  const encodeBody = (emit: CodeEmit, locals: Array<[number, number]>): number[] => {
    const b: number[] = [];
    pushUleb(b, locals.length);
    for (const [cnt, tp] of locals) {
      pushUleb(b, cnt);
      b.push(tp);
    }
    for (let i = 0; i < emit.c.length; i++) b.push(emit.c[i]);
    b.push(OP.end);
    return b;
  };

  const bodies = [
    encodeBody(f0, [[1, VAL_I32]]),
    encodeBody(f1, [[31, VAL_I32]]),
    encodeBody(f2, [[4, VAL_I32]]),
    encodeBody(f3, [[20, VAL_I32], [8, VAL_F64]]),
  ];
  const codePayload: number[] = [];
  pushUleb(codePayload, bodies.length);
  for (const body of bodies) {
    pushUleb(codePayload, body.length);
    for (let i = 0; i < body.length; i++) codePayload.push(body[i]);
  }

  const wasm: number[] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  pushSection(wasm, 1, typePayload);
  pushSection(wasm, 2, importPayload);
  pushSection(wasm, 3, funcPayload);
  pushSection(wasm, 7, exportPayload);
  pushSection(wasm, 10, codePayload);
  return new WebAssembly.Module(new Uint8Array(wasm));
}

export class WasmDeflateEngine {
  readonly mem: WebAssembly.Memory;
  private u8: Uint8Array;
  private u16: Uint16Array;
  private i32: Int32Array;
  private f64: Float64Array;
  private readonly fnResetHead: () => void;
  private readonly fnFindMatches: (
    rawPtr: number,
    rle1Ptr: number,
    rleBppPtr: number,
    n: number,
    bpp: number,
    warmStart: number,
    bStart: number,
    bEnd: number,
    maxDepth: number,
    numProbes: number,
  ) => number;
  private readonly fnPrepareRun258: (B: number) => void;
  private readonly fnOptimizeDP: (
    rawPtr: number,
    bStart: number,
    B: number,
    effFullSublen: number,
    numBuckets: number,
    minLitCost: number,
  ) => void;

  private rawPtr = RAW_BASE_PTR;
  private rle1Ptr = RAW_BASE_PTR;
  private rleBppPtr = 0;

  constructor(
    lenToSym: Uint16Array,
    lenToEbits: Uint8Array,
    distToSym: Uint8Array,
    distToEbits: Uint8Array,
    bucketLens: Uint16Array,
  ) {
    const initPages = Math.ceil(RAW_BASE_PTR / 65536) + 4;
    this.mem = new WebAssembly.Memory({ initial: initPages });
    const mod = buildWasmModule();
    const inst = new WebAssembly.Instance(mod, { env: { mem: this.mem } });
    const exp = inst.exports as {
      resetHead: () => void;
      findMatches: WasmDeflateEngine['fnFindMatches'];
      prepareRun258: WasmDeflateEngine['fnPrepareRun258'];
      optimizeDP: WasmDeflateEngine['fnOptimizeDP'];
    };
    this.fnResetHead = exp.resetHead;
    this.fnFindMatches = exp.findMatches;
    this.fnPrepareRun258 = exp.prepareRun258;
    this.fnOptimizeDP = exp.optimizeDP;

    this.u8 = new Uint8Array(this.mem.buffer);
    this.u16 = new Uint16Array(this.mem.buffer);
    this.i32 = new Int32Array(this.mem.buffer);
    this.f64 = new Float64Array(this.mem.buffer);

    this.u16.set(lenToSym, LEN_TO_SYM_PTR >>> 1);
    this.u8.set(lenToEbits, LEN_TO_EBITS_PTR);
    this.u8.set(distToSym, DIST_TO_SYM_PTR);
    this.u8.set(distToEbits, DIST_TO_EBITS_PTR);
    this.u16.set(bucketLens, BUCKET_LENS_PTR >>> 1);
  }

  private ensureBytes(needBytes: number): void {
    const curBytes = this.mem.buffer.byteLength;
    if (needBytes <= curBytes) return;
    const growPages = Math.ceil((needBytes - curBytes) / 65536);
    this.mem.grow(growPages);
    this.u8 = new Uint8Array(this.mem.buffer);
    this.u16 = new Uint16Array(this.mem.buffer);
    this.i32 = new Int32Array(this.mem.buffer);
    this.f64 = new Float64Array(this.mem.buffer);
  }

  loadStream(raw: Uint8Array, rle1: Uint16Array, rleBpp: Uint16Array | null, probeDists: number[]): void {
    const n = raw.length;
    const rawAligned = (n + 7) & ~7;
    const rleBytes = ((n * 2) + 7) & ~7;
    this.rawPtr = RAW_BASE_PTR;
    this.rle1Ptr = this.rawPtr + rawAligned;
    this.rleBppPtr = rleBpp !== null ? this.rle1Ptr + rleBytes : 0;
    const totalEnd = this.rle1Ptr + rleBytes + (rleBpp !== null ? rleBytes : 0);
    this.ensureBytes(totalEnd);

    this.u8.set(raw, this.rawPtr);
    this.u16.set(rle1, this.rle1Ptr >>> 1);
    if (rleBpp !== null) {
      this.u16.set(rleBpp, this.rleBppPtr >>> 1);
    }
    const pIdx = PROBE_PTR >>> 2;
    for (let i = 0; i < probeDists.length; i++) {
      this.i32[pIdx + i] = probeDists[i];
    }
    this.fnResetHead();
  }

  findChunkMatches(
    n: number,
    bpp: number,
    bStart: number,
    bEnd: number,
    maxDepth: number,
    numProbes: number,
    warmReset: boolean,
  ): number {
    let warmStart = bStart;
    if (warmReset) {
      this.fnResetHead();
      warmStart = Math.max(0, bStart - 32767);
    }
    const mCount = this.fnFindMatches(
      this.rawPtr,
      this.rle1Ptr,
      this.rleBppPtr,
      n,
      bpp,
      warmStart,
      bStart,
      bEnd,
      maxDepth,
      numProbes,
    );
    return mCount;
  }

  prepareRun258(B: number): void {
    this.fnPrepareRun258(B);
  }

  optimizeDP(
    bStart: number,
    B: number,
    litCost: Float64Array,
    distCost: Float64Array,
    lenCostArr: Float64Array,
    effFullSublen: number,
    numBuckets: number,
    minLitCost: number,
  ): { backLen: Uint16Array; backDist: Uint16Array; backJump: Int32Array } {
    this.f64.set(litCost, LIT_COST_PTR >>> 3);
    this.f64.set(distCost, DIST_COST_PTR >>> 3);
    this.f64.set(lenCostArr, LEN_COST_PTR >>> 3);
    this.fnOptimizeDP(this.rawPtr, bStart, B, effFullSublen, numBuckets, minLitCost);
    return {
      backLen: this.u16.subarray(BACK_LEN_PTR >>> 1, (BACK_LEN_PTR >>> 1) + B + 1),
      backDist: this.u16.subarray(BACK_DIST_PTR >>> 1, (BACK_DIST_PTR >>> 1) + B + 1),
      backJump: this.i32.subarray(BACK_JUMP_PTR >>> 2, (BACK_JUMP_PTR >>> 2) + B + 1),
    };
  }
}
