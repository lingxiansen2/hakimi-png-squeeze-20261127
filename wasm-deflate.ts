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
  i64_load: 0x29,
  f64_load: 0x2b,
  i32_load8_u: 0x2d,
  i32_load16_u: 0x2f,
  i32_store: 0x36,
  i64_store: 0x37,
  f64_store: 0x39,
  i32_store8: 0x3a,
  i32_store16: 0x3b,
  select: 0x1b,
  i32_const: 0x41,
  i64_const: 0x42,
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
  i64_le_u: 0x58,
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
  i32_ctz: 0x68,
  i64_or: 0x84,
  i64_shl: 0x86,
  i64_shr_u: 0x88,
  i32_wrap_i64: 0xa7,
  i64_extend_i32_u: 0xad,
  f64_add: 0xa0,
  f64_sub: 0xa1,
  f64_mul: 0xa2,
  f64_convert_i32_s: 0xb7,
} as const;

const VAL_I32 = 0x7f;
const VAL_I64 = 0x7e;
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
  i64(v: number): void {
    this.c.push(OP.i64_const);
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
  loadV128(): void {
    this.c.push(0xfd, 0x00, 0x00, 0x00);
  }
  i8x16Eq(): void {
    this.c.push(0xfd, 0x23);
  }
  i8x16Bitmask(): void {
    this.c.push(0xfd, 0x64);
  }
  load16u(offset = 0): void {
    this.c.push(OP.i32_load16_u, 1);
    pushUleb(this.c, offset);
  }
  load32(offset = 0): void {
    this.c.push(OP.i32_load, 2);
    pushUleb(this.c, offset);
  }
  load32u(offset = 0): void {
    this.c.push(OP.i32_load, 0);
    pushUleb(this.c, offset);
  }
  load64(offset = 0): void {
    this.c.push(OP.i64_load, 3);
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
  store64(offset = 0): void {
    this.c.push(OP.i64_store, 3);
    pushUleb(this.c, offset);
  }
  storeF64(offset = 0): void {
    this.c.push(OP.f64_store, 3);
    pushUleb(this.c, offset);
  }
  memFill(): void {
    this.c.push(0xfc, 0x0b, 0x00);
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

export const CHUNK_CAP = 2097152;
export const BT_HEAD_SIZE = 1 << 20;
export const HC3_HEAD_SIZE = 1 << 16;
export const MAX_MATCHES = CHUNK_CAP * 6;

// Fixed memory layout (for streams up to 4.5 MB; grows raw area if larger)
const BT_HEAD_PTR = 0; // i32[1<<20] = 4,194,304 B
const BT_SON_PTR = BT_HEAD_PTR + BT_HEAD_SIZE * 4; // i32[65536] = 262,144 B
const HC3_HEAD_PTR = BT_SON_PTR + 65536 * 4; // i32[65536] = 262,144 B
const HC3_PREV_PTR = HC3_HEAD_PTR + HC3_HEAD_SIZE * 4; // i32[32768] = 131,072 B
const MSTART_PTR = HC3_PREV_PTR + 32768 * 4; // i32[CHUNK_CAP + 1]
const MLEN_PTR = MSTART_PTR + (CHUNK_CAP + 1) * 4; // u16[MAX_MATCHES]
const MDIST_PTR = MLEN_PTR + MAX_MATCHES * 2; // u16[MAX_MATCHES]
const DP_COST_PTR = (MDIST_PTR + MAX_MATCHES * 2 + 7) & ~7; // u32[CHUNK_CAP + 264]
const BACK_LEN_PTR = DP_COST_PTR + (CHUNK_CAP + 264) * 4; // u16[CHUNK_CAP + 1] = 1,048,578 B
const BACK_DIST_PTR = BACK_LEN_PTR + (CHUNK_CAP + 1) * 2 + 2; // u16[CHUNK_CAP + 1] = 1,048,578 B
const BACK_JUMP_PTR = BACK_DIST_PTR + (CHUNK_CAP + 1) * 2 + 2; // i32[CHUNK_CAP + 1] = 2,097,156 B
const RUN258_LEN_PTR = BACK_JUMP_PTR + (CHUNK_CAP + 1) * 4; // i32[CHUNK_CAP + 1] = 2,097,156 B
const RUN258_DIST_PTR = RUN258_LEN_PTR + (CHUNK_CAP + 1) * 4; // u16[CHUNK_CAP + 1] = 1,048,578 B
const LIT_COST_PTR = (RUN258_DIST_PTR + (CHUNK_CAP + 1) * 2 + 7) & ~7; // u32[286] = 1,144 B
const DIST_COST_PTR = LIT_COST_PTR + 286 * 4; // u32[30] = 120 B
const LEN_COST_PTR = DIST_COST_PTR + 30 * 4; // u32[259] = 1,036 B
const LEN_TO_SYM_PTR = LEN_COST_PTR + 260 * 4; // u16[259] = 518 B
const LEN_TO_EBITS_PTR = LEN_TO_SYM_PTR + 260 * 2; // u8[259] = 259 B
const DIST_TO_SYM_PTR = LEN_TO_EBITS_PTR + 264; // u8[32769]
const DIST_TO_EBITS_PTR = DIST_TO_SYM_PTR + 32776; // u8[32769]
const BUCKET_LENS_PTR = (DIST_TO_EBITS_PTR + 32776 + 3) & ~3; // u16[32]
const PROBE_PTR = BUCKET_LENS_PTR + 64; // i32[16]
const SYM_START_PTR = PROBE_PTR + 64; // u16[21] (symbols 265..285 starts)
const SYM_ROW_PTR = SYM_START_PTR + 44; // u16[20] byte row offset ((lvl-1)<<12) in RMQ_PAIR
const LOG2_PTR = SYM_ROW_PTR + 40; // u8[33]
const MBASE_PTR = LOG2_PTR + 36; // i32[1] base index into MSTART_PTR
const RMQ_PAIR_PTR = (MBASE_PTR + 4 + 7) & ~7; // u64[5 * 512] = 20,480 B ((cost<<32)|pos)
const PARETO_LEN_PTR = RMQ_PAIR_PTR + 5 * 512 * 8; // u16[64] = 128 B
const PARETO_DIST_PTR = PARETO_LEN_PTR + 128; // u16[64] = 128 B
const PARETO_DC_PTR = PARETO_DIST_PTR + 128; // u32[64] = 256 B
const RAW_BASE_PTR = (PARETO_DC_PTR + 256 + 7) & ~7; // dynamic stream region starts here

// Aliased lzRow buffers inside BT_HEAD_PTR (4MB, idle during filter selection)
const LZ_LH3_PTR = BT_HEAD_PTR; // i32[16384] = 65,536 B (intra-window 3-byte hash heads)
const LZ_LP3_PTR = BT_HEAD_PTR + 65536; // i32[262144] = 1,048,576 B
const LZ_LIT_FREQ_PTR = BT_HEAD_PTR + 1114112; // i32[286] = 1,144 B
const LZ_DIST_FREQ_PTR = LZ_LIT_FREQ_PTR + 1144; // i32[30] = 120 B

/**
 * Compile the WASM module once at import time (< 2ms).
 */
function buildWasmModule(): WebAssembly.Module {
  // Signatures:
  // type 0: resetHead() / lzRowReset() -> void
  // type 1: warmAndFindMatchesBT3(...) -> i32 mCount
  // type 2: prepareRun258(B) -> void
  // type 3: optimizeChunkDP(...) -> void
  // type 4: lzRowCommit(bufPtr, fromPos, toPos) -> void
  // type 5: lzRowScore(bufPtr, basePos, scoreStart, scoreEnd, bpp, numProbes, chainDepth, useCosts) -> void
  const typePayload: number[] = [];
  pushUleb(typePayload, 6);
  // type 0
  typePayload.push(0x60, 0, 0);
  // type 1: 10 i32 -> 1 i32
  typePayload.push(0x60, 10, ...Array(10).fill(VAL_I32), 1, VAL_I32);
  // type 2: 1 i32 -> 0
  typePayload.push(0x60, 1, VAL_I32, 0);
  // type 3: 6 i32 -> 0
  typePayload.push(0x60, 6, VAL_I32, VAL_I32, VAL_I32, VAL_I32, VAL_I32, VAL_I32, 0);
  // type 4: 3 i32 -> 0
  typePayload.push(0x60, 3, VAL_I32, VAL_I32, VAL_I32, 0);
  // type 5: 8 i32 -> 0
  typePayload.push(0x60, 8, ...Array(8).fill(VAL_I32), 0);

  // Import env.mem (memory min 400 pages = 25.6MB, no max)
  const importPayload: number[] = [];
  pushUleb(importPayload, 1);
  pushStr(importPayload, 'env');
  pushStr(importPayload, 'mem');
  importPayload.push(0x02, 0x00);
  pushUleb(importPayload, 400);

  const funcPayload: number[] = [];
  pushUleb(funcPayload, 7);
  funcPayload.push(0, 1, 2, 3, 0, 4, 5);

  const exportPayload: number[] = [];
  pushUleb(exportPayload, 7);
  pushStr(exportPayload, 'resetHead');
  exportPayload.push(0x00, 0);
  pushStr(exportPayload, 'findMatches');
  exportPayload.push(0x00, 1);
  pushStr(exportPayload, 'prepareRun258');
  exportPayload.push(0x00, 2);
  pushStr(exportPayload, 'optimizeDP');
  exportPayload.push(0x00, 3);
  pushStr(exportPayload, 'lzRowReset');
  exportPayload.push(0x00, 4);
  pushStr(exportPayload, 'lzRowCommit');
  exportPayload.push(0x00, 5);
  pushStr(exportPayload, 'lzRowScore');
  exportPayload.push(0x00, 6);

  // ---- Function 0: resetHead() ----
  const f0 = new CodeEmit();
  {
    f0.i32(BT_HEAD_PTR);
    f0.i32(0xff);
    f0.i32(BT_HEAD_SIZE * 4);
    f0.memFill();
    f0.i32(HC3_HEAD_PTR);
    f0.i32(0xff);
    f0.i32(HC3_HEAD_SIZE * 4);
    f0.memFill();
  }

  // ---- Function 1: findMatches(...) ----
  // Params: 0:rawPtr, 1:rle1Ptr, 2:rleBppPtr, 3:n, 4:bpp, 5:warmStart, 6:bStart, 7:bEnd, 8:maxDepth, 9:numProbes
  const f1 = new CodeEmit();
  {
    const rawPtr = 0, rle1Ptr = 1, rleBppPtr = 2, n = 3, bpp = 4;
    const warmStart = 5, bStart = 6, bEnd = 7, maxDepth = 8, numProbes = 9;
    // Locals (i32): 10..44 (35 locals)
    const p = 10, B = 11, rel = 12, mCount = 13, maxLen = 14, rl = 15;
    const inLongRle1 = 16, bppLen = 17, inLongRleBpp = 18, inLongPer = 19, bestLen = 20;
    const b0 = 21, b1 = 22, b2 = 23, pd = 24, cur = 25, l = 26;
    const h = 27, minPos = 28, treeMax = 29, ptr0 = 30, ptr1 = 31;
    const len0 = 32, len1 = 33, depth = 34, effDepth = 35, emitL = 36, pi = 37;
    const b3 = 38, hcDepth = 39, h3 = 40, tmpXor = 41, bestDist = 42, msPos = 43, b012 = 44;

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

    const extendMatch = (limitLocal: number) => {
      f1.block(() => {
        // Fast 4-byte scalar pre-check avoids SIMD128 setup on short matches
        f1.get(l); f1.i32(4); f1.op(OP.i32_add); f1.get(limitLocal); f1.op(OP.i32_le_s);
        f1.if_(() => {
          f1.get(rawPtr); f1.get(cur); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.load32u(0);
          f1.get(rawPtr); f1.get(p); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.load32u(0);
          f1.op(OP.i32_xor); f1.tee(tmpXor);
          f1.if_(() => {
            f1.get(l);
            f1.get(tmpXor); f1.op(OP.i32_ctz); f1.i32(3); f1.op(OP.i32_shr_u);
            f1.op(OP.i32_add); f1.set(l);
            f1.br(2);
          });
          f1.get(l); f1.i32(4); f1.op(OP.i32_add); f1.set(l);
          f1.block(() => {
            f1.loop(() => {
              f1.get(l); f1.i32(16); f1.op(OP.i32_add); f1.get(limitLocal); f1.op(OP.i32_gt_s); f1.brIf(1);
              f1.get(rawPtr); f1.get(cur); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.loadV128();
              f1.get(rawPtr); f1.get(p); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.loadV128();
              f1.i8x16Eq(); f1.i8x16Bitmask(); f1.i32(0xffff); f1.op(OP.i32_xor); f1.tee(tmpXor);
              f1.if_(() => {
                f1.get(l);
                f1.get(tmpXor); f1.op(OP.i32_ctz);
                f1.op(OP.i32_add); f1.set(l);
                f1.br(4);
              });
              f1.get(l); f1.i32(16); f1.op(OP.i32_add); f1.set(l);
              f1.br(0);
            });
          });
          f1.block(() => {
            f1.loop(() => {
              f1.get(l); f1.i32(4); f1.op(OP.i32_add); f1.get(limitLocal); f1.op(OP.i32_gt_s); f1.brIf(1);
              f1.get(rawPtr); f1.get(cur); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.load32u(0);
              f1.get(rawPtr); f1.get(p); f1.op(OP.i32_add); f1.get(l); f1.op(OP.i32_add); f1.load32u(0);
              f1.op(OP.i32_xor); f1.tee(tmpXor);
              f1.if_(() => {
                f1.get(l);
                f1.get(tmpXor); f1.op(OP.i32_ctz); f1.i32(3); f1.op(OP.i32_shr_u);
                f1.op(OP.i32_add); f1.set(l);
                f1.br(4);
              });
              f1.get(l); f1.i32(4); f1.op(OP.i32_add); f1.set(l);
              f1.br(0);
            });
          });
        });
        f1.block(() => {
          f1.loop(() => {
            f1.get(l); f1.get(limitLocal); f1.op(OP.i32_ge_s); f1.brIf(1);
            rawAt(() => { f1.get(cur); f1.get(l); f1.op(OP.i32_add); });
            rawAt(() => { f1.get(p); f1.get(l); f1.op(OP.i32_add); });
            f1.op(OP.i32_ne); f1.brIf(1);
            f1.get(l); f1.i32(1); f1.op(OP.i32_add); f1.set(l);
            f1.br(0);
          });
        });
      });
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
                  f1.i32(32);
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

                  extendMatch(treeMax);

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
        f1.get(mCount); f1.tee(msPos);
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
          f1.get(b0);
          f1.get(b1); f1.i32(8); f1.op(OP.i32_shl); f1.op(OP.i32_or);
          f1.get(b2); f1.i32(16); f1.op(OP.i32_shl); f1.op(OP.i32_or);
          f1.set(b012);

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
                            extendMatch(maxLen);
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
            () => {
              f1.get(inLongRle1);
              f1.if_(() => { f1.i32(1); f1.set(bestDist); }, () => { f1.get(bestLen); f1.set(bestDist); });
              f1.get(maxLen); f1.set(bestLen);
            },
            () => {
              f1.i32(2); f1.set(bestLen);
              f1.i32(32768); f1.set(bestDist);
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
                    f1.i32(1); f1.set(bestDist);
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
                        f1.get(bpp); f1.set(bestDist);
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
                              extendMatch(maxLen);
                              f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                              f1.if_(() => {
                                f1.get(l); f1.set(bestLen);
                                f1.get(pd); f1.set(bestDist);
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
            f1.if_(() => { f1.i32(2); f1.set(effDepth); }, () => {
              f1.get(maxDepth); f1.i32(256); f1.op(OP.i32_ge_s);
              f1.if_(() => { f1.i32(12); f1.set(effDepth); }, () => { f1.i32(8); f1.set(effDepth); });
            });
            f1.i32(0); f1.set(hcDepth);
            f1.block(() => {
              f1.loop(() => {
                f1.get(cur); f1.get(minPos); f1.op(OP.i32_lt_s); f1.brIf(1);
                f1.get(hcDepth); f1.get(effDepth); f1.op(OP.i32_ge_s); f1.brIf(1);
                f1.get(hcDepth); f1.i32(1); f1.op(OP.i32_add); f1.set(hcDepth);
                f1.get(rawPtr); f1.get(cur); f1.op(OP.i32_add); f1.load32u(0);
                f1.get(b012); f1.op(OP.i32_xor); f1.i32(0xffffff); f1.op(OP.i32_and); f1.op(OP.i32_eqz);
                f1.if_(() => {
                  f1.i32(3); f1.set(l);
                  extendMatch(maxLen);
                  f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                  f1.if_(() => {
                    f1.get(l); f1.set(bestLen);
                    f1.get(p); f1.get(cur); f1.op(OP.i32_sub); f1.tee(tmpXor); f1.set(bestDist);
                    emitMatch(l, () => f1.get(tmpXor));
                  });
                  f1.br(2);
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

                extendMatch(treeMax);

                f1.get(l); f1.get(maxLen); f1.op(OP.i32_lt_s);
                f1.if_(() => { f1.get(l); f1.set(emitL); }, () => { f1.get(maxLen); f1.set(emitL); });

                f1.get(emitL); f1.i32(3); f1.op(OP.i32_ge_s);
                f1.if_(() => {
                  f1.get(emitL); f1.get(bestLen); f1.op(OP.i32_gt_s);
                  f1.if_(
                    () => {
                      f1.get(emitL); f1.set(bestLen);
                      f1.get(p); f1.get(cur); f1.op(OP.i32_sub); f1.tee(tmpXor); f1.set(bestDist);
                      emitMatch(emitL, () => f1.get(tmpXor));
                    },
                    () => {
                      f1.get(emitL); f1.get(bestLen); f1.op(OP.i32_eq);
                      f1.get(emitL); f1.i32(4); f1.op(OP.i32_ge_s);
                      f1.op(OP.i32_and);
                      f1.if_(() => {
                        f1.get(p); f1.get(cur); f1.op(OP.i32_sub); f1.tee(tmpXor);
                        f1.get(bestDist); f1.i32(1); f1.op(OP.i32_shr_s);
                        f1.op(OP.i32_le_s);
                        f1.if_(() => {
                          f1.get(tmpXor); f1.set(bestDist);
                          emitMatch(emitL, () => f1.get(tmpXor));
                        });
                      });
                    },
                  );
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

          // Un-gated 2D-stride probeDists AFTER BT4 (for Prefix-Dominance DP); break early if bestLen===maxLen and pd >= 2*bestDist
          f1.get(mCount); f1.set(effDepth); // reuse effDepth = mBeforeProbes
          f1.get(numProbes); f1.i32(0); f1.op(OP.i32_gt_s);
          f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_lt_s);
          f1.get(bestDist); f1.i32(4); f1.op(OP.i32_gt_s);
          f1.op(OP.i32_or);
          f1.op(OP.i32_and);
          f1.if_(() => {
            f1.i32(0); f1.set(pi);
            f1.block(() => {
              f1.loop(() => {
                f1.get(pi); f1.get(numProbes); f1.op(OP.i32_ge_s); f1.brIf(1);
                f1.get(pi); f1.i32(2); f1.op(OP.i32_shl); f1.load32(PROBE_PTR); f1.set(pd);
                f1.get(pd); f1.get(p); f1.op(OP.i32_gt_s); f1.brIf(1);
                f1.get(bestLen); f1.get(maxLen); f1.op(OP.i32_eq);
                f1.get(pd); f1.get(bestDist); f1.i32(1); f1.op(OP.i32_shl); f1.op(OP.i32_ge_s);
                f1.op(OP.i32_and);
                f1.brIf(1);
                f1.get(pd); f1.get(bestDist); f1.op(OP.i32_ne);
                f1.get(bestLen); f1.i32(3); f1.op(OP.i32_lt_s);
                f1.op(OP.i32_or);
                f1.if_(() => {
                  f1.get(p); f1.get(pd); f1.op(OP.i32_sub); f1.set(cur);
                  f1.get(rawPtr); f1.get(cur); f1.op(OP.i32_add); f1.load32u(0);
                  f1.get(b012); f1.op(OP.i32_xor); f1.i32(0xffffff); f1.op(OP.i32_and); f1.op(OP.i32_eqz);
                  f1.if_(() => {
                    f1.i32(3); f1.set(l);
                    extendMatch(maxLen);
                    emitMatch(l, () => f1.get(pd));
                    f1.get(l); f1.get(bestLen); f1.op(OP.i32_gt_s);
                    f1.if_(() => {
                      f1.get(l); f1.set(bestLen);
                      f1.get(pd); f1.set(bestDist);
                    });
                    f1.get(l); f1.get(maxLen); f1.op(OP.i32_eq);
                    f1.get(pd); f1.i32(8192); f1.op(OP.i32_ge_s);
                    f1.op(OP.i32_and);
                    f1.brIf(3);
                  });
                });
                f1.get(pi); f1.i32(1); f1.op(OP.i32_add); f1.set(pi);
                f1.br(0);
              });
            });
          });

          // Sort [msPos..mCount) in non-decreasing MLEN order only if probeDists added matches
          f1.get(mCount); f1.get(effDepth); f1.op(OP.i32_gt_s);
          f1.get(mCount); f1.get(msPos); f1.i32(1); f1.op(OP.i32_add); f1.op(OP.i32_gt_s);
          f1.op(OP.i32_and);
          f1.if_(() => {
            f1.get(msPos); f1.i32(1); f1.op(OP.i32_add); f1.set(pi);
            f1.block(() => {
              f1.loop(() => {
                f1.get(pi); f1.get(mCount); f1.op(OP.i32_ge_s); f1.brIf(1);
                f1.get(pi); f1.i32(1); f1.op(OP.i32_shl); f1.load16u(MLEN_PTR); f1.set(l);
                f1.get(pi); f1.i32(1); f1.op(OP.i32_shl); f1.load16u(MDIST_PTR); f1.set(pd);
                f1.get(pi); f1.i32(1); f1.op(OP.i32_sub); f1.set(cur);
                f1.block(() => {
                  f1.loop(() => {
                    f1.get(cur); f1.get(msPos); f1.op(OP.i32_lt_s); f1.brIf(1);
                    f1.get(cur); f1.i32(1); f1.op(OP.i32_shl); f1.load16u(MLEN_PTR); f1.tee(tmpXor);
                    f1.get(l); f1.op(OP.i32_le_s); f1.brIf(1);
                    f1.get(cur); f1.i32(1); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_shl);
                    f1.get(tmpXor); f1.store16(MLEN_PTR);
                    f1.get(cur); f1.i32(1); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_shl);
                    f1.get(cur); f1.i32(1); f1.op(OP.i32_shl); f1.load16u(MDIST_PTR);
                    f1.store16(MDIST_PTR);
                    f1.get(cur); f1.i32(1); f1.op(OP.i32_sub); f1.set(cur);
                    f1.br(0);
                  });
                });
                f1.get(cur); f1.i32(1); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_shl);
                f1.get(l); f1.store16(MLEN_PTR);
                f1.get(cur); f1.i32(1); f1.op(OP.i32_add); f1.i32(1); f1.op(OP.i32_shl);
                f1.get(pd); f1.store16(MDIST_PTR);
                f1.get(pi); f1.i32(1); f1.op(OP.i32_add); f1.set(pi);
                f1.br(0);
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

  // ---- Function 2: prepareRun258(B) (backward streak length ending at rel) ----
  const f2 = new CodeEmit();
  {
    const B = 0;
    const rel = 1, ms = 2, me = 3, d = 4;
    f2.i32(0); f2.set(rel);
    f2.block(() => {
      f2.loop(() => {
        f2.get(rel); f2.get(B); f2.op(OP.i32_ge_s); f2.brIf(1);
        f2.get(rel); f2.i32(0); f2.load32(MBASE_PTR); f2.op(OP.i32_add); f2.i32(2); f2.op(OP.i32_shl); f2.load32(MSTART_PTR); f2.set(ms);
        f2.get(rel); f2.i32(0); f2.load32(MBASE_PTR); f2.op(OP.i32_add); f2.i32(1); f2.op(OP.i32_add); f2.i32(2); f2.op(OP.i32_shl); f2.load32(MSTART_PTR); f2.set(me);

        f2.get(me); f2.get(ms); f2.op(OP.i32_sub); f2.i32(1); f2.op(OP.i32_eq);
        f2.if_(
          () => {
            f2.get(ms); f2.i32(1); f2.op(OP.i32_shl); f2.load16u(MLEN_PTR); f2.i32(258); f2.op(OP.i32_eq);
            f2.if_(
              () => {
                f2.get(ms); f2.i32(1); f2.op(OP.i32_shl); f2.load16u(MDIST_PTR); f2.set(d);
                f2.get(rel); f2.i32(1); f2.op(OP.i32_shl); f2.get(d); f2.store16(RUN258_DIST_PTR);
                f2.get(rel); f2.i32(2); f2.op(OP.i32_shl);
                f2.get(rel); f2.i32(0); f2.op(OP.i32_gt_s);
                f2.if_(
                  () => {
                    f2.get(rel); f2.i32(1); f2.op(OP.i32_sub); f2.i32(1); f2.op(OP.i32_shl); f2.load16u(RUN258_DIST_PTR);
                    f2.get(d); f2.op(OP.i32_eq);
                    f2.if_(
                      () => {
                        f2.get(rel); f2.i32(1); f2.op(OP.i32_sub); f2.i32(2); f2.op(OP.i32_shl);
                        f2.load32(RUN258_LEN_PTR); f2.i32(1); f2.op(OP.i32_add); f2.set(ms);
                      },
                      () => { f2.i32(1); f2.set(ms); },
                    );
                  },
                  () => { f2.i32(1); f2.set(ms); },
                );
                f2.get(ms); f2.store32(RUN258_LEN_PTR);
              },
              () => {
                f2.get(rel); f2.i32(1); f2.op(OP.i32_shl); f2.i32(0); f2.store16(RUN258_DIST_PTR);
                f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
              },
            );
          },
          () => {
            f2.get(rel); f2.i32(1); f2.op(OP.i32_shl); f2.i32(0); f2.store16(RUN258_DIST_PTR);
            f2.get(rel); f2.i32(2); f2.op(OP.i32_shl); f2.i32(0); f2.store32(RUN258_LEN_PTR);
          },
        );

        f2.get(rel); f2.i32(1); f2.op(OP.i32_add); f2.set(rel);
        f2.br(0);
      });
    });
  }

  // ---- Function 3: optimizeDP(rawPtr, bStart, B, minLitCostU32, useRmq, numBuckets) ----
  // u32 fixed-point Backward DP: exact O(1) 5-level Ring-RMQ (useRmq=1) or fast bucket sublen (useRmq=0)
  const f3 = new CodeEmit();
  {
    const rawPtr = 0, bStart = 1, B = 2, minLitCost = 3, useRmq = 4, numBuckets = 5;
    const rel = 6, q = 7, rLen = 8, d0 = 9, dc = 10, c = 11, bestC = 12, bestL = 13, bestD = 14;
    const ms = 15, me = 16, m = 17, prevL = 18, lMax = 19, d = 20, symIdx = 21, sLo = 22, sHi = 23;
    const a = 24, b = 25, winLen = 26, lvl = 27, k = 28, rowBase = 29, idxA = 30, idxB = 31;
    const cA = 32, cB = 33, S = 34, tailEnd = 35, steps = 36, qDest = 37, c258 = 38, c257 = 39, c3 = 40;
    const bi = 41, l = 42;
    const tailLimit = 43;
    const pLen = 44, minDC = 45, pi = 46;
    const pA = 47, pB = 48;

    const distCostExpr = (dExpr: () => void) => {
      dExpr(); f3.load8u(DIST_TO_SYM_PTR); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DIST_COST_PTR);
      dExpr(); f3.load8u(DIST_TO_EBITS_PTR); f3.i32(8); f3.op(OP.i32_shl);
      f3.op(OP.i32_add);
    };

    const updateRmq = (posLocal: number) => {
      f3.get(posLocal); f3.i32(511); f3.op(OP.i32_and); f3.i32(3); f3.op(OP.i32_shl); f3.set(idxA);
      // pA = (dpCost[pos] << 32) | pos
      f3.get(posLocal); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
      f3.op(OP.i64_extend_i32_u); f3.i64(32); f3.op(OP.i64_shl);
      f3.get(posLocal); f3.op(OP.i64_extend_i32_u); f3.op(OP.i64_or); f3.set(pA);
      // pB = (dpCost[pos+1] << 32) | (pos+1)
      f3.get(posLocal); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
      f3.op(OP.i64_extend_i32_u); f3.i64(32); f3.op(OP.i64_shl);
      f3.get(posLocal); f3.i32(1); f3.op(OP.i32_add); f3.op(OP.i64_extend_i32_u); f3.op(OP.i64_or); f3.set(pB);

      f3.get(idxA);
      f3.get(pA); f3.get(pB); f3.get(pA); f3.get(pB); f3.op(OP.i64_le_u); f3.op(OP.select);
      f3.tee(pA);
      f3.store64(RMQ_PAIR_PTR);

      for (let lv = 1; lv <= 4; lv++) {
        const step = 1 << lv;
        const prevOff = (lv - 1) << 12;
        const curOff = lv << 12;
        f3.get(posLocal); f3.i32(step); f3.op(OP.i32_add); f3.i32(511); f3.op(OP.i32_and); f3.i32(3); f3.op(OP.i32_shl); f3.set(idxB);
        f3.get(idxB); f3.load64(RMQ_PAIR_PTR + prevOff); f3.set(pB);
        f3.get(idxA);
        f3.get(pA); f3.get(pB); f3.get(pA); f3.get(pB); f3.op(OP.i64_le_u); f3.op(OP.select);
        if (lv < 4) f3.tee(pA);
        f3.store64(RMQ_PAIR_PTR + curOff);
      }
    };

    // Init backJump[0..B] = 0
    f3.get(B); f3.i32(258); f3.op(OP.i32_sub); f3.set(tailLimit);
    f3.i32(BACK_JUMP_PTR); f3.i32(0); f3.get(B); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.memFill();

    // Init dpCost[B+1 .. B+260] = 0xffffffff and (if useRmq) RMQ[B+32 .. B]
    f3.get(B); f3.i32(1); f3.op(OP.i32_add); f3.set(rel);
    f3.block(() => {
      f3.loop(() => {
        f3.get(rel); f3.get(B); f3.i32(260); f3.op(OP.i32_add); f3.op(OP.i32_gt_s); f3.brIf(1);
        f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.i32(-1); f3.store32(DP_COST_PTR);
        f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.set(rel);
        f3.br(0);
      });
    });
    f3.get(B); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(DP_COST_PTR);
    f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
    f3.if_(() => {
      f3.get(B); f3.i32(32); f3.op(OP.i32_add); f3.set(q);
      f3.block(() => {
        f3.loop(() => {
          f3.get(q); f3.get(B); f3.op(OP.i32_lt_s); f3.brIf(1);
          updateRmq(q);
          f3.get(q); f3.i32(1); f3.op(OP.i32_sub); f3.set(q);
          f3.br(0);
        });
      });
    });

    // Backward DP loop: rel = B - 1 down to 0
    f3.get(B); f3.i32(1); f3.op(OP.i32_sub); f3.set(rel);
    f3.block(() => {
      f3.loop(() => {
        f3.get(rel); f3.i32(0); f3.op(OP.i32_lt_s); f3.brIf(1);

        f3.block(() => {
          // Run258 backward streak plateau skip (rLen >= 1040 && rel + 258 <= B)
          f3.get(rel); f3.i32(258); f3.op(OP.i32_add); f3.get(B); f3.op(OP.i32_le_s);
          f3.if_(() => {
            f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.load32(RUN258_LEN_PTR); f3.tee(rLen);
            f3.i32(1040); f3.op(OP.i32_ge_s);
            f3.if_(() => {
              f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(RUN258_DIST_PTR); f3.set(d0);
              distCostExpr(() => f3.get(d0)); f3.set(dc);
              f3.get(dc); f3.i32(258 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add); f3.set(c258);
              f3.get(dc); f3.i32(257 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add); f3.set(c257);
              f3.get(dc); f3.i32(3 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add); f3.set(c3);

              f3.get(c258); f3.get(minLitCost); f3.i32(258); f3.op(OP.i32_mul); f3.op(OP.i32_le_u);
              f3.if_(() => {
                f3.get(c258); f3.i32(257); f3.op(OP.i32_mul);
                f3.get(c257); f3.i32(258); f3.op(OP.i32_mul);
                f3.op(OP.i32_le_u);
                f3.if_(() => {
                  f3.get(c258); f3.i32(3); f3.op(OP.i32_mul);
                  f3.get(c3); f3.i32(258); f3.op(OP.i32_mul);
                  f3.op(OP.i32_le_u);
                  f3.if_(() => {
                    f3.get(rel); f3.get(rLen); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_add); f3.set(S);
                    f3.get(rel); f3.i32(515); f3.op(OP.i32_sub); f3.set(tailEnd);

                    // Step 1: exact 4-edge DP over right tail q = rel down to tailEnd
                    f3.get(rel); f3.set(q);
                    f3.block(() => {
                      f3.loop(() => {
                        f3.get(q); f3.get(tailEnd); f3.op(OP.i32_lt_s); f3.brIf(1);
                        f3.get(rawPtr); f3.get(bStart); f3.get(q); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
                        f3.i32(2); f3.op(OP.i32_shl); f3.load32(LIT_COST_PTR);
                        f3.get(q); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                        f3.op(OP.i32_add); f3.set(bestC);
                        f3.i32(1); f3.set(bestL);
                        f3.i32(0); f3.set(bestD);

                        f3.get(c258); f3.get(q); f3.i32(258); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(258); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                        f3.get(c257); f3.get(q); f3.i32(257); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(257); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                        f3.get(c3); f3.get(q); f3.i32(3); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(3); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                        f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.get(bestC); f3.store32(DP_COST_PTR);
                        f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestL); f3.store16(BACK_LEN_PTR);
                        f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestD); f3.store16(BACK_DIST_PTR);
                        f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
                        f3.if_(() => { updateRmq(q); });

                        f3.get(q); f3.i32(1); f3.op(OP.i32_sub); f3.set(q);
                        f3.br(0);
                      });
                    });

                    // Step 2: jump all 258 residues to [S..S+257] and [S+258..S+515]
                    f3.i32(0); f3.set(k);
                    f3.block(() => {
                      f3.loop(() => {
                        f3.get(k); f3.i32(258); f3.op(OP.i32_ge_s); f3.brIf(1);
                        f3.get(tailEnd); f3.get(k); f3.op(OP.i32_add); f3.set(q);
                        f3.get(q); f3.get(S); f3.op(OP.i32_sub); f3.i32(258); f3.op(OP.i32_div_s); f3.set(steps);
                        f3.get(q); f3.get(steps); f3.i32(258); f3.op(OP.i32_mul); f3.op(OP.i32_sub); f3.set(qDest);

                        f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                        f3.get(steps); f3.get(c258); f3.op(OP.i32_mul); f3.op(OP.i32_add); f3.set(c);
                        f3.get(qDest); f3.i32(2); f3.op(OP.i32_shl); f3.get(c); f3.store32(DP_COST_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.i32(258); f3.store16(BACK_LEN_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.get(d0); f3.store16(BACK_DIST_PTR);
                        f3.get(qDest); f3.i32(2); f3.op(OP.i32_shl); f3.get(steps); f3.store32(BACK_JUMP_PTR);

                        f3.get(qDest); f3.i32(258); f3.op(OP.i32_add); f3.set(qDest);
                        f3.get(steps); f3.i32(1); f3.op(OP.i32_sub); f3.set(steps);
                        f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                        f3.get(steps); f3.get(c258); f3.op(OP.i32_mul); f3.op(OP.i32_add); f3.set(c);
                        f3.get(qDest); f3.i32(2); f3.op(OP.i32_shl); f3.get(c); f3.store32(DP_COST_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.i32(258); f3.store16(BACK_LEN_PTR);
                        f3.get(qDest); f3.i32(1); f3.op(OP.i32_shl); f3.get(d0); f3.store16(BACK_DIST_PTR);
                        f3.get(qDest); f3.i32(2); f3.op(OP.i32_shl); f3.get(steps); f3.store32(BACK_JUMP_PTR);

                        f3.get(k); f3.i32(1); f3.op(OP.i32_add); f3.set(k);
                        f3.br(0);
                      });
                    });

                    // Step 3: refine S+257 down to S
                    f3.get(S); f3.i32(257); f3.op(OP.i32_add); f3.set(q);
                    f3.block(() => {
                      f3.loop(() => {
                        f3.get(q); f3.get(S); f3.op(OP.i32_lt_s); f3.brIf(1);
                        f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.set(bestC);

                        f3.get(rawPtr); f3.get(bStart); f3.get(q); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
                        f3.i32(2); f3.op(OP.i32_shl); f3.load32(LIT_COST_PTR);
                        f3.get(q); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                        f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => {
                          f3.get(c); f3.set(bestC);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.get(c); f3.store32(DP_COST_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.i32(1); f3.store16(BACK_LEN_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.i32(0); f3.store16(BACK_DIST_PTR);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(BACK_JUMP_PTR);
                        });

                        f3.get(c3); f3.get(q); f3.i32(3); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => {
                          f3.get(c); f3.set(bestC);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.get(c); f3.store32(DP_COST_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.i32(3); f3.store16(BACK_LEN_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.get(d0); f3.store16(BACK_DIST_PTR);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(BACK_JUMP_PTR);
                        });

                        f3.get(c257); f3.get(q); f3.i32(257); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => {
                          f3.get(c); f3.set(bestC);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.get(c); f3.store32(DP_COST_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.i32(257); f3.store16(BACK_LEN_PTR);
                          f3.get(q); f3.i32(1); f3.op(OP.i32_shl); f3.get(d0); f3.store16(BACK_DIST_PTR);
                          f3.get(q); f3.i32(2); f3.op(OP.i32_shl); f3.i32(0); f3.store32(BACK_JUMP_PTR);
                        });
                        f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
                        f3.if_(() => { updateRmq(q); });
                        f3.get(q); f3.i32(1); f3.op(OP.i32_sub); f3.set(q);
                        f3.br(0);
                      });
                    });

                    f3.get(S); f3.set(rel);
                    f3.br(5);
                  });
                });
              });
            });
          });

          // Fast single-258-RLE check for runs 2..1039 (d <= 4, both rel & rel+1 share identical 258-match)
          f3.get(rel); f3.i32(259); f3.op(OP.i32_add); f3.get(B); f3.op(OP.i32_le_s);
          f3.if_(() => {
            f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.load32(RUN258_LEN_PTR); f3.i32(1); f3.op(OP.i32_ge_s);
            f3.if_(() => {
              f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(RUN258_LEN_PTR); f3.i32(1); f3.op(OP.i32_gt_s);
              f3.if_(() => {
                f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(RUN258_DIST_PTR); f3.tee(d0);
                f3.i32(4); f3.op(OP.i32_le_s);
                f3.if_(() => {
                distCostExpr(() => f3.get(d0)); f3.set(dc);

                f3.get(rawPtr); f3.get(bStart); f3.get(rel); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
                f3.i32(2); f3.op(OP.i32_shl); f3.load32(LIT_COST_PTR);
                f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                f3.op(OP.i32_add); f3.set(bestC);
                f3.i32(1); f3.set(bestL);
                f3.i32(0); f3.set(bestD);

                f3.get(dc); f3.i32(258 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                f3.get(rel); f3.i32(258); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                f3.op(OP.i32_add); f3.set(c);
                f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(258); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                f3.get(dc); f3.i32(257 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                f3.get(rel); f3.i32(257); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                f3.op(OP.i32_add); f3.set(c);
                f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(257); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                f3.get(dc); f3.i32(3 * 4); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                f3.get(rel); f3.i32(3); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                f3.op(OP.i32_add); f3.set(c);
                f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                f3.if_(() => { f3.get(c); f3.set(bestC); f3.i32(3); f3.set(bestL); f3.get(d0); f3.set(bestD); });

                f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.get(bestC); f3.store32(DP_COST_PTR);
                f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestL); f3.store16(BACK_LEN_PTR);
                f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestD); f3.store16(BACK_DIST_PTR);
                f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
                f3.if_(() => { updateRmq(rel); });
                f3.br(4);
                });
              });
            });
          });

          // Literal transition
          f3.get(rawPtr); f3.get(bStart); f3.get(rel); f3.op(OP.i32_add); f3.op(OP.i32_add); f3.load8u(0);
          f3.i32(2); f3.op(OP.i32_shl); f3.load32(LIT_COST_PTR);
          f3.get(rel); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
          f3.op(OP.i32_add); f3.set(bestC);
          f3.i32(1); f3.set(bestL);
          f3.i32(0); f3.set(bestD);

          f3.get(rel); f3.i32(0); f3.load32(MBASE_PTR); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(MSTART_PTR); f3.set(ms);
          f3.get(rel); f3.i32(0); f3.load32(MBASE_PTR); f3.op(OP.i32_add); f3.i32(1); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(MSTART_PTR); f3.set(me);

          f3.get(ms); f3.get(me); f3.op(OP.i32_lt_s);
          f3.if_(() => {
            f3.get(me); f3.get(ms); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_eq);
            f3.get(useRmq); f3.i32(2); f3.op(OP.i32_and);
            f3.op(OP.i32_or);
            f3.if_(
              () => {
                f3.i32(0); f3.set(pLen);
                f3.get(me); f3.i32(1); f3.op(OP.i32_sub); f3.tee(m);
                f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MLEN_PTR); f3.set(lMax);
                f3.get(rel); f3.get(tailLimit); f3.op(OP.i32_gt_s);
                f3.if_(() => {
                  f3.get(B); f3.get(rel); f3.op(OP.i32_sub); f3.tee(c);
                  f3.get(lMax); f3.op(OP.i32_lt_s);
                  f3.if_(() => { f3.get(c); f3.set(lMax); });
                });
                f3.get(lMax); f3.i32(3); f3.op(OP.i32_ge_s);
                f3.if_(() => {
                  f3.get(m); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MDIST_PTR); f3.set(d);
                  distCostExpr(() => f3.get(d)); f3.set(dc);
                  f3.i32(0); f3.get(lMax); f3.store16(PARETO_LEN_PTR);
                  f3.i32(0); f3.get(d); f3.store16(PARETO_DIST_PTR);
                  f3.i32(0); f3.get(dc); f3.store32(PARETO_DC_PTR);
                  f3.i32(1); f3.set(pLen);
                });
              },
              () => {
                // Backward Pareto Prefix-Dominance Scan (m = me - 1 down to ms)
                f3.i32(0); f3.set(pLen);
                f3.i32(-1); f3.set(minDC);
                f3.get(me); f3.i32(1); f3.op(OP.i32_sub); f3.set(m);
                f3.block(() => {
                  f3.loop(() => {
                    f3.get(m); f3.get(ms); f3.op(OP.i32_lt_s); f3.brIf(1);
                    f3.get(m); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MLEN_PTR); f3.set(lMax);
                    f3.get(rel); f3.get(tailLimit); f3.op(OP.i32_gt_s);
                    f3.if_(() => {
                      f3.get(B); f3.get(rel); f3.op(OP.i32_sub); f3.tee(c);
                      f3.get(lMax); f3.op(OP.i32_lt_s);
                      f3.if_(() => { f3.get(c); f3.set(lMax); });
                      f3.get(lMax); f3.i32(3); f3.op(OP.i32_lt_s); f3.brIf(2);
                    });
                    f3.get(m); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(MDIST_PTR); f3.set(d);
                    distCostExpr(() => f3.get(d)); f3.set(dc);
                    f3.get(dc); f3.get(minDC); f3.op(OP.i32_lt_u);
                    f3.if_(() => {
                      f3.get(dc); f3.set(minDC);
                      f3.get(pLen); f3.i32(0); f3.op(OP.i32_gt_s);
                      f3.if_(
                        () => {
                          f3.get(pLen); f3.i32(1); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_shl);
                          f3.load16u(PARETO_LEN_PTR); f3.get(lMax); f3.op(OP.i32_eq);
                          f3.if_(
                            () => {
                              f3.get(pLen); f3.i32(1); f3.op(OP.i32_sub); f3.tee(c);
                              f3.i32(1); f3.op(OP.i32_shl); f3.get(d); f3.store16(PARETO_DIST_PTR);
                              f3.get(c); f3.i32(2); f3.op(OP.i32_shl); f3.get(dc); f3.store32(PARETO_DC_PTR);
                            },
                            () => {
                              f3.get(pLen); f3.i32(64); f3.op(OP.i32_lt_s);
                              f3.if_(() => {
                                f3.get(pLen); f3.i32(1); f3.op(OP.i32_shl); f3.get(lMax); f3.store16(PARETO_LEN_PTR);
                                f3.get(pLen); f3.i32(1); f3.op(OP.i32_shl); f3.get(d); f3.store16(PARETO_DIST_PTR);
                                f3.get(pLen); f3.i32(2); f3.op(OP.i32_shl); f3.get(dc); f3.store32(PARETO_DC_PTR);
                                f3.get(pLen); f3.i32(1); f3.op(OP.i32_add); f3.set(pLen);
                              });
                            },
                          );
                        },
                        () => {
                          f3.i32(0); f3.get(lMax); f3.store16(PARETO_LEN_PTR);
                          f3.i32(0); f3.get(d); f3.store16(PARETO_DIST_PTR);
                          f3.i32(0); f3.get(dc); f3.store32(PARETO_DC_PTR);
                          f3.i32(1); f3.set(pLen);
                        },
                      );
                    });
                    f3.get(m); f3.i32(1); f3.op(OP.i32_sub); f3.set(m);
                    f3.br(0);
                  });
                });
              },
            );

            // Forward Pareto Frontier Evaluation (pi = pLen - 1 down to 0, strictly increasing lMax)
            f3.i32(2); f3.set(prevL);
            f3.i32(0); f3.set(symIdx);
            f3.get(pLen); f3.i32(1); f3.op(OP.i32_sub); f3.set(pi);
            f3.block(() => {
              f3.loop(() => {
                f3.get(pi); f3.i32(0); f3.op(OP.i32_lt_s); f3.brIf(1);
                f3.get(pi); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(PARETO_LEN_PTR); f3.set(lMax);
                f3.get(pi); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(PARETO_DIST_PTR); f3.set(d);
                f3.get(pi); f3.i32(2); f3.op(OP.i32_shl); f3.load32(PARETO_DC_PTR); f3.set(dc);

                // Lengths 3..10 directly via dpCost[rel + l]
                f3.block(() => {
                  f3.loop(() => {
                    f3.get(prevL); f3.i32(10); f3.op(OP.i32_ge_s); f3.brIf(1);
                    f3.get(prevL); f3.get(lMax); f3.op(OP.i32_ge_s); f3.brIf(1);
                    f3.get(prevL); f3.i32(1); f3.op(OP.i32_add); f3.set(prevL);
                    f3.get(dc);
                    f3.get(prevL); f3.i32(2); f3.op(OP.i32_shl); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                    f3.get(rel); f3.get(prevL); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                    f3.op(OP.i32_add); f3.set(c);
                    f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                    f3.if_(() => {
                      f3.get(c); f3.set(bestC);
                      f3.get(prevL); f3.set(bestL);
                      f3.get(d); f3.set(bestD);
                    });
                    f3.br(0);
                  });
                });

                f3.get(prevL); f3.get(lMax); f3.op(OP.i32_lt_s);
                f3.if_(() => {
                  f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
                  f3.if_(
                    () => {
                      // Exact lengths 11..257 via O(1) Ring-RMQ
                      f3.block(() => {
                        f3.loop(() => {
                          f3.get(symIdx); f3.i32(20); f3.op(OP.i32_ge_s); f3.brIf(1);
                          f3.get(prevL); f3.get(lMax); f3.op(OP.i32_ge_s); f3.brIf(1);
                          f3.get(symIdx); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(SYM_START_PTR); f3.set(sLo);
                          f3.get(symIdx); f3.i32(1); f3.op(OP.i32_add); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(SYM_START_PTR); f3.i32(1); f3.op(OP.i32_sub); f3.set(sHi);

                          f3.get(sHi); f3.get(prevL); f3.op(OP.i32_le_s);
                          f3.if_(() => {
                            f3.get(symIdx); f3.i32(1); f3.op(OP.i32_add); f3.set(symIdx);
                            f3.br(1);
                          });

                          f3.get(prevL); f3.i32(1); f3.op(OP.i32_add); f3.tee(a);
                          f3.get(sLo); f3.op(OP.i32_lt_s);
                          f3.if_(() => { f3.get(sLo); f3.set(a); });
                          f3.get(lMax); f3.get(sHi); f3.op(OP.i32_lt_s);
                          f3.if_(() => { f3.get(lMax); f3.set(b); }, () => { f3.get(sHi); f3.set(b); });

                          f3.get(b); f3.get(a); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_add); f3.tee(winLen);
                          f3.i32(1); f3.op(OP.i32_eq);
                          f3.if_(
                            () => {
                              f3.get(rel); f3.get(a); f3.op(OP.i32_add); f3.tee(idxA);
                              f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR); f3.set(cA);
                            },
                            () => {
                              f3.get(a); f3.get(sLo); f3.op(OP.i32_eq);
                              f3.get(b); f3.get(sHi); f3.op(OP.i32_eq);
                              f3.op(OP.i32_and);
                              f3.get(symIdx); f3.i32(19); f3.op(OP.i32_lt_s);
                              f3.op(OP.i32_and);
                              f3.if_(
                                () => {
                                  // Full symbol: single branchless i64 load
                                  f3.get(symIdx); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(SYM_ROW_PTR);
                                  f3.get(rel); f3.get(sLo); f3.op(OP.i32_add); f3.i32(511); f3.op(OP.i32_and); f3.i32(3); f3.op(OP.i32_shl);
                                  f3.op(OP.i32_add); f3.load64(RMQ_PAIR_PTR); f3.set(pA);
                                },
                                () => {
                                  f3.get(winLen); f3.load8u(LOG2_PTR); f3.set(lvl);
                                  f3.i32(1); f3.get(lvl); f3.op(OP.i32_shl); f3.set(k);
                                  f3.get(lvl); f3.i32(1); f3.op(OP.i32_sub); f3.i32(12); f3.op(OP.i32_shl); f3.set(rowBase);
                                  f3.get(rel); f3.get(a); f3.op(OP.i32_add); f3.i32(511); f3.op(OP.i32_and); f3.i32(3); f3.op(OP.i32_shl); f3.set(idxA);
                                  f3.get(rel); f3.get(b); f3.op(OP.i32_add); f3.get(k); f3.op(OP.i32_sub); f3.i32(1); f3.op(OP.i32_add);
                                  f3.i32(511); f3.op(OP.i32_and); f3.i32(3); f3.op(OP.i32_shl); f3.set(idxB);

                                  f3.get(rowBase); f3.get(idxA); f3.op(OP.i32_add); f3.load64(RMQ_PAIR_PTR); f3.set(pA);
                                  f3.get(rowBase); f3.get(idxB); f3.op(OP.i32_add); f3.load64(RMQ_PAIR_PTR); f3.set(pB);
                                  f3.get(pA); f3.get(pB); f3.get(pA); f3.get(pB); f3.op(OP.i64_le_u); f3.op(OP.select); f3.set(pA);
                                },
                              );
                              f3.get(pA); f3.i64(32); f3.op(OP.i64_shr_u); f3.op(OP.i32_wrap_i64); f3.set(cA);
                              f3.get(pA); f3.op(OP.i32_wrap_i64); f3.set(idxA);
                            },
                          );

                          f3.get(dc);
                          f3.get(sLo); f3.i32(2); f3.op(OP.i32_shl); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                          f3.get(cA); f3.op(OP.i32_add); f3.set(c);
                          f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                          f3.if_(() => {
                            f3.get(c); f3.set(bestC);
                            f3.get(idxA); f3.get(rel); f3.op(OP.i32_sub); f3.set(bestL);
                            f3.get(d); f3.set(bestD);
                          });

                          f3.get(lMax); f3.get(sHi); f3.op(OP.i32_le_s); f3.brIf(1);
                          f3.get(symIdx); f3.i32(1); f3.op(OP.i32_add); f3.set(symIdx);
                          f3.br(0);
                        });
                      });
                    },
                    () => {
                      // Fast early-iter path: BUCKET_LENS + lMax-1 (with zero RMQ updates)
                      f3.i32(0); f3.set(bi);
                      f3.block(() => {
                        f3.loop(() => {
                          f3.get(bi); f3.get(numBuckets); f3.op(OP.i32_ge_s); f3.brIf(1);
                          f3.get(bi); f3.i32(1); f3.op(OP.i32_shl); f3.load16u(BUCKET_LENS_PTR); f3.set(l);
                          f3.get(l); f3.get(lMax); f3.op(OP.i32_ge_s); f3.brIf(1);
                          f3.get(l); f3.get(prevL); f3.op(OP.i32_gt_s);
                          f3.if_(() => {
                            f3.get(dc); f3.get(l); f3.i32(2); f3.op(OP.i32_shl); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                            f3.get(rel); f3.get(l); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                            f3.op(OP.i32_add); f3.set(c);
                            f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                            f3.if_(() => { f3.get(c); f3.set(bestC); f3.get(l); f3.set(bestL); f3.get(d); f3.set(bestD); });
                          });
                          f3.get(bi); f3.i32(1); f3.op(OP.i32_add); f3.set(bi);
                          f3.br(0);
                        });
                      });
                      f3.get(lMax); f3.i32(1); f3.op(OP.i32_sub); f3.set(l);
                      f3.get(l); f3.get(prevL); f3.op(OP.i32_gt_s);
                      f3.if_(() => {
                        f3.get(dc); f3.get(l); f3.i32(2); f3.op(OP.i32_shl); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                        f3.get(rel); f3.get(l); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                        f3.op(OP.i32_add); f3.set(c);
                        f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                        f3.if_(() => { f3.get(c); f3.set(bestC); f3.get(l); f3.set(bestL); f3.get(d); f3.set(bestD); });
                      });
                    },
                  );

                  // Length lMax (or 258) check
                  f3.get(dc);
                  f3.get(lMax); f3.i32(2); f3.op(OP.i32_shl); f3.load32(LEN_COST_PTR); f3.op(OP.i32_add);
                  f3.get(rel); f3.get(lMax); f3.op(OP.i32_add); f3.i32(2); f3.op(OP.i32_shl); f3.load32(DP_COST_PTR);
                  f3.op(OP.i32_add); f3.set(c);
                  f3.get(c); f3.get(bestC); f3.op(OP.i32_lt_u);
                  f3.if_(() => {
                    f3.get(c); f3.set(bestC);
                    f3.get(lMax); f3.set(bestL);
                    f3.get(d); f3.set(bestD);
                  });

                  f3.get(lMax); f3.set(prevL);
                });

                f3.get(pi); f3.i32(1); f3.op(OP.i32_sub); f3.set(pi);
                f3.br(0);
              });
            });
          });

          // Store finalized dpCost[rel], backLen[rel], backDist[rel], and update RMQ if enabled
          f3.get(rel); f3.i32(2); f3.op(OP.i32_shl); f3.get(bestC); f3.store32(DP_COST_PTR);
          f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestL); f3.store16(BACK_LEN_PTR);
          f3.get(rel); f3.i32(1); f3.op(OP.i32_shl); f3.get(bestD); f3.store16(BACK_DIST_PTR);
          f3.get(useRmq); f3.i32(1); f3.op(OP.i32_and);
          f3.if_(() => { updateRmq(rel); });
        });

        f3.get(rel); f3.i32(1); f3.op(OP.i32_sub); f3.set(rel);
        f3.br(0);
      });
    });
  }

  // ---- Function 4: lzRowReset() ----
  const f4 = new CodeEmit();
  {
    f4.i32(HC3_HEAD_PTR);
    f4.i32(0xff);
    f4.i32(65536 * 4);
    f4.memFill();
  }

  // ---- Function 5: lzRowCommit(bufPtr, fromPos, toPos) ----
  const f5 = new CodeEmit();
  {
    const bufPtr = 0, fromPos = 1, toPos = 2;
    const p = 3, lim = 4, b0 = 5, b1 = 6, b2 = 7, h = 8, slot = 9;
    f5.get(toPos); f5.i32(2); f5.op(OP.i32_sub); f5.set(lim);
    f5.get(fromPos); f5.i32(2); f5.op(OP.i32_sub); f5.tee(p);
    f5.i32(0); f5.op(OP.i32_lt_s);
    f5.if_(() => { f5.i32(0); f5.set(p); });
    f5.block(() => {
      f5.loop(() => {
        f5.get(p); f5.get(lim); f5.op(OP.i32_ge_s); f5.brIf(1);
        f5.get(bufPtr); f5.get(p); f5.op(OP.i32_add); f5.load8u(0); f5.set(b0);
        f5.get(bufPtr); f5.get(p); f5.op(OP.i32_add); f5.load8u(1); f5.set(b1);
        f5.get(bufPtr); f5.get(p); f5.op(OP.i32_add); f5.load8u(2); f5.set(b2);

        f5.get(p); f5.i32(32767); f5.op(OP.i32_and); f5.i32(2); f5.op(OP.i32_shl); f5.set(slot);

        f5.get(b0); f5.i32(14); f5.op(OP.i32_shl);
        f5.get(b1); f5.i32(7); f5.op(OP.i32_shl); f5.op(OP.i32_xor);
        f5.get(b2); f5.op(OP.i32_xor);
        f5.i32(-1640531527); f5.op(OP.i32_mul);
        f5.i32(16); f5.op(OP.i32_shr_u);
        f5.i32(2); f5.op(OP.i32_shl); f5.set(h);
        f5.get(slot); f5.get(h); f5.load32(HC3_HEAD_PTR); f5.store32(HC3_PREV_PTR);
        f5.get(h); f5.get(p); f5.store32(HC3_HEAD_PTR);

        f5.get(p); f5.i32(1); f5.op(OP.i32_add); f5.set(p);
        f5.br(0);
      });
    });
  }

  // ---- Function 6: lzRowScore(bufPtr, basePos, scoreStart, scoreEnd, bpp, numProbes, chainDepth, useCosts) ----
  const f6 = new CodeEmit();
  {
    const bufPtr = 0, basePos = 1, scoreStart = 2, scoreEnd = 3;
    const bpp = 4, numProbes = 5, chainDepth = 6, useCosts = 7;
    const p = 8, maxLen = 9, minPos = 10, bestL = 11, bestD = 12;
    const b0 = 13, b1 = 14, b2 = 15, cur = 16, l = 17;
    const steps = 18, h = 19, pi = 20, pd = 21;
    const q = 22, qEnd = 23, mCost = 24, litSum = 25, k = 26, tmpXor = 27;

    const bufAt = (idxExpr: () => void) => {
      f6.get(bufPtr);
      idxExpr();
      f6.op(OP.i32_add);
      f6.load8u(0);
    };

    const extendMatchF6 = () => {
      f6.block(() => {
        f6.loop(() => {
          f6.get(l); f6.i32(4); f6.op(OP.i32_add); f6.get(maxLen); f6.op(OP.i32_gt_s); f6.brIf(1);
          f6.get(bufPtr); f6.get(cur); f6.op(OP.i32_add); f6.get(l); f6.op(OP.i32_add); f6.load32u(0);
          f6.get(bufPtr); f6.get(p); f6.op(OP.i32_add); f6.get(l); f6.op(OP.i32_add); f6.load32u(0);
          f6.op(OP.i32_xor); f6.tee(tmpXor);
          f6.if_(() => {
            f6.get(l);
            f6.get(tmpXor); f6.op(OP.i32_ctz); f6.i32(3); f6.op(OP.i32_shr_u);
            f6.op(OP.i32_add); f6.set(l);
            f6.br(2);
          });
          f6.get(l); f6.i32(4); f6.op(OP.i32_add); f6.set(l);
          f6.br(0);
        });
      });
      f6.block(() => {
        f6.loop(() => {
          f6.get(l); f6.get(maxLen); f6.op(OP.i32_ge_s); f6.brIf(1);
          bufAt(() => { f6.get(cur); f6.get(l); f6.op(OP.i32_add); });
          bufAt(() => { f6.get(p); f6.get(l); f6.op(OP.i32_add); });
          f6.op(OP.i32_ne); f6.brIf(1);
          f6.get(l); f6.i32(1); f6.op(OP.i32_add); f6.set(l);
          f6.br(0);
        });
      });
    };

    const emitLiteral = (symExpr: () => void) => {
      symExpr();
      f6.i32(2); f6.op(OP.i32_shl);
      f6.tee(k);
      f6.get(k); f6.load32(LZ_LIT_FREQ_PTR); f6.i32(1); f6.op(OP.i32_add);
      f6.store32(LZ_LIT_FREQ_PTR);
    };

    const emitMatchFreq = (lenLocal: number, distLocal: number) => {
      f6.get(lenLocal); f6.i32(1); f6.op(OP.i32_shl); f6.load16u(LEN_TO_SYM_PTR);
      f6.i32(2); f6.op(OP.i32_shl); f6.tee(k);
      f6.get(k); f6.load32(LZ_LIT_FREQ_PTR); f6.i32(1); f6.op(OP.i32_add);
      f6.store32(LZ_LIT_FREQ_PTR);

      f6.get(distLocal); f6.load8u(DIST_TO_SYM_PTR);
      f6.i32(2); f6.op(OP.i32_shl); f6.tee(k);
      f6.get(k); f6.load32(LZ_DIST_FREQ_PTR); f6.i32(1); f6.op(OP.i32_add);
      f6.store32(LZ_DIST_FREQ_PTR);
    };

    const insLocalAt = (posExpr: () => void) => {
      posExpr(); f6.set(q);
      f6.get(q); f6.get(basePos); f6.op(OP.i32_ge_s);
      f6.if_(() => {
        f6.get(q); f6.i32(2); f6.op(OP.i32_add); f6.get(scoreEnd); f6.op(OP.i32_lt_s);
        f6.if_(() => {
          bufAt(() => f6.get(q)); f6.i32(14); f6.op(OP.i32_shl);
          bufAt(() => { f6.get(q); f6.i32(1); f6.op(OP.i32_add); }); f6.i32(7); f6.op(OP.i32_shl); f6.op(OP.i32_xor);
          bufAt(() => { f6.get(q); f6.i32(2); f6.op(OP.i32_add); }); f6.op(OP.i32_xor);
          f6.i32(-1640531527); f6.op(OP.i32_mul);
          f6.i32(18); f6.op(OP.i32_shr_u);
          f6.i32(2); f6.op(OP.i32_shl); f6.set(h);
          f6.get(q); f6.get(basePos); f6.op(OP.i32_sub); f6.i32(2); f6.op(OP.i32_shl);
          f6.get(h); f6.load32(LZ_LH3_PTR);
          f6.store32(LZ_LP3_PTR);
          f6.get(h); f6.get(q); f6.store32(LZ_LH3_PTR);
        });
      });
    };

    // Zero lit/dist freqs & init LH3
    f6.i32(LZ_LIT_FREQ_PTR); f6.i32(0); f6.i32(286 * 4); f6.memFill();
    f6.i32(256 * 4); f6.i32(1); f6.store32(LZ_LIT_FREQ_PTR);
    f6.i32(LZ_DIST_FREQ_PTR); f6.i32(0); f6.i32(30 * 4); f6.memFill();
    f6.i32(LZ_LH3_PTR); f6.i32(0xff); f6.i32(16384 * 4); f6.memFill();

    f6.get(scoreStart); f6.set(p);

    f6.block(() => {
      f6.loop(() => {
        f6.get(p); f6.get(scoreEnd); f6.op(OP.i32_ge_s); f6.brIf(1);

        f6.get(scoreEnd); f6.get(p); f6.op(OP.i32_sub); f6.tee(maxLen);
        f6.i32(258); f6.op(OP.i32_gt_s);
        f6.if_(() => { f6.i32(258); f6.set(maxLen); });

        f6.get(p); f6.i32(32767); f6.op(OP.i32_sub); f6.tee(minPos);
        f6.i32(0); f6.op(OP.i32_lt_s);
        f6.if_(() => { f6.i32(0); f6.set(minPos); });

        f6.i32(0); f6.set(bestL);
        f6.i32(0); f6.set(bestD);

        f6.get(maxLen); f6.i32(3); f6.op(OP.i32_ge_s);
        f6.if_(() => {
          bufAt(() => f6.get(p)); f6.set(b0);
          bufAt(() => { f6.get(p); f6.i32(1); f6.op(OP.i32_add); }); f6.set(b1);
          bufAt(() => { f6.get(p); f6.i32(2); f6.op(OP.i32_add); }); f6.set(b2);

          // 1) dist=1 check
          f6.get(p); f6.i32(1); f6.op(OP.i32_ge_s);
          f6.if_(() => {
            bufAt(() => { f6.get(p); f6.i32(1); f6.op(OP.i32_sub); }); f6.get(b0); f6.op(OP.i32_eq);
            f6.if_(() => {
              f6.get(b1); f6.get(b0); f6.op(OP.i32_eq);
              f6.if_(() => {
                f6.get(b2); f6.get(b0); f6.op(OP.i32_eq);
                f6.if_(() => {
                  f6.i32(3); f6.set(l);
                  f6.get(p); f6.i32(1); f6.op(OP.i32_sub); f6.set(cur);
                  extendMatchF6();
                  f6.get(l); f6.set(bestL);
                  f6.i32(1); f6.set(bestD);
                });
              });
            });
          });

          // 2) dist=bpp check
          f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_lt_s);
          f6.get(bpp); f6.i32(1); f6.op(OP.i32_gt_s); f6.op(OP.i32_and);
          f6.get(p); f6.get(bpp); f6.op(OP.i32_ge_s); f6.op(OP.i32_and);
          f6.if_(() => {
            f6.get(p); f6.get(bpp); f6.op(OP.i32_sub); f6.set(cur);
            bufAt(() => f6.get(cur)); f6.get(b0); f6.op(OP.i32_eq);
            f6.if_(() => {
              bufAt(() => { f6.get(cur); f6.i32(1); f6.op(OP.i32_add); }); f6.get(b1); f6.op(OP.i32_eq);
              f6.if_(() => {
                bufAt(() => { f6.get(cur); f6.i32(2); f6.op(OP.i32_add); }); f6.get(b2); f6.op(OP.i32_eq);
                f6.if_(() => {
                  f6.i32(3); f6.set(l);
                  extendMatchF6();
                  f6.get(l); f6.get(bestL); f6.op(OP.i32_gt_s);
                  f6.if_(() => { f6.get(l); f6.set(bestL); f6.get(bpp); f6.set(bestD); });
                });
              });
            });
          });

          // 3) Intra-window LH3 (closest matches >= basePos)
          f6.get(b0); f6.i32(14); f6.op(OP.i32_shl);
          f6.get(b1); f6.i32(7); f6.op(OP.i32_shl); f6.op(OP.i32_xor);
          f6.get(b2); f6.op(OP.i32_xor);
          f6.i32(-1640531527); f6.op(OP.i32_mul);
          f6.set(h);
          f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_lt_s);
          f6.get(p); f6.get(basePos); f6.op(OP.i32_gt_s); f6.op(OP.i32_and);
          f6.if_(() => {
            f6.get(h); f6.i32(18); f6.op(OP.i32_shr_u); f6.i32(2); f6.op(OP.i32_shl);
            f6.load32(LZ_LH3_PTR); f6.set(cur);
            f6.i32(0); f6.set(steps);
            f6.block(() => {
              f6.loop(() => {
                f6.get(cur); f6.get(basePos); f6.op(OP.i32_lt_s); f6.brIf(1);
                f6.get(steps); f6.get(chainDepth); f6.op(OP.i32_ge_s); f6.brIf(1);
                f6.get(steps); f6.i32(1); f6.op(OP.i32_add); f6.set(steps);
                bufAt(() => f6.get(cur)); f6.get(b0); f6.op(OP.i32_eq);
                f6.if_(() => {
                  bufAt(() => { f6.get(cur); f6.i32(1); f6.op(OP.i32_add); }); f6.get(b1); f6.op(OP.i32_eq);
                  f6.if_(() => {
                    bufAt(() => { f6.get(cur); f6.i32(2); f6.op(OP.i32_add); }); f6.get(b2); f6.op(OP.i32_eq);
                    f6.if_(() => {
                      f6.i32(3); f6.set(l);
                      extendMatchF6();
                      f6.get(l); f6.get(bestL); f6.op(OP.i32_gt_s);
                      f6.if_(() => {
                        f6.get(l); f6.set(bestL);
                        f6.get(p); f6.get(cur); f6.op(OP.i32_sub); f6.set(bestD);
                      });
                    });
                  });
                });
                f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_eq); f6.brIf(1);
                f6.get(cur); f6.get(basePos); f6.op(OP.i32_sub); f6.i32(2); f6.op(OP.i32_shl);
                f6.load32(LZ_LP3_PTR); f6.set(cur);
                f6.br(0);
              });
            });
          });

          // 4) probeDists check
          f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_lt_s);
          f6.if_(() => {
            f6.i32(0); f6.set(pi);
            f6.block(() => {
              f6.loop(() => {
                f6.get(pi); f6.get(numProbes); f6.op(OP.i32_ge_s); f6.brIf(1);
                f6.get(pi); f6.i32(2); f6.op(OP.i32_shl); f6.load32(PROBE_PTR); f6.set(pd);
                f6.get(p); f6.get(pd); f6.op(OP.i32_sub); f6.tee(cur);
                f6.get(minPos); f6.op(OP.i32_ge_s);
                f6.if_(() => {
                  bufAt(() => f6.get(cur)); f6.get(b0); f6.op(OP.i32_eq);
                  f6.if_(() => {
                    bufAt(() => { f6.get(cur); f6.i32(1); f6.op(OP.i32_add); }); f6.get(b1); f6.op(OP.i32_eq);
                    f6.if_(() => {
                      bufAt(() => { f6.get(cur); f6.i32(2); f6.op(OP.i32_add); }); f6.get(b2); f6.op(OP.i32_eq);
                      f6.if_(() => {
                        f6.i32(3); f6.set(l);
                        extendMatchF6();
                        f6.get(l); f6.get(bestL); f6.op(OP.i32_gt_s);
                        f6.get(l); f6.get(bestL); f6.op(OP.i32_eq); f6.get(pd); f6.get(bestD); f6.op(OP.i32_lt_s); f6.op(OP.i32_and);
                        f6.op(OP.i32_or);
                        f6.if_(() => { f6.get(l); f6.set(bestL); f6.get(pd); f6.set(bestD); });
                      });
                    });
                  });
                });
                f6.get(pi); f6.i32(1); f6.op(OP.i32_add); f6.set(pi);
                f6.br(0);
              });
            });
          });

          // 5) Committed 3-byte HC3
          f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_lt_s);
          f6.if_(() => {
            f6.get(h); f6.i32(16); f6.op(OP.i32_shr_u); f6.i32(2); f6.op(OP.i32_shl);
            f6.load32(HC3_HEAD_PTR); f6.set(cur);
            f6.i32(0); f6.set(steps);
            f6.block(() => {
              f6.loop(() => {
                f6.get(cur); f6.get(minPos); f6.op(OP.i32_lt_s); f6.brIf(1);
                f6.get(steps); f6.get(chainDepth); f6.op(OP.i32_ge_s); f6.brIf(1);
                f6.get(steps); f6.i32(1); f6.op(OP.i32_add); f6.set(steps);
                f6.get(cur); f6.get(p); f6.op(OP.i32_lt_s);
                f6.if_(() => {
                  bufAt(() => f6.get(cur)); f6.get(b0); f6.op(OP.i32_eq);
                  f6.if_(() => {
                    bufAt(() => { f6.get(cur); f6.i32(1); f6.op(OP.i32_add); }); f6.get(b1); f6.op(OP.i32_eq);
                    f6.if_(() => {
                      bufAt(() => { f6.get(cur); f6.i32(2); f6.op(OP.i32_add); }); f6.get(b2); f6.op(OP.i32_eq);
                      f6.if_(() => {
                        f6.i32(3); f6.set(l);
                        extendMatchF6();
                        f6.get(l); f6.get(bestL); f6.op(OP.i32_gt_s);
                        f6.get(l); f6.get(bestL); f6.op(OP.i32_eq); f6.get(p); f6.get(cur); f6.op(OP.i32_sub); f6.get(bestD); f6.op(OP.i32_lt_s); f6.op(OP.i32_and);
                        f6.op(OP.i32_or);
                        f6.if_(() => {
                          f6.get(l); f6.set(bestL);
                          f6.get(p); f6.get(cur); f6.op(OP.i32_sub); f6.set(bestD);
                        });
                      });
                    });
                  });
                });
                f6.get(bestL); f6.get(maxLen); f6.op(OP.i32_eq); f6.brIf(1);
                f6.get(cur); f6.i32(32767); f6.op(OP.i32_and); f6.i32(2); f6.op(OP.i32_shl);
                f6.load32(HC3_PREV_PTR); f6.set(cur);
                f6.br(0);
              });
            });
          });

          // Optional cost profitability check for short matches (bestL 3..5)
          f6.get(useCosts); f6.i32(0); f6.op(OP.i32_ne);
          f6.get(bestL); f6.i32(3); f6.op(OP.i32_ge_s); f6.op(OP.i32_and);
          f6.get(bestL); f6.i32(5); f6.op(OP.i32_le_s); f6.op(OP.i32_and);
          f6.if_(() => {
            f6.get(bestL); f6.i32(2); f6.op(OP.i32_shl); f6.load32(LEN_COST_PTR);
            f6.get(bestD); f6.load8u(DIST_TO_SYM_PTR); f6.i32(2); f6.op(OP.i32_shl); f6.load32(DIST_COST_PTR);
            f6.get(bestD); f6.load8u(DIST_TO_EBITS_PTR); f6.i32(8); f6.op(OP.i32_shl);
            f6.op(OP.i32_add); f6.op(OP.i32_add); f6.set(mCost);
            f6.i32(0); f6.set(litSum);
            f6.i32(0); f6.set(k);
            f6.block(() => {
              f6.loop(() => {
                f6.get(k); f6.get(bestL); f6.op(OP.i32_ge_s); f6.brIf(1);
                bufAt(() => { f6.get(p); f6.get(k); f6.op(OP.i32_add); });
                f6.i32(2); f6.op(OP.i32_shl); f6.load32(LIT_COST_PTR);
                f6.get(litSum); f6.op(OP.i32_add); f6.set(litSum);
                f6.get(k); f6.i32(1); f6.op(OP.i32_add); f6.set(k);
                f6.br(0);
              });
            });
            f6.get(mCost); f6.get(litSum); f6.op(OP.i32_ge_u);
            f6.if_(() => { f6.i32(0); f6.set(bestL); f6.i32(0); f6.set(bestD); });
          });

          // Insert p into LH3
          insLocalAt(() => f6.get(p));
        });

        // Greedy emit + insert skipped positions into LH3
        f6.get(bestL); f6.i32(3); f6.op(OP.i32_ge_s);
        f6.if_(
          () => {
            emitMatchFreq(bestL, bestD);
            f6.get(p); f6.get(bestL); f6.op(OP.i32_add); f6.set(qEnd);
            f6.get(bestL); f6.i32(128); f6.op(OP.i32_lt_s);
            f6.if_(() => {
              f6.get(p); f6.i32(1); f6.op(OP.i32_add); f6.set(k);
              f6.block(() => {
                f6.loop(() => {
                  f6.get(k); f6.get(qEnd); f6.op(OP.i32_ge_s); f6.brIf(1);
                  insLocalAt(() => f6.get(k));
                  f6.get(k); f6.i32(1); f6.op(OP.i32_add); f6.set(k);
                  f6.br(0);
                });
              });
            });
            f6.get(qEnd); f6.set(p);
          },
          () => {
            emitLiteral(() => bufAt(() => f6.get(p)));
            f6.get(p); f6.i32(1); f6.op(OP.i32_add); f6.set(p);
          },
        );
        f6.br(0);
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
    encodeBody(f1, [[35, VAL_I32]]),
    encodeBody(f2, [[4, VAL_I32]]),
    encodeBody(f3, [[41, VAL_I32], [2, VAL_I64]]),
    encodeBody(f4, [[1, VAL_I32]]),
    encodeBody(f5, [[7, VAL_I32]]),
    encodeBody(f6, [[20, VAL_I32]]),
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
  private u32: Uint32Array;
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
    minLitCostU32: number,
    useRmq: number,
    numBuckets: number,
  ) => void;
  private readonly fnLzRowReset: () => void;
  private readonly fnLzRowCommit: (bufPtr: number, fromPos: number, toPos: number) => void;
  private readonly fnLzRowScore: (
    bufPtr: number,
    basePos: number,
    scoreStart: number,
    scoreEnd: number,
    bpp: number,
    numProbes: number,
    chainDepth: number,
    useCosts: number,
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
    const initPages = Math.max(400, Math.ceil(RAW_BASE_PTR / 65536) + 4);
    this.mem = new WebAssembly.Memory({ initial: initPages });
    const mod = buildWasmModule();
    const inst = new WebAssembly.Instance(mod, { env: { mem: this.mem } });
    const exp = inst.exports as {
      resetHead: () => void;
      findMatches: WasmDeflateEngine['fnFindMatches'];
      prepareRun258: WasmDeflateEngine['fnPrepareRun258'];
      optimizeDP: WasmDeflateEngine['fnOptimizeDP'];
      lzRowReset: () => void;
      lzRowCommit: WasmDeflateEngine['fnLzRowCommit'];
      lzRowScore: WasmDeflateEngine['fnLzRowScore'];
    };
    this.fnResetHead = exp.resetHead;
    this.fnFindMatches = exp.findMatches;
    this.fnPrepareRun258 = exp.prepareRun258;
    this.fnOptimizeDP = exp.optimizeDP;
    this.fnLzRowReset = exp.lzRowReset;
    this.fnLzRowCommit = exp.lzRowCommit;
    this.fnLzRowScore = exp.lzRowScore;

    this.u8 = new Uint8Array(this.mem.buffer);
    this.u16 = new Uint16Array(this.mem.buffer);
    this.i32 = new Int32Array(this.mem.buffer);
    this.u32 = new Uint32Array(this.mem.buffer);

    this.u16.set(lenToSym, LEN_TO_SYM_PTR >>> 1);
    this.u8.set(lenToEbits, LEN_TO_EBITS_PTR);
    this.u8.set(distToSym, DIST_TO_SYM_PTR);
    this.u8.set(distToEbits, DIST_TO_EBITS_PTR);
    this.u16.set(bucketLens, BUCKET_LENS_PTR >>> 1);

    const symStarts = Uint16Array.from([
      11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ]);
    this.u16.set(symStarts, SYM_START_PTR >>> 1);
    const symRows = new Uint16Array(20);
    for (let si = 0; si < 20; si++) {
      symRows[si] = (si >> 2) << 12;
    }
    this.u16.set(symRows, SYM_ROW_PTR >>> 1);
    for (let l = 1; l <= 32; l++) {
      this.u8[LOG2_PTR + l] = 31 - Math.clz32(l);
    }
  }

  private ensureBytes(needBytes: number): void {
    const curBytes = this.mem.buffer.byteLength;
    if (needBytes <= curBytes) return;
    const growPages = Math.ceil((needBytes - curBytes) / 65536);
    this.mem.grow(growPages);
    this.u8 = new Uint8Array(this.mem.buffer);
    this.u16 = new Uint16Array(this.mem.buffer);
    this.i32 = new Int32Array(this.mem.buffer);
    this.u32 = new Uint32Array(this.mem.buffer);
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

  setMBase(mBase: number): void {
    this.i32[MBASE_PTR >>> 2] = mBase;
  }

  prepareRun258(B: number, mBase = 0): void {
    this.i32[MBASE_PTR >>> 2] = mBase;
    this.fnPrepareRun258(B);
  }

  optimizeDP(
    bStart: number,
    B: number,
    litCostU32: Uint32Array,
    distCostU32: Uint32Array,
    lenCostU32: Uint32Array,
    minLitCostU32: number,
    useRmq: number,
    numBuckets: number,
    mBase = 0,
  ): { backLen: Uint16Array; backDist: Uint16Array; backJump: Int32Array } {
    this.i32[MBASE_PTR >>> 2] = mBase;
    this.u32.set(litCostU32, LIT_COST_PTR >>> 2);
    this.u32.set(distCostU32, DIST_COST_PTR >>> 2);
    this.u32.set(lenCostU32, LEN_COST_PTR >>> 2);
    this.fnOptimizeDP(this.rawPtr, bStart, B, minLitCostU32, useRmq, numBuckets);
    return {
      backLen: this.u16.subarray(BACK_LEN_PTR >>> 1, (BACK_LEN_PTR >>> 1) + B + 1),
      backDist: this.u16.subarray(BACK_DIST_PTR >>> 1, (BACK_DIST_PTR >>> 1) + B + 1),
      backJump: this.i32.subarray(BACK_JUMP_PTR >>> 2, (BACK_JUMP_PTR >>> 2) + B + 1),
    };
  }

  lzRowInit(maxBufBytes: number, probeDists: number[]): void {
    this.rawPtr = RAW_BASE_PTR;
    this.ensureBytes(RAW_BASE_PTR + maxBufBytes);
    const pIdx = PROBE_PTR >>> 2;
    for (let i = 0; i < probeDists.length; i++) {
      this.i32[pIdx + i] = probeDists[i];
    }
    this.fnLzRowReset();
  }

  lzRowSetCosts(litCostU32: Uint32Array, distCostU32: Uint32Array, lenCostU32: Uint32Array): void {
    this.u32.set(litCostU32, LIT_COST_PTR >>> 2);
    this.u32.set(distCostU32, DIST_COST_PTR >>> 2);
    this.u32.set(lenCostU32, LEN_COST_PTR >>> 2);
  }

  lzRowWrite(offset: number, data: Uint8Array): void {
    this.u8.set(data, this.rawPtr + offset);
  }

  lzRowReadBuf(len: number): Uint8Array {
    return this.u8.slice(this.rawPtr, this.rawPtr + len);
  }

  lzRowCommit(fromPos: number, toPos: number): void {
    this.fnLzRowCommit(this.rawPtr, fromPos, toPos);
  }

  lzRowScore(
    basePos: number,
    scoreStart: number,
    scoreEnd: number,
    bpp: number,
    numProbes: number,
    chainDepth: number,
    useCosts: boolean,
  ): { litFreqs: Int32Array; distFreqs: Int32Array } {
    this.fnLzRowScore(this.rawPtr, basePos, scoreStart, scoreEnd, bpp, numProbes, chainDepth, useCosts ? 1 : 0);
    return {
      litFreqs: this.i32.subarray(LZ_LIT_FREQ_PTR >>> 2, (LZ_LIT_FREQ_PTR >>> 2) + 286),
      distFreqs: this.i32.subarray(LZ_DIST_FREQ_PTR >>> 2, (LZ_DIST_FREQ_PTR >>> 2) + 30),
    };
  }
}
