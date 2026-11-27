import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { zopfliZlib } from './deflate.ts';
import { screenCandidates, type ScreenedCandidate } from './filter.ts';
import { decodePngToRgba, pngOfForm } from './png.ts';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

export function optimizeImage(pngBytes: Uint8Array): Uint8Array {
  const { width, height, rgba } = decodePngToRgba(pngBytes);
  const candidates = screenCandidates(rgba, width, height);

  let bestCand = candidates[0];
  let bestZlib = bestCand.bestZlib;
  let bestTotal = bestCand.bestTotalBytes;

  const rawLen0 = bestCand.raw.length;
  const densePhoto = rawLen0 > 2000000 && bestTotal > 240000;

  // Deterministic finalist selection:
  // Trust SCREEN_OPTS (level 6) winner; on ct0 when uniform filter 0 is within 1.5% of a strip filter, prefer filter 0 (better Zopfli global matches, single run).
  const finalists: ScreenedCandidate[] = [candidates[0]];
  if (
    candidates[0].form.colourType === 0 &&
    candidates[0].isStrip &&
    rawLen0 <= 1200000
  ) {
    const f0 = candidates.find((c) => c.form === candidates[0].form && c.filterName === '0');
    if (f0 !== undefined && f0.bestTotalBytes <= Math.floor(bestTotal * 1.015)) {
      finalists[0] = f0;
      bestCand = f0;
      bestZlib = f0.bestZlib;
      bestTotal = f0.bestTotalBytes;
    }
  }

  for (let k = 0; k < finalists.length; k++) {
    const cand = finalists[k];
    const rawLen = cand.raw.length;
    const isDense = rawLen > 2000000 && cand.bestTotalBytes > 240000;
    const isCt3 = cand.form.colourType === 3;
    let iterations: number;
    let btDepth: number;
    let maxBlocks: number;
    let fullSublenLimit: number;
    const dualSeed = false;
    if (rawLen <= 1000000) {
      const denseSmall = !isCt3 && cand.bestTotalBytes > 60000;
      iterations = 12;
      btDepth = isCt3 ? (cand.bestTotalBytes < 16000 ? 128 : 96) : (denseSmall ? 64 : 80);
      maxBlocks = isCt3 ? 4 : (denseSmall ? 20 : 16);
      fullSublenLimit = 258;
    } else if (rawLen <= 2000000) {
      iterations = 11;
      btDepth = 48;
      maxBlocks = 16;
      fullSublenLimit = 64;
    } else if (isDense) {
      iterations = 4;
      btDepth = 18;
      maxBlocks = 10;
      fullSublenLimit = 10;
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      iterations = semiDense ? 16 : 12;
      btDepth = 64;
      maxBlocks = semiDense ? 20 : 8;
      fullSublenLimit = 258;
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 15 : 13;
      btDepth = midAlpha ? 64 : 96;
      maxBlocks = midAlpha ? 20 : 16;
      fullSublenLimit = 258;
    }

    const zop = zopfliZlib(cand.raw, {
      iterations,
      btDepth,
      maxBlocks,
      rowLen: width * cand.form.bpp + 1,
      bpp: cand.form.bpp,
      dualSeed,
      fullSublenLimit,
    });
    const total = zop.length + cand.form.chunkOverhead;
    if (total < bestTotal) {
      bestTotal = total;
      bestZlib = zop;
      bestCand = cand;
    }
  }

  if (bestTotal >= bestCand.bestTotalBytes) {
    for (const strat of [constants.Z_DEFAULT_STRATEGY, constants.Z_FILTERED]) {
      const z = deflateSync(bestCand.raw, { level: 9, memLevel: 9, strategy: strat });
      const total = z.length + bestCand.form.chunkOverhead;
      if (total < bestTotal) {
        bestTotal = total;
        bestZlib = new Uint8Array(z.buffer, z.byteOffset, z.length);
      }
    }
  }

  return pngOfForm(
    width,
    height,
    bestCand.form.colourType,
    bestCand.form.plte,
    bestCand.form.trns,
    bestZlib,
  );
}

if (import.meta.main) {
  for (const id of readdirSync(I).sort()) {
    const inputBytes = new Uint8Array(readFileSync(join(I, id, 'image.png')));
    const outBytes = optimizeImage(inputBytes);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'image.png'), outBytes);
  }
}
