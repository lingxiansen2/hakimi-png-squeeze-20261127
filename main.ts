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
  // Always keep ct3; on channel images, promote best strip candidate if within 7% of #1 zlib6
  const finalists: ScreenedCandidate[] = [];
  const stripCand = candidates.find((c) => c.isStrip && c.form === candidates[0].form);
  if (
    !densePhoto &&
    candidates[0].form.colourType !== 3 &&
    !candidates[0].isStrip &&
    stripCand !== undefined &&
    stripCand.bestTotalBytes <= Math.floor(bestTotal * 1.07)
  ) {
    finalists.push(stripCand);
  } else {
    finalists.push(candidates[0]);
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
    if (rawLen <= 1000000) {
      const denseSmall = !isCt3 && cand.bestTotalBytes > 60000;
      iterations = isCt3 ? 12 : (denseSmall ? 11 : 10);
      btDepth = isCt3 ? 128 : (denseSmall ? 48 : 128);
      maxBlocks = isCt3 ? 4 : (denseSmall ? 20 : 24);
      fullSublenLimit = isCt3 ? 258 : (denseSmall ? 24 : 64);
    } else if (rawLen <= 2000000) {
      iterations = 10;
      btDepth = 40;
      maxBlocks = 16;
      fullSublenLimit = 32;
    } else if (isDense) {
      iterations = 3;
      btDepth = 20;
      maxBlocks = 10;
      fullSublenLimit = 8;
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      iterations = semiDense ? 16 : 12;
      btDepth = semiDense ? 48 : 64;
      maxBlocks = 32;
      fullSublenLimit = semiDense ? 128 : 258;
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 15 : 8;
      btDepth = midAlpha ? 24 : 32;
      maxBlocks = midAlpha ? 20 : 16;
      fullSublenLimit = midAlpha ? 12 : 16;
    }
    const dualSeed = false;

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
