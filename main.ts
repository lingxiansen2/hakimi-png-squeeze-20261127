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
  // Trust SCREEN_OPTS (level 6) winner; on <=1M ct0 < 50KB, switch directly to vs36p72 if within 1.5% (saves running both).
  let mainCand = candidates[0];
  if (
    rawLen0 <= 1000000 &&
    mainCand.form.colourType === 0 &&
    mainCand.filterName !== 'vs36p72' &&
    bestTotal < 50000
  ) {
    const s36 = candidates.find((c) => c.form === mainCand.form && c.filterName === 'vs36p72');
    if (s36 !== undefined && s36.bestTotalBytes <= Math.floor(bestTotal * 1.010)) {
      mainCand = s36;
    }
  }
  const finalists: ScreenedCandidate[] = [mainCand];

  for (let k = 0; k < finalists.length; k++) {
    const cand = finalists[k];
    const rawLen = cand.raw.length;
    const isDense = rawLen > 2000000 && cand.bestTotalBytes > 240000;
    const isCt3 = cand.form.colourType === 3;
    let iterations: number;
    let btDepth: number;
    let maxBlocks: number;
    let fullSublenLimit: number;
    let dualSeed = false;
    let reDpIters = 0;
    let basins = 1;
    let bottomUpSplit = true;
    let rmqLastIters = 999;
    let chunkCap = 524288;
    let fineSplit = false;
    let rleModel = false;
    let refItersCap = 8;
    if (isDense) {
      iterations = 7;
      btDepth = 48;
      maxBlocks = 14;
      fullSublenLimit = 32;
      basins = 1;
      bottomUpSplit = false;
      rmqLastIters = 2;
    } else if (isCt3) {
      const richCt3 = cand.bestTotalBytes > 15000;
      if (richCt3) {
        iterations = 12;
        btDepth = 384;
        maxBlocks = 12;
        fullSublenLimit = 258;
        basins = 1;
        reDpIters = 4;
        bottomUpSplit = false;
        rmqLastIters = 999;
        fineSplit = cand.filterName === 'exactUp2';
        rleModel = cand.filterName === 'exactUp2';
      } else {
        iterations = 14;
        btDepth = 384;
        maxBlocks = 36;
        fullSublenLimit = 258;
        dualSeed = true;
        basins = 3;
        reDpIters = 4;
        bottomUpSplit = true;
        rmqLastIters = 999;
        chunkCap = 2097152;
        fineSplit = true;
        rleModel = true;
        refItersCap = 8;
      }
    } else if (rawLen <= 1000000) {
      if (cand.bestTotalBytes <= 70000) {
        iterations = 15;
        btDepth = 384;
        maxBlocks = 36;
        fullSublenLimit = 258;
        dualSeed = true;
        basins = 3;
        reDpIters = 4;
        bottomUpSplit = true;
        rmqLastIters = 999;
        chunkCap = 2097152;
        fineSplit = true;
        rleModel = true;
        refItersCap = 7;
      } else {
        iterations = 9;
        btDepth = 192;
        maxBlocks = 16;
        fullSublenLimit = 258;
        dualSeed = true;
        basins = 2;
        reDpIters = 3;
        bottomUpSplit = true;
        rmqLastIters = 999;
        chunkCap = 524288;
        fineSplit = false;
        rleModel = false;
      }
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      if (semiDense) {
        iterations = 10;
        btDepth = 112;
        maxBlocks = 14;
        fullSublenLimit = 258;
        basins = 3;
        reDpIters = 3;
        bottomUpSplit = true;
        rmqLastIters = 3;
        refItersCap = 5;
        rleModel = true;
      } else {
        iterations = 7;
        btDepth = 256;
        maxBlocks = 36;
        fullSublenLimit = 258;
        dualSeed = false;
        basins = 3;
        reDpIters = 0;
        bottomUpSplit = false;
        rmqLastIters = 999;
        chunkCap = 2097152;
        fineSplit = true;
        rleModel = true;
        refItersCap = 7;
      }
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 6 : 7;
      btDepth = midAlpha ? 256 : 192;
      maxBlocks = 36;
      fullSublenLimit = 258;
      dualSeed = false;
      basins = midAlpha || cand.bestTotalBytes >= 55000 ? 3 : 1;
      reDpIters = midAlpha ? 1 : 0;
      bottomUpSplit = cand.bestTotalBytes < 55000;
      rmqLastIters = midAlpha ? 3 : 999;
      chunkCap = midAlpha ? 524288 : 2097152;
      fineSplit = true;
      rleModel = !midAlpha;
      refItersCap = 6;
    }

    const zop = zopfliZlib(cand.raw, {
      iterations,
      btDepth,
      maxBlocks,
      rowLen: width * cand.form.bpp + 1,
      bpp: cand.form.bpp,
      dualSeed,
      fullSublenLimit,
      reDpIters,
      basins,
      bottomUpSplit,
      rmqLastIters,
      chunkCap,
      fineSplit,
      rleModel,
      refItersCap,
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
