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
    if (rawLen <= 1000000) {
      const denseSmall = !isCt3 && cand.bestTotalBytes > 60000;
      const isS36 = cand.filterName === 'vs36p72' || cand.filterName.startsWith('vs8p12bi');
      const richCt3 = isCt3 && cand.bestTotalBytes > 15000;
      iterations = isCt3 ? (richCt3 ? 13 : 16) : (denseSmall ? 10 : (isS36 ? 11 : 10));
      btDepth = isCt3 ? (richCt3 ? 384 : 512) : (denseSmall ? 192 : (isS36 ? 384 : 128));
      maxBlocks = isCt3 ? (richCt3 ? 12 : 24) : (isS36 ? 24 : 16);
      fullSublenLimit = 258;
      dualSeed = denseSmall;
      basins = isCt3 ? (richCt3 ? 1 : 3) : (denseSmall ? 2 : 1);
      reDpIters = isCt3 ? (richCt3 ? 4 : 6) : (denseSmall ? 3 : (isS36 ? 2 : 0));
      bottomUpSplit = denseSmall;
      rmqLastIters = isCt3 && !richCt3 ? 1 : 999;
      rleModel = (isCt3 && cand.filterName === 'exactUp2') || isS36;
      if ((!isCt3 && !denseSmall) || cand.filterName === 'exactUp2') fineSplit = true;
    } else if (rawLen <= 2000000) {
      iterations = 14;
      btDepth = 128;
      maxBlocks = 16;
      fullSublenLimit = 128;
      basins = 1;
      bottomUpSplit = false;
      rmqLastIters = 4;
    } else if (isDense) {
      iterations = 7;
      btDepth = 48;
      maxBlocks = 14;
      fullSublenLimit = 32;
      basins = 1;
      bottomUpSplit = false;
      rmqLastIters = 2;
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      iterations = semiDense ? 11 : 7;
      btDepth = semiDense ? 112 : 256;
      maxBlocks = semiDense ? 14 : 16;
      fullSublenLimit = 258;
      basins = 3;
      reDpIters = semiDense ? 3 : 0;
      bottomUpSplit = semiDense;
      rmqLastIters = semiDense ? 3 : 999;
      refItersCap = semiDense ? 5 : 7;
      rleModel = true;
      if (!semiDense) {
        chunkCap = 2097152;
        fineSplit = true;
      }
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 6 : 7;
      btDepth = midAlpha ? 256 : 192;
      maxBlocks = 36;
      fullSublenLimit = 258;
      basins = midAlpha || cand.bestTotalBytes >= 55000 ? 3 : 1;
      reDpIters = midAlpha ? 1 : 3;
      bottomUpSplit = !midAlpha;
      rmqLastIters = midAlpha ? 3 : 999;
      fineSplit = true;
      refItersCap = midAlpha ? 6 : 7;
      if (!midAlpha) {
        chunkCap = 2097152;
        rleModel = true;
      }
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
