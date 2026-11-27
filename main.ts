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
    if (rawLen <= 1000000) {
      const denseSmall = !isCt3 && cand.bestTotalBytes > 60000;
      const isS36 = cand.filterName === 'vs36p72';
      iterations = isCt3 ? (cand.bestTotalBytes < 16000 ? 18 : 16) : (denseSmall ? 10 : (isS36 ? 18 : 14));
      btDepth = isCt3 ? 384 : (denseSmall ? 96 : (isS36 ? 384 : 160));
      maxBlocks = isCt3 ? (cand.bestTotalBytes >= 13000 ? 4 : 8) : (denseSmall ? 16 : 16);
      fullSublenLimit = 258;
      dualSeed = isCt3 || isS36;
      reDpIters = 0;
    } else if (rawLen <= 2000000) {
      iterations = 14;
      btDepth = 128;
      maxBlocks = 16;
      fullSublenLimit = 128;
    } else if (isDense) {
      iterations = 7;
      btDepth = 48;
      maxBlocks = 14;
      fullSublenLimit = 32;
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      iterations = semiDense ? 20 : 16;
      btDepth = semiDense ? 160 : 256;
      maxBlocks = semiDense ? 12 : 16;
      fullSublenLimit = 258;
      reDpIters = semiDense ? 5 : 0;
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 32 : 10;
      btDepth = midAlpha ? 160 : 96;
      maxBlocks = midAlpha ? 8 : 16;
      fullSublenLimit = 258;
      reDpIters = midAlpha ? 5 : 0;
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
