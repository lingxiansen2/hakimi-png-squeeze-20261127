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
  // Trust SCREEN_OPTS (level 6) winner; on <=1M ct0, also evaluate vs36p72 if within 1.2% (captures single-window grey screenshots).
  const finalists: ScreenedCandidate[] = [candidates[0]];
  if (
    rawLen0 <= 1000000 &&
    candidates[0].form.colourType === 0 &&
    candidates[0].filterName !== 'vs36p72'
  ) {
    const s36 = candidates.find((c) => c.form === candidates[0].form && c.filterName === 'vs36p72');
    if (s36 !== undefined && s36.bestTotalBytes <= Math.floor(bestTotal * 1.012)) {
      finalists.push(s36);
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
    let dualSeed = false;
    if (rawLen <= 1000000) {
      const denseSmall = !isCt3 && cand.bestTotalBytes > 60000;
      const isS36 = cand.filterName === 'vs36p72';
      iterations = isCt3 ? (cand.bestTotalBytes < 16000 ? 18 : 16) : (denseSmall ? 16 : (isS36 ? 18 : 14));
      btDepth = isCt3 ? (cand.bestTotalBytes < 16000 ? 512 : 256) : (denseSmall ? 256 : (isS36 ? 384 : 256));
      maxBlocks = isCt3 ? 8 : (denseSmall ? 20 : 16);
      fullSublenLimit = 258;
      dualSeed = isS36;
    } else if (rawLen <= 2000000) {
      iterations = 14;
      btDepth = 128;
      maxBlocks = 16;
      fullSublenLimit = 128;
    } else if (isDense) {
      iterations = 4;
      btDepth = 20;
      maxBlocks = 10;
      fullSublenLimit = 10;
    } else if (cand.form.bpp <= 3) {
      const semiDense = cand.bestTotalBytes > 120000;
      iterations = semiDense ? 20 : 18;
      btDepth = semiDense ? 384 : 256;
      maxBlocks = 20;
      fullSublenLimit = 258;
    } else {
      const midAlpha = cand.bestTotalBytes > 80000;
      iterations = midAlpha ? 30 : 14;
      btDepth = 256;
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
