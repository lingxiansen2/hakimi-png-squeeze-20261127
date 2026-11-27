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

  // Pick primary finalist cleanly:
  // Never displace a palette ct3 winner; on channel images (ct 0/2/4/6), promote strip candidate when within 5.5%.
  const finalists: ScreenedCandidate[] = [];
  const stripCand = candidates.find((c) => c.isStrip && c.form === candidates[0].form);
  if (
    !densePhoto &&
    candidates[0].form.colourType !== 3 &&
    !candidates[0].isStrip &&
    stripCand !== undefined &&
    stripCand.bestTotalBytes <= Math.floor(bestTotal * 1.055)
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
    if (rawLen <= 1000000) {
      iterations = isCt3 ? 10 : 7;
      btDepth = isCt3 ? 56 : 44;
      maxBlocks = 24;
    } else if (rawLen <= 2000000) {
      iterations = 6;
      btDepth = 40;
      maxBlocks = 20;
    } else if (isDense) {
      iterations = 3;
      btDepth = 28;
      maxBlocks = 10;
    } else {
      iterations = cand.form.bpp <= 3 ? 10 : 6;
      btDepth = cand.form.bpp <= 3 ? 44 : 36;
      maxBlocks = cand.form.bpp <= 3 ? 26 : 22;
    }
    const fullSublenLimit = rawLen <= 1000000 ? 28 : 14;
    const dualSeed = k === 0 && isCt3;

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

  // Only run zlib level-9 fallback if Zopfli did not improve on level-6 screen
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
