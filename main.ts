import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync } from 'node:zlib';
import { zopfliZlib } from './deflate.ts';
import { screenCandidates } from './filter.ts';
import { decodePngToRgba, pngOfForm } from './png.ts';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

export function optimizeImage(pngBytes: Uint8Array): Uint8Array {
  const { width, height, rgba } = decodePngToRgba(pngBytes);
  const candidates = screenCandidates(rgba, width, height);

  const bestCand = candidates[0];
  let bestZlib = bestCand.bestZlib;
  let bestTotal = bestCand.bestTotalBytes;

  // Deterministic Zopfli budget calibrated by raw & screened size to stay <= 32s even on dense photo sets
  const rawLen = bestCand.raw.length;
  const densePhoto = rawLen > 2000000 && bestTotal > 220000;
  const iterations = rawLen <= 1000000 ? 8 : rawLen <= 2000000 ? 6 : densePhoto ? 3 : 5;
  const maxChain = rawLen <= 1000000 ? 640 : rawLen <= 2000000 ? 384 : densePhoto ? 96 : 224;
  const maxBlocks = rawLen <= 1000000 ? 18 : densePhoto ? 10 : 16;

  const zop = zopfliZlib(bestCand.raw, { iterations, maxChain, maxBlocks });
  const zopTotal = zop.length + bestCand.form.chunkOverhead;
  if (zopTotal < bestTotal) {
    bestTotal = zopTotal;
    bestZlib = zop;
  } else {
    // Only race zlib level 9 if Zopfli somehow did not beat level-5 screen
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
