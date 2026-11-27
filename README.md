[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/lingxiansen2/hakimi-png-squeeze-20261127/rank.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/lingxiansen2/hakimi-png-squeeze-20261127/reward.svg)](https://make.fun/competitions/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

# hakimi-png-squeeze-20261127

Deterministic, lossless PNG optimizer and Zopfli-style optimal-parsing RFC 1951 Deflate encoder in pure Node 22 TypeScript for the `make.fun` `png-squeeze-01-run-20261127` competition.

## Architecture

1. **Exact Lossless Representation & Palette Engineering**:
   - Single-pass pixel analysis over `1280x720` RGBA8 checking `opaque`, `grey`, exact unique RGBA count (`<= 256` -> `ct 3` palette), and single-color `tRNS` eligibility (`ct 0+tRNS` / `ct 2+tRNS`).
   - Transparent entries placed first in `PLTE` with trimmed `tRNS`; multiple deterministic palette orderings (frequency, luminance, spatial co-occurrence TSP chaining, scan order).
2. **Adaptive Per-Row PNG Filtering (`0..4`)**:
   - Evaluates fixed filters, `minsum`, zero-order Shannon bit-cost, distinct bigrams, and incremental contextual LZ/entropy filter selection across row transitions.
3. **Optimal-Parsing Deflate + Dynamic Block Splitting**:
   - Pure-TS TypedArray hash-chain LZ77 match finder with fast RLE runs, iterative Viterbi shortest-path bit-cost DP, recursive dynamic Huffman block splitting, length-limited (`<= 15` bits) package-merge Huffman coding, and optimal RFC 1951 CL-code (`16/17/18`) encoding, racing `node:zlib` strategies and preserving exact 4-channel RGBA losslessness (including `A === 0` RGB).

## Running

```bash
node main.ts
```

Reads `$MAKEFUN_INPUT_DIR` (default `/input`) `i001..i008/image.png` and writes `$MAKEFUN_OUTPUT_DIR` (default `/output`) `<id>/image.png` using Node 22 built-in modules only.
