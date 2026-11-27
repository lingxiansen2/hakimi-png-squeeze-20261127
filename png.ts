import { inflateSync } from 'node:zlib';

export const PNG_SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
export const CHANNELS_BY_CT: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

export function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

export function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

export function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

export function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = 8;
  for (let i = 0; i < chunks.length; i++) size += 12 + chunks[i][1].length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIGNATURE, 0);
  let at = 8;
  for (let i = 0; i < chunks.length; i++) {
    const [type, data] = chunks[i];
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

export function pngOfForm(
  width: number,
  height: number,
  colourType: number,
  plte: Uint8Array | null,
  trns: Uint8Array | null,
  idat: Uint8Array,
): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, colourType)]];
  if (plte !== null) chunks.push(['PLTE', plte]);
  if (trns !== null) chunks.push(['tRNS', trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

export function decodePngToRgba(bytes: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let ct = 6;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];

  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      ct = data[9];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }

  const bpp = CHANNELS_BY_CT[ct];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < bpp; i++) samples[o + i] = raw[src + i];
      for (let i = bpp; i < stride; i++) samples[o + i] = raw[src + i] + samples[o + i - bpp];
    } else if (ft === 2) {
      if (y === 0) samples.set(raw.subarray(src, src + stride), o);
      else for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + samples[p + i];
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        samples[o + i] = raw[src + i] + ((a + b) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }

  if (ct === 6) return { width, height, rgba: samples };
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (ct === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      const r = samples[s];
      const g = samples[s + 1];
      const b = samples[s + 2];
      rgba[d] = r;
      rgba[d + 1] = g;
      rgba[d + 2] = b;
      rgba[d + 3] = ((r << 16) | (g << 8) | b) === key ? 0 : 255;
    }
  } else if (ct === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (ct === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else if (palette !== null) {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i] * 4;
      rgba[d] = lut[e];
      rgba[d + 1] = lut[e + 1];
      rgba[d + 2] = lut[e + 2];
      rgba[d + 3] = lut[e + 3];
    }
  }
  return { width, height, rgba };
}

export function filterRowFast(
  type: number,
  cur: Uint8Array,
  curOff: number,
  prev: Uint8Array | null,
  prevOff: number,
  stride: number,
  bpp: number,
  out: Uint8Array,
  outOff: number,
): void {
  if (type === 0) {
    for (let i = 0; i < stride; i++) out[outOff + i] = cur[curOff + i];
    return;
  }
  if (type === 1) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = cur[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = cur[curOff + i] - cur[curOff + i - bpp];
    return;
  }
  if (type === 2) {
    if (prev === null) {
      for (let i = 0; i < stride; i++) out[outOff + i] = cur[curOff + i];
    } else {
      for (let i = 0; i < stride; i++) out[outOff + i] = cur[curOff + i] - prev[prevOff + i];
    }
    return;
  }
  if (type === 3) {
    if (prev === null) {
      for (let i = 0; i < bpp; i++) out[outOff + i] = cur[curOff + i];
      for (let i = bpp; i < stride; i++) out[outOff + i] = cur[curOff + i] - (cur[curOff + i - bpp] >> 1);
    } else {
      for (let i = 0; i < bpp; i++) out[outOff + i] = cur[curOff + i] - (prev[prevOff + i] >> 1);
      for (let i = bpp; i < stride; i++) {
        out[outOff + i] = cur[curOff + i] - ((cur[curOff + i - bpp] + prev[prevOff + i]) >> 1);
      }
    }
    return;
  }
  // Paeth (type === 4)
  if (prev === null) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = cur[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = cur[curOff + i] - cur[curOff + i - bpp];
  } else {
    for (let i = 0; i < bpp; i++) out[outOff + i] = cur[curOff + i] - prev[prevOff + i];
    for (let i = bpp; i < stride; i++) {
      const a = cur[curOff + i - bpp];
      const b = prev[prevOff + i];
      const c = prev[prevOff + i - bpp];
      const p = a + b - c;
      const pa = p > a ? p - a : a - p;
      const pb = p > b ? p - b : b - p;
      const pc = p > c ? p - c : c - p;
      const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      out[outOff + i] = cur[curOff + i] - pred;
    }
  }
}
