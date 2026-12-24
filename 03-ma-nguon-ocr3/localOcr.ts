import fs from 'fs';
import os from 'os';
import path from 'path';
import * as ort from 'onnxruntime-node';
import * as jpeg from 'jpeg-js';
import { PNG } from 'pngjs';
import {
  contextualCorrectLine,
  normText,
  parseDistilledLM,
  rescoreAltsWithDistilledLM,
  scoreOcrLineWithDistilledLM,
  type DecoderAlt,
  type DistilledLM,
} from '../src/ocr3/core';
import {
  callExternalVisionOcr,
  OCR_TIERS,
  shouldEscalateToExternalApi,
  type ExternalVisionConfig,
  type OcrTierId,
} from './ocr4-tiers';

const MODEL_CACHE_DIR = '/tmp/ocr3-models-cache';
const LEGACY_PROBE_DIR = '/tmp/hf-probe';
const REPO_MODELS_DIR = path.resolve(process.cwd(), '05-models');

export type ModelKey =
  | 'vudang_enc'
  | 'vudang_dec'
  | 'vudang_vocab'
  | 'det_v3'
  | 'dz_enc_w8'
  | 'dz_init_w8'
  | 'dz_step_w8'
  | 'dz_vocab'
  | 'flash_ocr_int8'
  | 'flash_vocab';

interface ModelSpec {
  fileName: string;
  legacyFileName?: string;
  url?: string;
  minBytes: number;
}

export const MODEL_SPECS: Record<ModelKey, ModelSpec> = {
  vudang_enc: {
    fileName: 'vudang_encoder_fp16.onnx',
    legacyFileName: 'vudang_enc.onnx',
    url: 'https://huggingface.co/vudang449/vietocr-vietnamese-handwriting/resolve/main/encoder_fp16.onnx',
    minBytes: 1_000_000,
  },
  vudang_dec: {
    fileName: 'vudang_decoder_fp16.onnx',
    legacyFileName: 'vudang_dec.onnx',
    url: 'https://huggingface.co/vudang449/vietocr-vietnamese-handwriting/resolve/main/decoder_fp16.onnx',
    minBytes: 1_000_000,
  },
  vudang_vocab: {
    fileName: 'vudang_vocab.txt',
    legacyFileName: 'vudang_vocab.txt',
    url: 'https://huggingface.co/vudang449/vietocr-vietnamese-handwriting/resolve/main/vocab.txt',
    minBytes: 100,
  },
  det_v3: {
    fileName: 'det_v3.onnx',
    legacyFileName: 'det_v3.onnx',
    url: 'https://huggingface.co/dzngo/vietocr-models/resolve/main/paddleocr/det_v3.onnx',
    minBytes: 500_000,
  },
  dz_enc_w8: {
    fileName: 'encoder_w8.onnx',
    legacyFileName: 'dz_enc_w8.onnx',
    url: 'https://huggingface.co/dzngo/vietocr-models/resolve/main/vietocr/encoder_w8.onnx',
    minBytes: 1_000_000,
  },
  dz_init_w8: {
    fileName: 'decoder_init_w8.onnx',
    legacyFileName: 'dz_init_w8.onnx',
    url: 'https://huggingface.co/dzngo/vietocr-models/resolve/main/vietocr/decoder_init_w8.onnx',
    minBytes: 100_000,
  },
  dz_step_w8: {
    fileName: 'decoder_step_w8.onnx',
    legacyFileName: 'dz_step_w8.onnx',
    url: 'https://huggingface.co/dzngo/vietocr-models/resolve/main/vietocr/decoder_step_w8.onnx',
    minBytes: 1_000_000,
  },
  dz_vocab: {
    fileName: 'dz_vocab.txt',
    legacyFileName: 'dz_vocab.txt',
    url: 'https://huggingface.co/dzngo/vietocr-models/resolve/main/vietocr/vocab.txt',
    minBytes: 100,
  },
  flash_ocr_int8: {
    fileName: 'flash_ocr_int8.onnx',
    legacyFileName: 'flash_ocr_int8.onnx',
    minBytes: 500_000,
  },
  flash_vocab: {
    fileName: 'flash_vocab.txt',
    legacyFileName: 'flash_vocab.txt',
    minBytes: 100,
  },
};

function findLocalModelCandidate(spec: ModelSpec): string | null {
  const candidates = [
    path.join(REPO_MODELS_DIR, spec.fileName),
    path.join(MODEL_CACHE_DIR, spec.fileName),
    ...(spec.legacyFileName ? [path.join(LEGACY_PROBE_DIR, spec.legacyFileName)] : []),
  ];
  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate) && fs.statSync(candidate).size >= spec.minBytes) {
        return candidate;
      }
    } catch {
      // continue checking next path
    }
  }
  return null;
}

const pendingDownloads = new Map<ModelKey, Promise<string>>();

export async function ensureModelFile(key: ModelKey): Promise<string> {
  const spec = MODEL_SPECS[key];
  const localHit = findLocalModelCandidate(spec);
  if (localHit) return localHit;

  const dest = path.join(MODEL_CACHE_DIR, spec.fileName);

  const existing = pendingDownloads.get(key);
  if (existing) return existing;

  const job = (async () => {
    fs.mkdirSync(MODEL_CACHE_DIR, { recursive: true });
    if (!spec.url) {
      throw new Error(
        `Không tìm thấy model cục bộ ${spec.fileName} trong 05-models/ hoặc ${MODEL_CACHE_DIR}`
      );
    }

    const tmpDest = `${dest}.part.${Date.now()}`;
    const res = await fetch(spec.url, { redirect: 'follow' });
    if (!res.ok) {
      throw new Error(`Không tải được model ${spec.fileName} (${res.status})`);
    }
    const ab = await res.arrayBuffer();
    if (ab.byteLength < spec.minBytes) {
      throw new Error(`Tệp model ${spec.fileName} quá nhỏ (${ab.byteLength} bytes)`);
    }
    fs.writeFileSync(tmpDest, Buffer.from(ab));
    fs.renameSync(tmpDest, dest);
    return dest;
  })().finally(() => {
    pendingDownloads.delete(key);
  });

  pendingDownloads.set(key, job);
  return job;
}

let cachedLm: DistilledLM | null = null;
export function getServerDistilledLM(): DistilledLM {
  if (cachedLm) return cachedLm;
  const dictCandidates = [
    path.resolve(process.cwd(), 'public/assets/aistudio/am_tiet_vi-2_bd925c24.txt'),
    path.resolve(process.cwd(), '04-du-lieu/am_tiet_vi.txt'),
  ];
  const distilledCandidates = [
    path.resolve(process.cwd(), 'public/ocr3/vi-distilled.json'),
    path.resolve(process.cwd(), '04-du-lieu/vi-distilled.json'),
  ];
  const dictPath = dictCandidates.find((p) => fs.existsSync(p));
  const distilledPath = distilledCandidates.find((p) => fs.existsSync(p));

  const syllables = new Set<string>();
  if (dictPath) {
    const raw = fs.readFileSync(dictPath, 'utf8');
    for (const line of raw.split(/\r?\n/)) {
      const w = line.normalize('NFC').trim().toLowerCase();
      if (w) syllables.add(w);
    }
  }

  let distilledJson: Record<string, unknown> = {};
  if (distilledPath) {
    try {
      distilledJson = JSON.parse(fs.readFileSync(distilledPath, 'utf8'));
    } catch {
      distilledJson = {};
    }
  }
  cachedLm = parseDistilledLM(distilledJson, syllables);
  return cachedLm;
}

interface VuDangSessions {
  enc: ort.InferenceSession;
  dec: ort.InferenceSession;
  vocab: string[];
}

interface PrintedSessions {
  det: ort.InferenceSession;
  enc: ort.InferenceSession;
  init: ort.InferenceSession;
  step: ort.InferenceSession;
  vocab: string[];
}

interface FlashSessions {
  model: ort.InferenceSession;
  vocab: string[];
}

let vuDangPromise: Promise<VuDangSessions> | null = null;
let printedPromise: Promise<PrintedSessions> | null = null;
let flashPromise: Promise<FlashSessions> | null = null;

function parseVocabLines(filePath: string): string[] {
  const txt = fs.readFileSync(filePath, 'utf8');
  return txt.split(/\r?\n/).filter((l) => l.length > 0);
}

function getOrtSessionOptions(): ort.InferenceSession.SessionOptions {
  const threads = Math.min(4, Math.max(1, os.cpus().length));
  return {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
    intraOpNumThreads: threads,
    interOpNumThreads: 1,
    enableMemPattern: true,
    enableCpuMemArena: true,
  };
}

async function getFlashSessions(): Promise<FlashSessions> {
  if (flashPromise) return flashPromise;
  flashPromise = (async () => {
    const [modelPath, vocabPath] = await Promise.all([
      ensureModelFile('flash_ocr_int8'),
      ensureModelFile('flash_vocab'),
    ]);
    const opts = getOrtSessionOptions();
    const model = await ort.InferenceSession.create(modelPath, opts);
    const vocab = parseVocabLines(vocabPath);
    return { model, vocab };
  })().catch((err) => {
    flashPromise = null;
    throw err;
  });
  return flashPromise;
}

async function getVuDangSessions(): Promise<VuDangSessions> {
  if (vuDangPromise) return vuDangPromise;
  vuDangPromise = (async () => {
    const [encPath, decPath, vocabPath] = await Promise.all([
      ensureModelFile('vudang_enc'),
      ensureModelFile('vudang_dec'),
      ensureModelFile('vudang_vocab'),
    ]);
    const opts = getOrtSessionOptions();
    const [enc, dec] = await Promise.all([
      ort.InferenceSession.create(encPath, opts),
      ort.InferenceSession.create(decPath, opts),
    ]);
    const vocab = parseVocabLines(vocabPath);
    return { enc, dec, vocab };
  })().catch((err) => {
    vuDangPromise = null;
    throw err;
  });
  return vuDangPromise;
}

async function getPrintedSessions(): Promise<PrintedSessions> {
  if (printedPromise) return printedPromise;
  printedPromise = (async () => {
    const [detPath, encPath, initPath, stepPath, vocabPath] = await Promise.all([
      ensureModelFile('det_v3'),
      ensureModelFile('dz_enc_w8'),
      ensureModelFile('dz_init_w8'),
      ensureModelFile('dz_step_w8'),
      ensureModelFile('dz_vocab'),
    ]);
    const opts = getOrtSessionOptions();
    const [det, enc, init, step] = await Promise.all([
      ort.InferenceSession.create(detPath, opts),
      ort.InferenceSession.create(encPath, opts),
      ort.InferenceSession.create(initPath, opts),
      ort.InferenceSession.create(stepPath, opts),
    ]);
    const vocab = parseVocabLines(vocabPath);
    return { det, enc, init, step, vocab };
  })().catch((err) => {
    printedPromise = null;
    throw err;
  });
  return printedPromise;
}

export async function warmLocalOcrSessions(): Promise<void> {
  const cachedFlashReady = (['flash_ocr_int8', 'flash_vocab'] as ModelKey[]).every((k) =>
    Boolean(findLocalModelCandidate(MODEL_SPECS[k]))
  );
  if (cachedFlashReady) {
    await getFlashSessions().catch(() => {});
  }
  const cachedPrintedReady = (['det_v3', 'dz_enc_w8', 'dz_init_w8', 'dz_step_w8', 'dz_vocab'] as ModelKey[]).every(
    (k) => Boolean(findLocalModelCandidate(MODEL_SPECS[k]))
  );
  if (cachedPrintedReady) {
    await getPrintedSessions().catch(() => {});
  }
  const cachedHwReady = (['vudang_enc', 'vudang_dec', 'vudang_vocab'] as ModelKey[]).every(
    (k) => Boolean(findLocalModelCandidate(MODEL_SPECS[k]))
  );
  if (cachedHwReady) {
    await getVuDangSessions().catch(() => {});
  }
}

export function getVietOcrVocabString(): Promise<string> {
  return ensureModelFile('dz_vocab').then((vp) => parseVocabLines(vp).slice(4).join(''));
}

interface RgbaImage {
  data: Uint8Array;
  width: number;
  height: number;
}

function decodeImageBase64(imageBase64: string): RgbaImage {
  const cleaned = imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
  const buf = Buffer.from(cleaned, 'base64');
  if (buf.length < 12) {
    throw new Error('Dữ liệu ảnh trống hoặc hỏng.');
  }
  const isPng = buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
  if (isPng) {
    const png = PNG.sync.read(buf);
    return {
      data: new Uint8Array(png.data),
      width: png.width,
      height: png.height,
    };
  }
  const jpg = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
  return {
    data: new Uint8Array(jpg.data),
    width: jpg.width,
    height: jpg.height,
  };
}

function cropRgba(src: RgbaImage, x: number, y: number, w: number, h: number): RgbaImage {
  const x0 = Math.max(0, Math.floor(x));
  const y0 = Math.max(0, Math.floor(y));
  const cw = Math.max(1, Math.min(src.width - x0, Math.ceil(w)));
  const ch = Math.max(1, Math.min(src.height - y0, Math.ceil(h)));
  const out = new Uint8Array(cw * ch * 4);
  for (let row = 0; row < ch; row++) {
    const srcOff = ((y0 + row) * src.width + x0) * 4;
    out.set(src.data.subarray(srcOff, srcOff + cw * 4), row * cw * 4);
  }
  return { data: out, width: cw, height: ch };
}

function areaResizeWhitePad(
  src: RgbaImage,
  targetH: number,
  padMult: number,
  minW: number,
  maxW: number
): { arr: Float32Array; nw: number; nh: number } {
  const rawW = Math.max(1, Math.round((targetH * src.width) / Math.max(1, src.height)));
  const drawW = Math.min(maxW, rawW);
  const nw = Math.min(maxW, Math.max(minW, Math.ceil(drawW / padMult) * padMult));
  const nh = targetH;
  const n = nw * nh;
  const arr = new Float32Array(3 * n).fill(1.0);

  const scaleX = src.width / drawW;
  const scaleY = src.height / nh;

  for (let dy = 0; dy < nh; dy++) {
    const sy0 = dy * scaleY;
    const sy1 = (dy + 1) * scaleY;
    for (let dx = 0; dx < drawW; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const idx = dy * nw + dx;

      if (scaleX > 1 || scaleY > 1) {
        const ix0 = Math.max(0, Math.floor(sx0));
        const ix1 = Math.min(src.width - 1, Math.floor(sx1 - 1e-6));
        const iy0 = Math.max(0, Math.floor(sy0));
        const iy1 = Math.min(src.height - 1, Math.floor(sy1 - 1e-6));
        let r = 0;
        let g = 0;
        let b = 0;
        let wSum = 0;
        for (let sy = iy0; sy <= iy1; sy++) {
          const wy = Math.min(sy + 1, sy1) - Math.max(sy, sy0);
          for (let sx = ix0; sx <= ix1; sx++) {
            const wx = Math.min(sx + 1, sx1) - Math.max(sx, sx0);
            const wt = Math.max(0.0001, wx * wy);
            const p = (sy * src.width + sx) * 4;
            r += src.data[p] * wt;
            g += src.data[p + 1] * wt;
            b += src.data[p + 2] * wt;
            wSum += wt;
          }
        }
        arr[idx] = r / (wSum * 255);
        arr[n + idx] = g / (wSum * 255);
        arr[2 * n + idx] = b / (wSum * 255);
      } else {
        const fx = (dx + 0.5) * scaleX - 0.5;
        const fy = (dy + 0.5) * scaleY - 0.5;
        const x0 = Math.max(0, Math.min(src.width - 1, Math.floor(fx)));
        const y0 = Math.max(0, Math.min(src.height - 1, Math.floor(fy)));
        const x1 = Math.min(src.width - 1, x0 + 1);
        const y1 = Math.min(src.height - 1, y0 + 1);
        const ax = Math.max(0, fx - x0);
        const ay = Math.max(0, fy - y0);
        const p00 = (y0 * src.width + x0) * 4;
        const p10 = (y0 * src.width + x1) * 4;
        const p01 = (y1 * src.width + x0) * 4;
        const p11 = (y1 * src.width + x1) * 4;
        for (let c = 0; c < 3; c++) {
          const top = src.data[p00 + c] * (1 - ax) + src.data[p10 + c] * ax;
          const bot = src.data[p01 + c] * (1 - ax) + src.data[p11 + c] * ax;
          arr[c * n + idx] = (top * (1 - ay) + bot * ay) / 255;
        }
      }
    }
  }

  return { arr, nw, nh };
}

function logSoftmax(logits: Float32Array, offset: number, size: number): Float32Array {
  let maxV = -Infinity;
  for (let i = 0; i < size; i++) {
    const v = logits[offset + i];
    if (v > maxV) maxV = v;
  }
  let sumExp = 0;
  const out = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const e = Math.exp(logits[offset + i] - maxV);
    out[i] = e;
    sumExp += e;
  }
  const logZ = Math.log(Math.max(1e-12, sumExp));
  for (let i = 0; i < size; i++) {
    out[i] = logits[offset + i] - maxV - logZ;
  }
  return out;
}

function normalizeHandwritingRgba(src: RgbaImage, strength = 1): RgbaImage {
  const total = src.width * src.height;
  if (total < 16) return src;
  const hist = new Int32Array(256);
  const step = Math.max(1, Math.floor(total / 2500));
  let sampled = 0;
  for (let idx = 0; idx < total; idx += step) {
    const p = idx * 4;
    const lum = Math.min(255, Math.max(0, Math.round(0.299 * src.data[p] + 0.587 * src.data[p + 1] + 0.114 * src.data[p + 2])));
    hist[lum]++;
    sampled++;
  }
  let acc = 0;
  let darkP = 0;
  let paperP = 255;
  const loTarget = Math.max(1, Math.floor(sampled * 0.04));
  const hiTarget = Math.max(loTarget + 1, Math.floor(sampled * 0.86));
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= loTarget && darkP === 0) darkP = v;
    if (acc >= hiTarget) {
      paperP = v;
      break;
    }
  }
  const span = paperP - darkP;
  if (span < 20 || (strength <= 1 && paperP >= 242 && darkP <= 28)) return src;
  const out = new Uint8Array(src.data.length);
  const gamma = strength > 1 ? 1.25 : 1.08;
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    if (v >= paperP) {
      lut[v] = 255;
    } else if (v <= darkP) {
      lut[v] = 0;
    } else {
      const t = (v - darkP) / span;
      lut[v] = Math.max(0, Math.min(255, Math.round(Math.pow(t, gamma) * 255)));
    }
  }
  for (let p = 0; p < src.data.length; p += 4) {
    out[p] = lut[src.data[p]];
    out[p + 1] = lut[src.data[p + 1]];
    out[p + 2] = lut[src.data[p + 2]];
    out[p + 3] = 255;
  }
  return { data: out, width: src.width, height: src.height };
}

function splitHorizontalInkBands(img: RgbaImage): Array<{ x: number; y: number; w: number; h: number }> {
  const { data, width, height } = img;
  if (height <= 88 || width / Math.max(1, height) >= 4.5) {
    return [{ x: 0, y: 0, w: width, h: height }];
  }
  const rawInk = new Int32Array(height);
  let maxInk = 0;
  for (let y = 0; y < height; y++) {
    let cnt = 0;
    for (let x = 0; x < width; x += 2) {
      const p = (y * width + x) * 4;
      const lum = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      if (lum < 182) cnt++;
    }
    rawInk[y] = cnt;
    if (cnt > maxInk) maxInk = cnt;
  }
  if (maxInk === 0) return [{ x: 0, y: 0, w: width, h: height }];

  // 3-row moving average stabilizes noisy ruled paper edges & thin stems
  const rowInk = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    const a = rawInk[Math.max(0, y - 1)];
    const b = rawInk[y];
    const c = rawInk[Math.min(height - 1, y + 1)];
    rowInk[y] = (a + 2 * b + c) / 4;
  }

  const thr = Math.max(1.5, maxInk * 0.035);
  const rawBands: Array<[number, number]> = [];
  let inBand = false;
  let startY = 0;
  for (let y = 0; y < height; y++) {
    if (rowInk[y] > thr && !inBand) {
      inBand = true;
      startY = y;
    } else if (rowInk[y] <= thr && inBand) {
      inBand = false;
      rawBands.push([startY, y]);
    }
  }
  if (inBand) rawBands.push([startY, height]);
  if (!rawBands.length) return [{ x: 0, y: 0, w: width, h: height }];

  const rawHeights = rawBands.map(([y0, y1]) => y1 - y0).filter((h) => h >= 10).sort((a, b) => a - b);
  const medRawH = rawHeights.length ? rawHeights[rawHeights.length >> 1] : 28;
  const maxMergeGap = Math.min(10, Math.max(5, Math.round(medRawH * 0.32)));

  // Merge small diacritic gaps above/below a line without gluing adjacent lines
  const merged: Array<[number, number]> = [rawBands[0].slice() as [number, number]];
  for (let i = 1; i < rawBands.length; i++) {
    const prev = merged[merged.length - 1];
    const cur = rawBands[i];
    if (cur[0] - prev[1] <= maxMergeGap && cur[1] - prev[0] <= Math.max(80, medRawH * 2.1)) {
      prev[1] = cur[1];
    } else {
      merged.push(cur.slice() as [number, number]);
    }
  }

  // Split abnormally tall merged handwriting bands at deep ink valleys (touching ascenders/descenders)
  const finalBands: Array<[number, number]> = [];
  const splitMinH = Math.max(68, Math.round(medRawH * 2.05));
  for (const [y0, y1] of merged) {
    const bh = y1 - y0;
    if (bh <= splitMinH) {
      finalBands.push([y0, y1]);
      continue;
    }
    const sub: Array<[number, number]> = [];
    let curStart = y0;
    while (y1 - curStart > splitMinH) {
      const searchStart = curStart + Math.max(18, Math.round(medRawH * 0.65));
      const searchEnd = Math.min(y1 - 18, curStart + Math.max(46, Math.round(medRawH * 1.45)));
      if (searchEnd <= searchStart) break;
      let peakInk = 0;
      for (let y = curStart; y < searchEnd; y++) {
        if (rowInk[y] > peakInk) peakInk = rowInk[y];
      }
      let bestY = -1;
      let bestVal = Infinity;
      for (let y = searchStart; y <= searchEnd; y++) {
        if (rowInk[y] < bestVal) {
          bestVal = rowInk[y];
          bestY = y;
        }
      }
      if (bestY > curStart + 12 && bestVal <= Math.max(3, peakInk * 0.28)) {
        sub.push([curStart, bestY]);
        curStart = bestY;
      } else {
        break;
      }
    }
    sub.push([curStart, y1]);
    for (const sb of sub) finalBands.push(sb);
  }

  return finalBands
    .filter(([y0, y1]) => y1 - y0 >= 10)
    .map(([y0, y1]) => {
      const py0 = Math.max(0, y0 - 6);
      const py1 = Math.min(height, y1 + 6);
      return { x: 0, y: py0, w: width, h: py1 - py0 };
    });
}

async function decodeVuDangLine(
  sessions: VuDangSessions,
  crop: RgbaImage,
  beam: number,
  lm: DistilledLM,
  allowContrastRetry = true
): Promise<{ text: string; conf: number; charConf: number[]; alts: DecoderAlt[] }> {
  const normCrop = normalizeHandwritingRgba(crop, 1);
  const { arr, nw, nh } = areaResizeWhitePad(normCrop, 32, 40, 40, 1280);
  const imgTensor = new ort.Tensor('float32', arr, [1, 3, nh, nw]);
  const encOut = await sessions.enc.run({ image: imgTensor });
  const encKey = sessions.enc.outputNames[0] || Object.keys(encOut)[0];
  const memory = encOut[encKey];
  const memData = memory.data as Float32Array;
  const [S, , D] = memory.dims;
  const maxSteps = Math.min(136, Math.max(32, Math.ceil(nw / 4.0)));
  const vocabSize = sessions.vocab.length;
  const EOS = 2;

  interface BeamHyp {
    tokens: number[];
    chars: string[];
    charConf: number[];
    score: number;
  }

  let active: BeamHyp[] = [{ tokens: [1], chars: [], charConf: [], score: 0 }];
  const finished: BeamHyp[] = [];

  for (let step = 0; step < maxSteps && active.length > 0; step++) {
    const B = active.length;
    const T = active[0].tokens.length;
    const tokData = new BigInt64Array(T * B);
    for (let t = 0; t < T; t++) {
      for (let b = 0; b < B; b++) {
        tokData[t * B + b] = BigInt(active[b].tokens[t]);
      }
    }
    const tiledMem = new Float32Array(S * B * D);
    for (let s = 0; s < S; s++) {
      const srcOff = s * D;
      for (let b = 0; b < B; b++) {
        tiledMem.set(memData.subarray(srcOff, srcOff + D), (s * B + b) * D);
      }
    }

    const decOut = await sessions.dec.run({
      tokens: new ort.Tensor('int64', tokData, [T, B]),
      memory: new ort.Tensor('float32', tiledMem, [S, B, D]),
    });
    const decKey = sessions.dec.outputNames[0] || Object.keys(decOut)[0];
    const logitsData = decOut[decKey].data as Float32Array;

    const cands: BeamHyp[] = [];
    for (let b = 0; b < B; b++) {
      const hyp = active[b];
      const lp = logSoftmax(logitsData, b * vocabSize, vocabSize);
      const topIds: number[] = [];
      for (let id = 0; id < vocabSize; id++) {
        if (id === 0 || id === 1 || id === 3) continue;
        if (topIds.length < beam) {
          topIds.push(id);
          topIds.sort((u, v) => lp[v] - lp[u]);
        } else if (lp[id] > lp[topIds[topIds.length - 1]]) {
          topIds[topIds.length - 1] = id;
          topIds.sort((u, v) => lp[v] - lp[u]);
        }
      }
      const bestStep = topIds.length ? lp[topIds[0]] : -Infinity;
      for (let k = 0; k < topIds.length; k++) {
        const id = topIds[k];
        const v = lp[id];
        if (k > 0 && v < bestStep - 3.6) continue;
        const nextScore = hyp.score + v;
        if (id === EOS) {
          finished.push({
            tokens: hyp.tokens,
            chars: hyp.chars,
            charConf: hyp.charConf,
            score: nextScore,
          });
        } else {
          const ch = sessions.vocab[id] || '';
          cands.push({
            tokens: hyp.tokens.concat([id]),
            chars: hyp.chars.concat([ch]),
            charConf: hyp.charConf.concat([Math.exp(v)]),
            score: nextScore,
          });
        }
      }
    }
    cands.sort(
      (a, b) =>
        b.score / Math.pow(Math.max(1, b.chars.length), 0.72) -
        a.score / Math.pow(Math.max(1, a.chars.length), 0.72)
    );
    active = cands.slice(0, beam);
    if (finished.length >= beam * 2 && (!active.length || active[0].score < finished[0].score)) break;
  }

  const all = finished.concat(active).filter((h) => h.chars.length > 0);
  all.sort(
    (a, b) =>
      b.score / Math.pow(Math.max(1, b.chars.length), 0.72) -
      a.score / Math.pow(Math.max(1, a.chars.length), 0.72)
  );

  const rawAlts: DecoderAlt[] = [];
  const seen = new Set<string>();
  const confByText = new Map<string, number[]>();
  for (const h of all) {
    const txt = h.chars.join('');
    if (!seen.has(txt)) {
      seen.add(txt);
      rawAlts.push({ text: txt, score: Number(h.score.toFixed(4)) });
      confByText.set(txt, h.charConf);
      if (rawAlts.length >= 4) break;
    }
  }

  if (!rawAlts.length) {
    return { text: '', conf: 0, charConf: [], alts: [] };
  }

  const rescored = rescoreAltsWithDistilledLM(rawAlts, lm, { lenPen: 0.72, lmWeight: 0.05 });
  const topText = rescored[0].text;
  const charConf = confByText.get(topText) || [];
  const avgConf = charConf.length
    ? charConf.reduce((s, x) => s + x, 0) / charConf.length
    : 0.75;

  const altTokens = new Set<string>();
  for (const a of rescored) {
    for (const w of a.text.toLowerCase().split(/\s+/)) {
      const clean = w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
      if (clean) altTokens.add(clean);
    }
  }

  const corrected = contextualCorrectLine(topText, lm, {
    conf: avgConf,
    altTokens,
  });

  const primary = {
    text: corrected.text,
    conf: Number(avgConf.toFixed(4)),
    charConf,
    alts: rescored.slice(0, 3),
  };

  if (allowContrastRetry && avgConf < 0.70 && crop.width >= 24 && crop.height >= 14) {
    const boostedCrop = normalizeHandwritingRgba(crop, 2);
    if (boostedCrop !== normCrop) {
      const secondary = await decodeVuDangLine(sessions, boostedCrop, Math.min(3, beam), lm, false);
      if (secondary.text) {
        const s1 = scoreOcrLineWithDistilledLM(primary.text, primary.conf, lm);
        const s2 = scoreOcrLineWithDistilledLM(secondary.text, secondary.conf, lm);
        if (s2 > s1 + 0.45 && secondary.conf >= primary.conf - 0.04) {
          return {
            text: secondary.text,
            conf: secondary.conf,
            charConf: secondary.charConf,
            alts: secondary.alts.concat(primary.alts.filter((a) => a.text !== secondary.text)).slice(0, 3),
          };
        }
      }
    }
  }

  return primary;
}

function hasSufficientInk(img: RgbaImage, box: { x: number; y: number; w: number; h: number }): boolean {
  const x0 = Math.max(0, Math.floor(box.x));
  const y0 = Math.max(0, Math.floor(box.y));
  const x1 = Math.min(img.width, Math.ceil(box.x + box.w));
  const y1 = Math.min(img.height, Math.ceil(box.y + box.h));
  const stepX = Math.max(1, Math.floor((x1 - x0) / 40));
  const stepY = Math.max(1, Math.floor((y1 - y0) / 20));
  let samples = 0;
  let dark = 0;
  let minL = 255;
  let maxL = 0;
  for (let y = y0; y < y1; y += stepY) {
    for (let x = x0; x < x1; x += stepX) {
      const p = (y * img.width + x) * 4;
      const lum = 0.299 * img.data[p] + 0.587 * img.data[p + 1] + 0.114 * img.data[p + 2];
      if (lum < minL) minL = lum;
      if (lum > maxL) maxL = lum;
      if (lum < 175) dark++;
      samples++;
    }
  }
  const range = maxL - minL;
  if (range < 38) return false;
  // Filter mostly-uniform tinted shapes with tiny border ink
  const meanMid = (minL + maxL) * 0.5;
  let edgeTransitions = 0;
  for (let y = y0; y < y1; y += stepY) {
    let prev = false;
    for (let x = x0; x < x1; x += stepX) {
      const p = (y * img.width + x) * 4;
      const lum = 0.299 * img.data[p] + 0.587 * img.data[p + 1] + 0.114 * img.data[p + 2];
      const cur = lum < meanMid;
      if (cur !== prev) edgeTransitions++;
      prev = cur;
    }
  }
  return samples > 0 && dark / samples >= 0.008 && edgeTransitions >= Math.max(4, Math.floor(samples * 0.025));
}

function detectPrintedBoxes(
  probData: Float32Array,
  pw: number,
  ph: number,
  rw: number,
  rh: number,
  scaleX: number,
  scaleY: number,
  origW: number,
  origH: number
): Array<{ x: number; y: number; w: number; h: number; score: number }> {
  const detThr = 0.3;
  const visited = new Uint8Array(pw * ph);
  const queue = new Int32Array(Math.min(pw * ph, 262144));
  const raw: Array<{ x: number; y: number; w: number; h: number; score: number }> = [];

  for (let y = 0; y < rh; y++) {
    for (let x = 0; x < rw; x++) {
      const start = y * pw + x;
      if (visited[start] || probData[start] < detThr) continue;
      let qHead = 0;
      let qTail = 0;
      queue[qTail++] = start;
      visited[start] = 1;
      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let cnt = 0;
      while (qHead < qTail) {
        const cur = queue[qHead++];
        const cx = cur % pw;
        const cy = (cur / pw) | 0;
        cnt++;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy;
          if (ny < 0 || ny >= rh) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const nx = cx + dx;
            if (nx < 0 || nx >= rw) continue;
            const ni = ny * pw + nx;
            if (!visited[ni] && probData[ni] >= detThr) {
              visited[ni] = 1;
              if (qTail < queue.length) queue[qTail++] = ni;
            }
          }
        }
      }
      if (cnt < 8) continue;
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      let sumProb = 0;
      for (let yy = minY; yy <= maxY; yy++) {
        const row = yy * pw;
        for (let xx = minX; xx <= maxX; xx++) sumProb += probData[row + xx];
      }
      const score = sumProb / (bw * bh);
      if (score < 0.45) continue;
      const d = Math.min(6, (cnt * 2.1) / Math.max(4, 2 * (bw + bh)));
      const padX = Math.max(3, Math.round((bh / Math.max(0.01, scaleY)) * 0.055));
      const bx = Math.max(0, Math.floor((minX - d) / scaleX) - padX);
      const by = Math.max(0, Math.floor((minY - d) / scaleY) - 4);
      const bx2 = Math.min(origW, Math.ceil((maxX + 1 + d) / scaleX) + padX);
      const by2 = Math.min(origH, Math.ceil((maxY + 1 + d) / scaleY) + 4);
      const fw = bx2 - bx;
      const fh = by2 - by;
      if (fw < 6 || fh < 6) continue;
      if ((bh > 3 * bw && fh > 2.0 * fw) || fh > 3 * fw) continue;
      raw.push({ x: bx, y: by, w: fw, h: fh, score });
    }
  }

  // Merge small diacritic boxes directly above parent lines
  const hs = raw.map((b) => b.h).sort((a, b) => a - b);
  const medH = hs[hs.length >> 1] || 16;
  const sorted = raw.slice().sort((a, b) => b.w * b.h - a.w * a.h || a.y - b.y);
  const used = new Uint8Array(sorted.length);
  const merged: Array<{ x: number; y: number; w: number; h: number; score: number }> = [];
  for (let i = 0; i < sorted.length; i++) {
    if (used[i]) continue;
    let cur = { ...sorted[i] };
    for (let j = 0; j < sorted.length; j++) {
      if (i === j || used[j]) continue;
      const cand = sorted[j];
      if (cand.h > medH * 0.65 || cand.w > medH * 1.1) continue;
      const hOverlap = Math.min(cur.x + cur.w, cand.x + cand.w) - Math.max(cur.x, cand.x) > -Math.max(4, medH * 0.25);
      const vDist = Math.max(cur.y - (cand.y + cand.h), cand.y - (cur.y + cur.h), 0);
      const hAlign = Math.abs(cur.x + cur.w / 2 - (cand.x + cand.w / 2)) <= Math.max(cur.w * 0.65, medH * 0.8);
      if (hOverlap && hAlign && vDist <= medH * 0.55) {
        const x1 = Math.min(cur.x, cand.x);
        const y1 = Math.min(cur.y, cand.y);
        const x2 = Math.max(cur.x + cur.w, cand.x + cand.w);
        const y2 = Math.max(cur.y + cur.h, cand.y + cand.h);
        cur = { x: x1, y: y1, w: x2 - x1, h: y2 - y1, score: (cur.score + cand.score) * 0.5 };
        used[j] = 1;
      }
    }
    merged.push(cur);
  }

  // Merge horizontally overlapping/touching boxes on the same line so words are never double-decoded
  let deduped = merged.slice();
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < deduped.length && !changed; i++) {
      for (let j = i + 1; j < deduped.length; j++) {
        const a = deduped[i];
        const b = deduped[j];
        const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        const minH = Math.max(1, Math.min(a.h, b.h));
        const maxH = Math.max(a.h, b.h);
        if (yOv < minH * 0.48 || maxH > minH * 1.9) continue;
        const xOv = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const minW = Math.max(1, Math.min(a.w, b.w));
        if (xOv >= minW * 0.25 || xOv >= 2) {
          const x1 = Math.min(a.x, b.x);
          const y1 = Math.min(a.y, b.y);
          const x2 = Math.max(a.x + a.w, b.x + b.w);
          const y2 = Math.max(a.y + a.h, b.y + b.h);
          deduped[i] = { x: x1, y: y1, w: x2 - x1, h: y2 - y1, score: Math.max(a.score, b.score) };
          deduped.splice(j, 1);
          changed = true;
          break;
        }
      }
    }
  }

  // Row-major reading order
  const rowSorted = deduped.slice().sort((a, b) => a.y - b.y || a.x - b.x);
  const rows: Array<{ cy: number; h: number; items: typeof merged }> = [];
  for (const b of rowSorted) {
    let placed = false;
    for (let j = rows.length - 1; j >= 0 && j >= rows.length - 4; j--) {
      const grp = rows[j];
      if (Math.abs(grp.cy - (b.y + b.h / 2)) <= Math.max(8, Math.min(grp.h, b.h) * 0.55)) {
        grp.items.push(b);
        placed = true;
        break;
      }
    }
    if (!placed) rows.push({ cy: b.y + b.h / 2, h: b.h, items: [b] });
  }
  const flat: typeof merged = [];
  for (const r of rows) {
    r.items.sort((a, b) => a.x - b.x);
    flat.push(...r.items);
  }
  return flat;
}

async function decodeDzngoChunk(
  sessions: PrintedSessions,
  crop: RgbaImage
): Promise<{ text: string; conf: number; charConf: number[] }> {
  const { arr, nw, nh } = areaResizeWhitePad(crop, 32, 10, 32, 512);
  const encOut = await sessions.enc.run({ image: new ort.Tensor('float32', arr, [1, 3, nh, nw]) });
  const memory = encOut[sessions.enc.outputNames[0] || Object.keys(encOut)[0]];
  const initOut = await sessions.init.run({ memory });
  const crossK = initOut.cross_k || initOut[sessions.init.outputNames[0]];
  const crossV = initOut.cross_v || initOut[sessions.init.outputNames[1]];

  const [nLayers, nHeads, _, headDim] = crossK.dims;
  let pastK: Float32Array<ArrayBufferLike> = new Float32Array(0);
  let pastV: Float32Array<ArrayBufferLike> = new Float32Array(0);
  let pastLen = 0;
  let curTok = 1;
  const maxSeq = Math.min(128, Math.max(32, Math.ceil(nw / 4.2)));
  const vocabSize = sessions.vocab.length;
  const chars: string[] = [];
  const charConf: number[] = [];

  for (let step = 0; step < maxSeq; step++) {
    const out = await sessions.step.run({
      token: new ort.Tensor('int64', BigInt64Array.from([BigInt(curTok)]), [1]),
      pos: new ort.Tensor('int64', BigInt64Array.from([BigInt(step)]), [1]),
      past_k: new ort.Tensor('float32', pastK, [nLayers, nHeads, pastLen, headDim]),
      past_v: new ort.Tensor('float32', pastV, [nLayers, nHeads, pastLen, headDim]),
      cross_k: crossK,
      cross_v: crossV,
    });
    const logits = out.logits.data as Float32Array;
    const lp = logSoftmax(logits, 0, Math.min(vocabSize, logits.length));
    let bestId = 2;
    let bestVal = -Infinity;
    for (let id = 0; id < lp.length; id++) {
      if (id === 0 || id === 1 || id === 3) continue;
      if (lp[id] > bestVal) {
        bestVal = lp[id];
        bestId = id;
      }
    }
    if (bestId === 2) break;
    const ch = sessions.vocab[bestId] || '';
    chars.push(ch);
    charConf.push(Math.exp(bestVal));
    const nextK = out.new_k || out.new_past_k;
    const nextV = out.new_v || out.new_past_v;
    pastK = nextK.data as Float32Array;
    pastV = nextV.data as Float32Array;
    pastLen = nextK.dims[2];
    curTok = bestId;
  }

  const avgConf = charConf.length
    ? charConf.reduce((s, x) => s + x, 0) / charConf.length
    : 0;
  return { text: chars.join(''), conf: Number(avgConf.toFixed(4)), charConf };
}

function foldViAscii(s: string): string {
  return String(s || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .toLowerCase();
}

function foldStitchTok(s: string): string {
  return foldViAscii(s).replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
}

function isOneCharEdit(a: string, b: string): boolean {
  const la = a.length;
  const lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  if (la === lb) {
    let diff = 0;
    for (let i = 0; i < la; i++) if (a[i] !== b[i] && ++diff > 1) return false;
    return diff === 1;
  }
  const sh = la < lb ? a : b;
  const lg = la < lb ? b : a;
  let i = 0;
  let j = 0;
  let skipped = false;
  while (i < sh.length && j < lg.length) {
    if (sh[i] === lg[j]) { i++; j++; continue; }
    if (skipped) return false;
    skipped = true;
    j++;
  }
  return true;
}

function stitchTokFuzzyEq(a: string, b: string): boolean {
  if (a === b) return true;
  return a.length >= 2 && b.length >= 2 && isOneCharEdit(a, b);
}

function stitchPrintedChunks(chunks: string[]): string {
  if (!chunks.length) return '';
  let acc = chunks[0].trim();
  for (let i = 1; i < chunks.length; i++) {
    const nxt = chunks[i].trim();
    if (!nxt) continue;
    const aw = acc.split(/\s+/);
    const nw = nxt.split(/\s+/);
    const awFold = aw.map(foldStitchTok);
    const nwFold = nw.map(foldStitchTok);
    let ow = 0;
    let skipNxt = 0;
    let dropTail = 0;

    // 1) Exact or fuzzy folded overlap with 0..1 noisy tail token & 0..2 noisy head tokens
    outer: for (let dTail = 0; dTail <= (aw.length >= 2 ? 1 : 0); dTail++) {
      const aLen = aw.length - dTail;
      for (let sNxt = 0; sNxt <= Math.min(2, nw.length - 1); sNxt++) {
        if (dTail === 0 && sNxt === 2 && nw.length < 3) continue;
        const maxK = Math.min(aLen, nw.length - sNxt, 6);
        for (let k = maxK; k >= 1; k--) {
          const aSlice = awFold.slice(aLen - k, aLen);
          const nSlice = nwFold.slice(sNxt, sNxt + k);
          if ((dTail > 0 || sNxt > 0) && k === 1) {
            const minTokLen = Math.min(aSlice[0].length, nSlice[0].length);
            const bothUpperMath = /^[A-Z0-9./\-+]{2,}$/.test(aw[aLen - 1].replace(/[.,;:!?)]+$/, '')) &&
              /^[A-Z0-9./\-+]{2,}$/.test(nw[sNxt].replace(/^[.,;:!?(]+|[.,;:!?)]+$/g, ''));
            if (minTokLen < (bothUpperMath ? 2 : 3)) continue;
          }
          let allMatch = true;
          let fuzzyCount = 0;
          for (let j = 0; j < k; j++) {
            if (aSlice[j] === nSlice[j]) continue;
            if (fuzzyCount === 0 && k >= 2 && stitchTokFuzzyEq(aSlice[j], nSlice[j])) {
              fuzzyCount++;
            } else {
              allMatch = false;
              break;
            }
          }
          if (allMatch) {
            dropTail = dTail;
            skipNxt = sNxt;
            ow = k;
            break outer;
          }
        }
      }
    }

    // 2) Stem/prefix match when seam breaks a geometry identifier (e.g. "S.AB" + noise + "S.ABCD")
    if (ow === 0 && aw.length >= 1 && nw.length >= 1) {
      let matchedPrefix = false;
      for (let dTail = 0; dTail <= Math.min(1, aw.length - 1) && !matchedPrefix; dTail++) {
        const aTok = awFold[aw.length - 1 - dTail];
        if (aTok.length < 3) continue;
        for (let sNxt = 0; sNxt <= Math.min(2, nw.length - 1); sNxt++) {
          const nTok = nwFold[sNxt];
          if (nTok.length > aTok.length && (nTok.startsWith(aTok) || nTok.endsWith(aTok))) {
            acc = aw.slice(0, aw.length - 1 - dTail).concat(nw.slice(sNxt)).join(' ');
            matchedPrefix = true;
            break;
          }
          if (aTok.length > nTok.length && nTok.length >= 3 && aTok.startsWith(nTok)) {
            acc = aw.slice(0, aw.length - dTail).concat(nw.slice(sNxt + 1)).join(' ');
            matchedPrefix = true;
            break;
          }
        }
      }
      if (matchedPrefix) continue;
    }

    if (ow > 0) {
      const keptHead = dropTail > 0 ? aw.slice(0, aw.length - dropTail) : aw;
      const rem = nw.slice(skipNxt + ow);
      acc = keptHead.concat(rem).join(' ');
    } else {
      const tail = acc.slice(-14).toLowerCase();
      let oc = 0;
      for (let k = Math.min(tail.length, nxt.length); k >= 3; k--) {
        if (tail.endsWith(nxt.slice(0, k).toLowerCase())) {
          oc = k;
          break;
        }
      }
      acc = oc > 0 ? acc + nxt.slice(oc) : acc + ' ' + nxt;
    }
  }
  return acc.replace(/\s+/g, ' ').trim();
}

function findWhitespaceCutX(
  img: RgbaImage,
  boxY: number,
  boxH: number,
  targetX: number,
  minX: number,
  maxX: number
): number {
  const xLo = Math.max(0, Math.floor(minX));
  const xHi = Math.min(img.width - 1, Math.floor(maxX));
  if (xHi <= xLo) return Math.max(0, Math.min(img.width, Math.round(targetX)));
  const y0 = Math.max(0, Math.floor(boxY + boxH * 0.12));
  const y1 = Math.min(img.height, Math.ceil(boxY + boxH * 0.88));
  let bestX = Math.round(targetX);
  let bestScore = Infinity;
  for (let x = xLo; x <= xHi; x++) {
    let colInk = 0;
    for (let y = y0; y < y1; y++) {
      const p = (y * img.width + x) * 4;
      const lum = 0.299 * img.data[p] + 0.587 * img.data[p + 1] + 0.114 * img.data[p + 2];
      if (lum < 175) colInk++;
    }
    // Prefer center of white gutter closest to targetX
    let neighInk = colInk * 2;
    if (x > xLo) {
      for (let y = y0; y < y1; y += 2) {
        const p = (y * img.width + x - 1) * 4;
        if (0.299 * img.data[p] + 0.587 * img.data[p + 1] + 0.114 * img.data[p + 2] < 175) neighInk++;
      }
    }
    if (x < xHi) {
      for (let y = y0; y < y1; y += 2) {
        const p = (y * img.width + x + 1) * 4;
        if (0.299 * img.data[p] + 0.587 * img.data[p + 1] + 0.114 * img.data[p + 2] < 175) neighInk++;
      }
    }
    const distPen = Math.abs(x - targetX) * 0.015;
    const score = neighInk + distPen;
    if (score < bestScore) {
      bestScore = score;
      bestX = x;
    }
  }
  return bestX;
}

export interface LocalOcrLine {
  text: string;
  conf: number;
  box: { x: number; y: number; w: number; h: number };
  charConf?: number[];
  alts?: DecoderAlt[];
  via: string;
}

export interface LocalOcrResult {
  text: string;
  lines: LocalOcrLine[];
  modelUsed: string;
  tier?: OcrTierId;
  elapsedMs: number;
}

async function decodeFlashLine(
  sessions: FlashSessions,
  crop: RgbaImage
): Promise<{ text: string; conf: number; charConf: number[] }> {
  const targetH = 32;
  const rawW = Math.max(16, Math.round((targetH * crop.width) / Math.max(1, crop.height)));
  const nw = Math.min(1024, Math.max(32, Math.ceil(rawW / 4) * 4));
  const nh = targetH;
  const arr = new Float32Array(nh * nw).fill(1.0);
  const drawW = Math.min(nw, rawW);
  const scaleX = crop.width / drawW;
  const scaleY = crop.height / nh;

  for (let dy = 0; dy < nh; dy++) {
    const sy = Math.min(crop.height - 1, Math.floor(dy * scaleY));
    for (let dx = 0; dx < drawW; dx++) {
      const sx = Math.min(crop.width - 1, Math.floor(dx * scaleX));
      const p = (sy * crop.width + sx) * 4;
      const lum = (0.299 * crop.data[p] + 0.587 * crop.data[p + 1] + 0.114 * crop.data[p + 2]) / 255;
      arr[dy * nw + dx] = lum;
    }
  }

  const inputName = sessions.model.inputNames[0] || 'image';
  const out = await sessions.model.run({
    [inputName]: new ort.Tensor('float32', arr, [1, 1, nh, nw]),
  });
  const outName = sessions.model.outputNames[0] || Object.keys(out)[0];
  const logits = out[outName].data as Float32Array;
  const [T, , C] = out[outName].dims;

  const chars: string[] = [];
  const charConf: number[] = [];
  let prevIdx = 0;
  for (let t = 0; t < T; t++) {
    const offset = t * C;
    const lp = logSoftmax(logits, offset, C);
    let bestId = 0;
    let bestVal = -Infinity;
    for (let c = 0; c < C; c++) {
      if (lp[c] > bestVal) {
        bestVal = lp[c];
        bestId = c;
      }
    }
    if (bestId !== 0 && bestId !== prevIdx) {
      const ch = sessions.vocab[bestId] ?? '';
      if (ch && ch !== '<blank>') {
        chars.push(ch);
        charConf.push(Math.exp(bestVal));
      }
    }
    prevIdx = bestId;
  }

  const avgConf = charConf.length
    ? charConf.reduce((s, x) => s + x, 0) / charConf.length
    : 0;
  return { text: chars.join(''), conf: Number(avgConf.toFixed(4)), charConf };
}

function resolveTier(params: { tier?: OcrTierId; model?: 'hw' | 'printed' | 'auto' }): OcrTierId {
  if (params.tier && params.tier in OCR_TIERS) {
    return params.tier;
  }
  if (params.model === 'hw') return 'pro';
  return 'standard';
}

export async function runLocalOcr(params: {
  imageBase64: string;
  model?: 'hw' | 'printed' | 'auto';
  tier?: OcrTierId;
  beam?: number;
  maxSide?: number;
  externalVision?: ExternalVisionConfig;
}): Promise<LocalOcrResult> {
  const t0 = Date.now();
  const img = decodeImageBase64(params.imageBase64);
  const lm = getServerDistilledLM();
  const tier = resolveTier(params);

  let model = params.model || 'auto';
  if (model === 'auto') {
    const isStrip = img.width / Math.max(1, img.height) >= 4.0 && img.height <= 160;
    model = isStrip ? 'hw' : 'printed';
  }

  if (tier === 'flash') {
    const flashSessions = await getFlashSessions();
    let boxes: Array<{ x: number; y: number; w: number; h: number; score: number }> = [];
    const isSingleLine = img.width / Math.max(1, img.height) >= 4.0 && img.height <= 160;
    if (isSingleLine) {
      boxes = [{ x: 0, y: 0, w: img.width, h: img.height, score: 1 }];
    } else {
      try {
        const printedSessions = await getPrintedSessions();
        const maxSide = Math.max(640, Math.min(1600, Number(params.maxSide) || 1280));
        const sc = Math.min(1, maxSide / Math.max(img.width, img.height));
        const rw = Math.max(1, Math.round(img.width * sc));
        const rh = Math.max(1, Math.round(img.height * sc));
        const pw = Math.max(32, Math.ceil(rw / 32) * 32);
        const ph = Math.max(32, Math.ceil(rh / 32) * 32);
        const nDet = pw * ph;
        const detArr = new Float32Array(3 * nDet);
        detArr.fill((1 - 0.485) / 0.229, 0, nDet);
        detArr.fill((1 - 0.456) / 0.224, nDet, 2 * nDet);
        detArr.fill((1 - 0.406) / 0.225, 2 * nDet, 3 * nDet);
        for (let dy = 0; dy < rh; dy++) {
          const sy = Math.min(img.height - 1, Math.floor((dy / Math.max(1, rh)) * img.height));
          for (let dx = 0; dx < rw; dx++) {
            const sx = Math.min(img.width - 1, Math.floor((dx / Math.max(1, rw)) * img.width));
            const p = (sy * img.width + sx) * 4;
            const idx = dy * pw + dx;
            detArr[idx] = (img.data[p] / 255 - 0.485) / 0.229;
            detArr[nDet + idx] = (img.data[p + 1] / 255 - 0.456) / 0.224;
            detArr[2 * nDet + idx] = (img.data[p + 2] / 255 - 0.406) / 0.225;
          }
        }
        const detOut = await printedSessions.det.run({
          x: new ort.Tensor('float32', detArr, [1, 3, ph, pw]),
        });
        const probData = detOut[printedSessions.det.outputNames[0] || Object.keys(detOut)[0]].data as Float32Array;
        boxes = detectPrintedBoxes(probData, pw, ph, rw, rh, rw / img.width, rh / img.height, img.width, img.height);
      } catch {
        boxes = [];
      }
      if (!boxes.length) {
        boxes = splitHorizontalInkBands(img).map((b) => ({ ...b, score: 1 }));
      }
    }

    const lines: LocalOcrLine[] = [];
    for (const box of boxes) {
      if (!hasSufficientInk(img, box)) continue;
      const crop = cropRgba(img, box.x, box.y, box.w, box.h);
      const dec = await decodeFlashLine(flashSessions, crop);
      const clean = normText(dec.text);
      if (!clean) continue;
      const post = contextualCorrectLine(clean, lm, { conf: dec.conf });
      lines.push({
        text: post.text,
        conf: dec.conf,
        box: { x: box.x, y: box.y, w: box.w, h: box.h },
        charConf: dec.charConf,
        alts: [{ text: post.text, score: dec.conf }],
        via: 'flash-crnn-int8-ctc',
      });
    }
    return {
      text: lines.map((l) => l.text).join('\n').trim(),
      lines,
      modelUsed: 'Flash CRNN Tiny CTC (INT8) + Distilled LM',
      tier: 'flash',
      elapsedMs: Date.now() - t0,
    };
  }

  if (model === 'hw') {
    const sessions = await getVuDangSessions();
    const beam = Math.max(1, Math.min(4, Math.round(Number(params.beam) || 4)));
    const bands = splitHorizontalInkBands(img);
    const lines: LocalOcrLine[] = [];
    for (const band of bands) {
      const crop = cropRgba(img, band.x, band.y, band.w, band.h);
      const dec = await decodeVuDangLine(sessions, crop, beam, lm);
      if (normText(dec.text)) {
        lines.push({
          text: dec.text,
          conf: dec.conf,
          box: band,
          charConf: dec.charConf,
          alts: dec.alts,
          via: 'vudang449-fp16-distilled',
        });
      }
    }
    let result: LocalOcrResult = {
      text: lines.map((l) => l.text).join('\n').trim(),
      lines,
      modelUsed: 'vudang449/vietocr-vietnamese-handwriting (FP16) + Distilled LM',
      tier,
      elapsedMs: Date.now() - t0,
    };
    if (tier === 'pro_api' && params.externalVision?.apiKey) {
      const avgConf = lines.length
        ? lines.reduce((s, l) => s + l.conf, 0) / lines.length
        : 0;
      if (shouldEscalateToExternalApi(tier, { text: result.text, confidence: avgConf })) {
        const cleanedB64 = params.imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
        const apiText = await callExternalVisionOcr(cleanedB64, 'image/jpeg', params.externalVision);
        if (apiText) {
          result = {
            ...result,
            text: apiText,
            modelUsed: `${result.modelUsed} + ${params.externalVision.provider} Vision API`,
            elapsedMs: Date.now() - t0,
          };
        }
      }
    }
    return result;
  }

  // Printed mode: det_v3 + dzngo INT8 KV-cache + distilled contextual post-repair
  const sessions = await getPrintedSessions();
  const maxSide = Math.max(640, Math.min(1600, Number(params.maxSide) || 1280));
  const sc = Math.min(1, maxSide / Math.max(img.width, img.height));
  const rw = Math.max(1, Math.round(img.width * sc));
  const rh = Math.max(1, Math.round(img.height * sc));
  const pw = Math.max(32, Math.ceil(rw / 32) * 32);
  const ph = Math.max(32, Math.ceil(rh / 32) * 32);
  const nDet = pw * ph;
  const detArr = new Float32Array(3 * nDet);
  // White normalized fill
  const fillR = (1 - 0.485) / 0.229;
  const fillG = (1 - 0.456) / 0.224;
  const fillB = (1 - 0.406) / 0.225;
  detArr.fill(fillR, 0, nDet);
  detArr.fill(fillG, nDet, 2 * nDet);
  detArr.fill(fillB, 2 * nDet, 3 * nDet);

  for (let dy = 0; dy < rh; dy++) {
    const sy = Math.min(img.height - 1, Math.floor((dy / Math.max(1, rh)) * img.height));
    for (let dx = 0; dx < rw; dx++) {
      const sx = Math.min(img.width - 1, Math.floor((dx / Math.max(1, rw)) * img.width));
      const p = (sy * img.width + sx) * 4;
      const idx = dy * pw + dx;
      detArr[idx] = (img.data[p] / 255 - 0.485) / 0.229;
      detArr[nDet + idx] = (img.data[p + 1] / 255 - 0.456) / 0.224;
      detArr[2 * nDet + idx] = (img.data[p + 2] / 255 - 0.406) / 0.225;
    }
  }

  const detOut = await sessions.det.run({
    x: new ort.Tensor('float32', detArr, [1, 3, ph, pw]),
  });
  const probData = detOut[sessions.det.outputNames[0] || Object.keys(detOut)[0]].data as Float32Array;
  let boxes = detectPrintedBoxes(probData, pw, ph, rw, rh, rw / img.width, rh / img.height, img.width, img.height);
  if (!boxes.length) {
    boxes = [{ x: 0, y: 0, w: img.width, h: img.height, score: 1 }];
  }

  const lines: LocalOcrLine[] = [];
  for (const box of boxes) {
    if (!hasSufficientInk(img, box)) continue;
    const projW = Math.ceil(Math.floor((32 * box.w) / Math.max(1, box.h)) / 10) * 10;
    let rawLineText = '';
    let lineConf = 0;
    let lineCharConf: number[] = [];

    if (projW <= 460) {
      const crop = cropRgba(img, box.x, box.y, box.w, box.h);
      const dec = await decodeDzngoChunk(sessions, crop);
      rawLineText = dec.text;
      lineConf = dec.conf;
      lineCharConf = dec.charConf;
    } else {
      const maxBoxW = Math.max(box.h * 4, Math.floor((440 / 32) * box.h));
      const overlap = Math.max(Math.round(box.h * 3.0), Math.round(maxBoxW * 0.28));
      const endX = box.x + box.w;
      const chunkTexts: string[] = [];
      let confSum = 0;
      let curX = box.x;
      while (curX < endX) {
        const remaining = endX - curX;
        let cutEnd = remaining <= maxBoxW
          ? endX
          : findWhitespaceCutX(img, box.y, box.h, curX + Math.round(maxBoxW * 0.85), curX + Math.round(maxBoxW * 0.56), Math.min(endX, curX + maxBoxW));
        cutEnd = Math.max(curX + Math.min(remaining, Math.max(24, box.h * 2)), Math.min(endX, cutEnd));
        const cw = Math.max(1, cutEnd - curX);
        const crop = cropRgba(img, curX, box.y, cw, box.h);
        const dec = await decodeDzngoChunk(sessions, crop);
        if (dec.text) chunkTexts.push(dec.text);
        lineCharConf.push(...dec.charConf);
        confSum += dec.conf;
        if (cutEnd >= endX) break;
        const rawNextStart = Math.max(curX + 24, cutEnd - overlap);
        const snappedNext = findWhitespaceCutX(
          img,
          box.y,
          box.h,
          rawNextStart,
          Math.max(curX + 16, rawNextStart - Math.round(box.h * 2.5)),
          Math.min(cutEnd - Math.max(12, Math.round(box.h * 1.4)), rawNextStart + Math.round(box.h * 2.5))
        );
        curX = Math.max(curX + 16, Math.min(cutEnd - 12, snappedNext));
      }
      rawLineText = stitchPrintedChunks(chunkTexts);
      lineConf = chunkTexts.length ? confSum / chunkTexts.length : 0;
    }

    const clean = normText(rawLineText)
      .replace(/\b19[6-9](\d\.\d+\.)/g, '$1');
    if (!clean) continue;
    // Drop narrow decorative SGK chevron/bullet badges hallucinated as 19xx years
    if (box.w <= Math.max(46, box.h * 1.85) && /^19[6-9]\d[.)]*$/.test(clean)) continue;
    const post = contextualCorrectLine(clean, lm, { conf: lineConf });
    lines.push({
      text: post.text,
      conf: Number(lineConf.toFixed(4)),
      box: { x: box.x, y: box.y, w: box.w, h: box.h },
      charConf: lineCharConf,
      alts: [{ text: post.text, score: Number(lineConf.toFixed(4)) }],
      via: 'dzngo-w8-distilled',
    });
  }

  let result: LocalOcrResult = {
    text: lines.map((l) => l.text).join('\n').trim(),
    lines,
    modelUsed: 'dzngo/vietocr-models (DBNet v3 + INT8 KV-Transformer) + Distilled LM',
    tier,
    elapsedMs: Date.now() - t0,
  };

  if (tier === 'pro_api' && params.externalVision?.apiKey) {
    const avgConf = lines.length
      ? lines.reduce((s, l) => s + l.conf, 0) / lines.length
      : 0;
    if (shouldEscalateToExternalApi(tier, { text: result.text, confidence: avgConf })) {
      const cleanedB64 = params.imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
      const apiText = await callExternalVisionOcr(cleanedB64, 'image/jpeg', params.externalVision);
      if (apiText) {
        result = {
          ...result,
          text: apiText,
          modelUsed: `${result.modelUsed} + ${params.externalVision.provider} Vision API`,
          elapsedMs: Date.now() - t0,
        };
      }
    }
  }

  return result;
}

export async function runLocalOcrBatch(
  items: Array<{
    imageBase64: string;
    model?: 'hw' | 'printed' | 'auto';
    tier?: OcrTierId;
    beam?: number;
    maxSide?: number;
    externalVision?: ExternalVisionConfig;
  }>
): Promise<{ results: LocalOcrResult[]; elapsedMs: number }> {
  const t0 = Date.now();
  const capped = items.slice(0, 24);
  const results: LocalOcrResult[] = [];
  for (const item of capped) {
    results.push(await runLocalOcr(item));
  }
  return { results, elapsedMs: Date.now() - t0 };
}
