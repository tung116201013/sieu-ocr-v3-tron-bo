import fs from 'fs';
import path from 'path';
import express from 'express';
import dotenv from 'dotenv';
import { GoogleGenAI } from '@google/genai';
import {
  ensureModelFile,
  getVietOcrVocabString,
  MODEL_SPECS,
  runLocalOcr,
  runLocalOcrBatch,
  warmLocalOcrSessions,
  type ModelKey,
} from './server/localOcr';
import {
  OCR_TIERS,
  type ExternalVisionConfig,
  type OcrTierId,
} from './ocr4-tiers';
import {
  computeBufferSha256,
  computeFileSha256,
  prepareZipArchive,
  writePreparedZipToStream,
  type ZipEntryInput,
} from './server/zipStream';
import {
  buildBundleReadmeMd,
  buildComprehensiveReportMd,
  BUNDLE_FILENAME,
  SECTION_D_ITEMS,
  SELF_CHECK_ROWS,
  type BundleManifestEntry,
} from './src/ocr3/bundleMeta';

dotenv.config();

const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  const dictPath = path.resolve(process.cwd(), 'public/assets/aistudio/am_tiet_vi-2_bd925c24.txt');
  app.get('/ocr/am_tiet_vi.txt', (_req, res) => {
    if (!fs.existsSync(dictPath)) {
      res.status(404).type('text/plain').send('Dictionary file not found');
      return;
    }
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    res.sendFile(dictPath);
  });

  app.get('/ocr/vietocr/:file', async (req, res) => {
    const file = String(req.params.file || '');
    try {
      if (file === 'vietocr.json') {
        const vocab = await getVietOcrVocabString();
        res.setHeader('Cache-Control', 'public, max-age=3600');
        res.json({
          architecture: 'kv-transformer',
          image_height: 32,
          image_min_width: 32,
          image_max_width: 512,
          max_seq_length: 128,
          sos: 1,
          eos: 2,
          offset: 4,
          vocab,
        });
        return;
      }
      const keyMap: Record<string, Parameters<typeof ensureModelFile>[0]> = {
        'det.onnx': 'det_v3',
        'encoder_w8.onnx': 'dz_enc_w8',
        'decoder_init_w8.onnx': 'dz_init_w8',
        'decoder_step_w8.onnx': 'dz_step_w8',
        'vocab.txt': 'dz_vocab',
        'vudang_encoder_fp16.onnx': 'vudang_enc',
        'vudang_decoder_fp16.onnx': 'vudang_dec',
        'vudang_vocab.txt': 'vudang_vocab',
        'flash_ocr_int8.onnx': 'flash_ocr_int8',
        'flash_vocab.txt': 'flash_vocab',
      };
      const key = keyMap[file];
      if (!key) {
        res.status(404).type('text/plain').send('Unknown OCR model file');
        return;
      }
      const localPath = await ensureModelFile(key);
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.sendFile(localPath);
    } catch (err) {
      res.status(502).json({
        code: 'network',
        error: err instanceof Error ? err.message : 'Không tải được mô hình ONNX',
      });
    }
  });

  app.get('/api/ocr-tiers', (_req, res) => {
    res.json({ tiers: OCR_TIERS });
  });

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim()),
      localOcr: true,
      tiers: Object.keys(OCR_TIERS),
    });
  });

  const collectBundleFiles = async () => {
    const cwd = process.cwd();
    const staticSpecs: Array<{ zipPath: string; category: string; relPath: string }> = [
      // 01-ban-giao
      { zipPath: '01-ban-giao/BAN_GIAO_CLAUDE_OCR3.md', category: 'handoff', relPath: 'public/ocr3/BAN_GIAO_CLAUDE_OCR3.md' },
      { zipPath: '01-ban-giao/GIAO_VIEC_HYDROGEN_OCR3.md', category: 'handoff', relPath: 'public/assets/aistudio/GIAO_VIEC_HYDROGEN_OCR3_8befd2fc.md' },
      { zipPath: '01-ban-giao/TAI_LIEU_PHU.txt', category: 'handoff', relPath: 'public/assets/aistudio/TAI_LIEU_PHU_53bfe0db.txt' },
      { zipPath: '01-ban-giao/dobai-ocr2-v2.1-4khoi.html', category: 'handoff', relPath: 'public/assets/aistudio/dobai-ocr2-v2.1-4khoi_d2b36a23.html' },
      // 03-ma-nguon-ocr3
      { zipPath: '03-ma-nguon-ocr3/ocr3-lo1.js', category: 'code', relPath: 'public/ocr3/ocr3-lo1.js' },
      { zipPath: '03-ma-nguon-ocr3/ocr3-lo2.js', category: 'code', relPath: 'public/ocr3/ocr3-lo2.js' },
      { zipPath: '03-ma-nguon-ocr3/ocr3-lo3.js', category: 'code', relPath: 'public/ocr3/ocr3-lo3.js' },
      { zipPath: '03-ma-nguon-ocr3/ocr3-tests.js', category: 'code', relPath: 'public/ocr3/ocr3-tests.js' },
      { zipPath: '03-ma-nguon-ocr3/ocr2-tests.js', category: 'code', relPath: 'public/assets/aistudio/ocr2-tests_d91e2260.js' },
      { zipPath: '03-ma-nguon-ocr3/core.ts', category: 'code', relPath: 'src/ocr3/core.ts' },
      { zipPath: '03-ma-nguon-ocr3/core.test.ts', category: 'code', relPath: 'src/ocr3/core.test.ts' },
      { zipPath: '03-ma-nguon-ocr3/localOcr.ts', category: 'code', relPath: 'server/localOcr.ts' },
      { zipPath: '03-ma-nguon-ocr3/server.ts', category: 'code', relPath: 'server.ts' },
      { zipPath: '03-ma-nguon-ocr3/distill_vi_resources.mjs', category: 'code', relPath: 'scripts/distill_vi_resources.mjs' },
      // 04-du-lieu
      { zipPath: '04-du-lieu/vi-distilled.json', category: 'data', relPath: 'public/ocr3/vi-distilled.json' },
      { zipPath: '04-du-lieu/am_tiet_vi.txt', category: 'data', relPath: 'public/assets/aistudio/am_tiet_vi-2_bd925c24.txt' },
      { zipPath: '04-du-lieu/sampleGroundTruth.ts', category: 'data', relPath: 'src/data/sampleGroundTruth.ts' },
      { zipPath: '04-du-lieu/samples/hw_0.jpg', category: 'data', relPath: 'public/assets/aistudio/hw_0_74823335.jpg' },
      { zipPath: '04-du-lieu/samples/hw_0_tien_xu_ly.png', category: 'data', relPath: 'public/assets/aistudio/hw_0_tien_xu_ly_61f515cd.png' },
      { zipPath: '04-du-lieu/samples/hw_0_vung_dong.png', category: 'data', relPath: 'public/assets/aistudio/hw_0_vung_dong_5fc763e0.png' },
      { zipPath: '04-du-lieu/samples/hw_1.jpg', category: 'data', relPath: 'public/assets/aistudio/hw_1_bcccf2bc.jpg' },
      { zipPath: '04-du-lieu/samples/vietocr_page.jpg', category: 'data', relPath: 'public/assets/aistudio/vietocr_page_7c806f6c.jpg' },
      { zipPath: '04-du-lieu/samples/vietocr_sample.png', category: 'data', relPath: 'public/assets/aistudio/vietocr_sample_9c2cf7a0.png' },
    ];

    const entries: ZipEntryInput[] = [];
    const manifestEntries: BundleManifestEntry[] = [];
    const missingModels: Array<{ fileName: string; reason: string }> = [];

    for (const spec of staticSpecs) {
      const abs = path.resolve(cwd, spec.relPath);
      if (!fs.existsSync(abs)) continue;
      const stat = fs.statSync(abs);
      const sha256 = await computeFileSha256(abs);
      entries.push({ zipPath: spec.zipPath, filePath: abs });
      manifestEntries.push({
        zipPath: spec.zipPath,
        category: spec.category,
        sizeBytes: stat.size,
        sha256,
      });
    }

    // Ensure all 8 ONNX model/vocab files in parallel (reuses /tmp/ocr3-models-cache)
    const modelKeys = Object.keys(MODEL_SPECS) as ModelKey[];
    const modelResults = await Promise.allSettled(
      modelKeys.map(async (key) => ({
        key,
        fileName: MODEL_SPECS[key].fileName,
        localPath: await ensureModelFile(key),
      }))
    );

    for (let i = 0; i < modelKeys.length; i++) {
      const r = modelResults[i];
      const fileName = MODEL_SPECS[modelKeys[i]].fileName;
      if (r.status === 'fulfilled') {
        const stat = fs.statSync(r.value.localPath);
        const sha256 = await computeFileSha256(r.value.localPath);
        const zipPath = `05-models/${fileName}`;
        entries.push({ zipPath, filePath: r.value.localPath });
        manifestEntries.push({
          zipPath,
          category: 'models',
          sizeBytes: stat.size,
          sha256,
        });
      } else {
        missingModels.push({
          fileName,
          reason: r.reason instanceof Error ? r.reason.message : String(r.reason),
        });
      }
    }

    try {
      const vocab = await getVietOcrVocabString();
      const cfgBuf = Buffer.from(
        JSON.stringify(
          {
            architecture: 'kv-transformer',
            image_height: 32,
            image_min_width: 32,
            image_max_width: 512,
            max_seq_length: 128,
            sos: 1,
            eos: 2,
            offset: 4,
            vocab,
          },
          null,
          2
        ),
        'utf8'
      );
      const zipPath = '05-models/vietocr.json';
      entries.push({ zipPath, data: cfgBuf });
      manifestEntries.push({
        zipPath,
        category: 'models',
        sizeBytes: cfgBuf.length,
        sha256: computeBufferSha256(cfgBuf),
      });
    } catch (err) {
      missingModels.push({
        fileName: 'vietocr.json',
        reason: err instanceof Error ? err.message : String(err),
      });
    }

    const generatedAt = new Date().toISOString();

    const reportJsonBuf = Buffer.from(
      JSON.stringify(
        {
          generatedAt,
          bundleName: BUNDLE_FILENAME,
          selfCheck: SELF_CHECK_ROWS.map(([item, status]) => ({ item, status })),
          sectionD: SECTION_D_ITEMS,
          missingModels,
        },
        null,
        2
      ),
      'utf8'
    );
    const reportJsonPath = '02-bao-cao/bao-cao-tu-ra-va-muc-d.json';
    entries.push({ zipPath: reportJsonPath, data: reportJsonBuf });
    manifestEntries.push({
      zipPath: reportJsonPath,
      category: 'report',
      sizeBytes: reportJsonBuf.length,
      sha256: computeBufferSha256(reportJsonBuf),
    });

    const reportMdBuf = Buffer.from(
      buildComprehensiveReportMd({
        generatedAt,
        entries: manifestEntries,
        missingModels,
      }),
      'utf8'
    );
    const reportMdPath = '02-bao-cao/BAO_CAO_TONG_HOP.md';
    entries.push({ zipPath: reportMdPath, data: reportMdBuf });
    manifestEntries.push({
      zipPath: reportMdPath,
      category: 'report',
      sizeBytes: reportMdBuf.length,
      sha256: computeBufferSha256(reportMdBuf),
    });

    const manifestBuf = Buffer.from(
      JSON.stringify(
        {
          generatedAt,
          bundleName: BUNDLE_FILENAME,
          totalFiles: manifestEntries.length + 3, // includes manifest.json, 02-bao-cao/manifest.json, and README.md
          totalSourceBytes: manifestEntries.reduce((s, e) => s + e.sizeBytes, 0),
          missingModels,
          files: manifestEntries,
        },
        null,
        2
      ),
      'utf8'
    );
    entries.push({ zipPath: '02-bao-cao/manifest.json', data: manifestBuf });
    entries.push({ zipPath: 'manifest.json', data: manifestBuf });

    const readmeBuf = Buffer.from(
      buildBundleReadmeMd({
        generatedAt,
        fileCount: entries.length + 1,
        missingModels,
      }),
      'utf8'
    );
    entries.push({ zipPath: 'README.md', data: readmeBuf });

    return { entries, manifestEntries, missingModels, generatedAt };
  };

  const BUNDLE_CACHE_DIR = '/tmp/ocr3-bundle-cache';
  const BUNDLE_CHUNK_SIZE = 4 * 1024 * 1024; // 4 MiB per chunk (safe under proxy limits)
  let pendingBundleBuild: Promise<{
    zipPath: string;
    fileCount: number;
    totalBytes: number;
    missingModels: Array<{ fileName: string; reason: string }>;
  }> | null = null;
  let lastBundleMeta: {
    zipPath: string;
    fileCount: number;
    totalBytes: number;
    missingModels: Array<{ fileName: string; reason: string }>;
    builtAt: number;
  } | null = null;

  const ensureCachedBundleZip = async (forceFresh = false) => {
    const zipPath = path.join(BUNDLE_CACHE_DIR, BUNDLE_FILENAME);
    if (
      !forceFresh &&
      lastBundleMeta &&
      lastBundleMeta.missingModels.length === 0 &&
      fs.existsSync(zipPath) &&
      fs.statSync(zipPath).size === lastBundleMeta.totalBytes &&
      Date.now() - lastBundleMeta.builtAt < 30 * 60 * 1000
    ) {
      return lastBundleMeta;
    }

    if (pendingBundleBuild) return pendingBundleBuild;

    pendingBundleBuild = (async () => {
      fs.mkdirSync(BUNDLE_CACHE_DIR, { recursive: true });
      const { entries, missingModels } = await collectBundleFiles();
      const archive = await prepareZipArchive(entries);
      const tmpPath = `${zipPath}.part.${Date.now()}`;
      await new Promise<void>((resolve, reject) => {
        const ws = fs.createWriteStream(tmpPath);
        ws.on('error', reject);
        ws.on('finish', resolve);
        writePreparedZipToStream(archive, ws)
          .then(() => ws.end())
          .catch((err) => {
            ws.destroy();
            reject(err);
          });
      });
      fs.renameSync(tmpPath, zipPath);
      const meta = {
        zipPath,
        fileCount: entries.length,
        totalBytes: archive.totalBytes,
        missingModels,
        builtAt: Date.now(),
      };
      lastBundleMeta = meta;
      return meta;
    })().finally(() => {
      pendingBundleBuild = null;
    });

    return pendingBundleBuild;
  };

  app.post('/api/bundle/prepare', async (_req, res) => {
    try {
      const meta = await ensureCachedBundleZip(false);
      const chunkCount = Math.ceil(meta.totalBytes / BUNDLE_CHUNK_SIZE);
      res.setHeader('Cache-Control', 'no-store');
      res.json({
        ready: true,
        fileName: BUNDLE_FILENAME,
        fileCount: meta.fileCount,
        totalBytes: meta.totalBytes,
        chunkSize: BUNDLE_CHUNK_SIZE,
        chunkCount,
        missingModels: meta.missingModels,
      });
    } catch (err) {
      res.status(500).json({
        ready: false,
        error: err instanceof Error ? err.message : 'Không chuẩn bị được gói .zip.',
      });
    }
  });

  app.get('/api/bundle/chunk', async (req, res) => {
    try {
      const index = Number(req.query.index);
      const size = Number(req.query.size || BUNDLE_CHUNK_SIZE);
      if (!Number.isInteger(index) || index < 0) {
        res.status(400).json({ code: 'invalid', error: 'Tham số index không hợp lệ.' });
        return;
      }
      if (!Number.isInteger(size) || size < 1 || size > 16 * 1024 * 1024) {
        res.status(400).json({ code: 'invalid', error: 'Tham số size không hợp lệ.' });
        return;
      }

      const meta = await ensureCachedBundleZip(false);
      const start = index * size;
      if (start >= meta.totalBytes) {
        res.status(416).json({ code: 'range', error: 'Vượt quá kích thước tệp .zip.' });
        return;
      }
      const end = Math.min(meta.totalBytes - 1, start + size - 1);
      const len = end - start + 1;

      res.status(200);
      res.setHeader('Content-Type', 'application/octet-stream');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Content-Length', String(len));
      res.setHeader('X-Bundle-Total-Bytes', String(meta.totalBytes));
      res.setHeader('X-Chunk-Start', String(start));
      res.setHeader('X-Chunk-End', String(end));
      res.setHeader('Cache-Control', 'no-store');

      const rs = fs.createReadStream(meta.zipPath, { start, end });
      rs.on('error', (err) => {
        if (!res.headersSent) {
          res.status(500).json({ code: 'server', error: err.message });
        } else {
          res.destroy(err);
        }
      });
      rs.pipe(res);
    } catch (err) {
      if (!res.headersSent) {
        res.status(500).json({
          code: 'server',
          error: err instanceof Error ? err.message : 'Lỗi đọc mảnh tệp .zip.',
        });
      }
    }
  });

  app.get('/api/bundle.zip', async (req, res) => {
    try {
      const meta = await ensureCachedBundleZip(false);
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Content-Disposition', `attachment; filename="${BUNDLE_FILENAME}"`);
      res.setHeader('Accept-Ranges', 'bytes');
      res.setHeader('Cache-Control', 'no-store');

      const rangeHeader = req.headers.range;
      if (rangeHeader) {
        const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
        if (match) {
          const start = match[1] ? Number(match[1]) : 0;
          const end = match[2] ? Math.min(meta.totalBytes - 1, Number(match[2])) : meta.totalBytes - 1;
          if (Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start <= end && start < meta.totalBytes) {
            res.status(206);
            res.setHeader('Content-Range', `bytes ${start}-${end}/${meta.totalBytes}`);
            res.setHeader('Content-Length', String(end - start + 1));
            fs.createReadStream(meta.zipPath, { start, end }).pipe(res);
            return;
          }
        }
      }

      res.setHeader('Content-Length', String(meta.totalBytes));
      const rs = fs.createReadStream(meta.zipPath);
      rs.on('error', (err) => {
        if (!res.headersSent) res.status(500).json({ code: 'server', error: err.message });
        else res.destroy(err);
      });
      rs.pipe(res);
    } catch (err) {
      if (!res.headersSent) {
        res.status(500).json({
          code: 'server',
          error: err instanceof Error ? err.message : 'Lỗi tạo gói .zip trọn bộ.',
        });
      } else {
        res.destroy(err instanceof Error ? err : undefined);
      }
    }
  });

  app.post('/api/local-ocr', async (req, res) => {
    const { imageBase64, model, tier, beam, maxSide, externalVision } = (req.body || {}) as {
      imageBase64?: unknown;
      model?: unknown;
      tier?: unknown;
      beam?: unknown;
      maxSide?: unknown;
      externalVision?: ExternalVisionConfig;
    };
    if (typeof imageBase64 !== 'string' || !imageBase64.trim() || imageBase64.length > 20_000_000) {
      res.status(400).json({ code: 'invalid', error: 'Dữ liệu ảnh base64 không hợp lệ hoặc vượt giới hạn.' });
      return;
    }
    const safeModel = model === 'hw' || model === 'printed' || model === 'auto' ? model : 'auto';
    const safeTier: OcrTierId | undefined =
      tier === 'flash' || tier === 'standard' || tier === 'pro' || tier === 'pro_api' ? tier : undefined;
    try {
      const result = await runLocalOcr({
        imageBase64,
        model: safeModel,
        tier: safeTier,
        beam: typeof beam === 'number' ? beam : undefined,
        maxSide: typeof maxSide === 'number' ? maxSide : undefined,
        externalVision,
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        code: 'ocr2-model',
        error: err instanceof Error ? err.message : 'Lỗi suy luận ONNX cục bộ.',
      });
    }
  });

  app.post('/api/local-ocr-batch', async (req, res) => {
    const items = (req.body as { items?: unknown })?.items;
    if (!Array.isArray(items) || !items.length || items.length > 24) {
      res.status(400).json({ code: 'invalid', error: 'Danh sách ảnh batch phải từ 1 đến 24 mục.' });
      return;
    }
    const clean = items
      .map((it) => {
        const obj = (it || {}) as {
          imageBase64?: unknown;
          model?: unknown;
          tier?: unknown;
          beam?: unknown;
          maxSide?: unknown;
          externalVision?: ExternalVisionConfig;
        };
        if (typeof obj.imageBase64 !== 'string' || !obj.imageBase64.trim() || obj.imageBase64.length > 10_000_000) {
          return null;
        }
        const safeTier: OcrTierId | undefined =
          obj.tier === 'flash' || obj.tier === 'standard' || obj.tier === 'pro' || obj.tier === 'pro_api'
            ? obj.tier
            : undefined;
        return {
          imageBase64: obj.imageBase64,
          model: (obj.model === 'hw' || obj.model === 'printed' || obj.model === 'auto' ? obj.model : 'auto') as 'hw' | 'printed' | 'auto',
          tier: safeTier,
          beam: typeof obj.beam === 'number' ? obj.beam : undefined,
          maxSide: typeof obj.maxSide === 'number' ? obj.maxSide : undefined,
          externalVision: obj.externalVision,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
    if (!clean.length) {
      res.status(400).json({ code: 'invalid', error: 'Không có ảnh hợp lệ trong batch.' });
      return;
    }
    try {
      const result = await runLocalOcrBatch(clean);
      res.json(result);
    } catch (err) {
      res.status(500).json({
        code: 'ocr2-model',
        error: err instanceof Error ? err.message : 'Lỗi suy luận batch ONNX cục bộ.',
      });
    }
  });

  app.post('/api/vision', async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey || !apiKey.trim()) {
      res.status(503).json({
        code: 'network',
        error: 'Chưa cấu hình GEMINI_API_KEY trong Settings > Secrets của máy chủ.',
      });
      return;
    }

    const { images, prompt } = req.body as {
      images?: Array<{ mimeType?: string; data?: string }>;
      prompt?: string;
    };

    if (!Array.isArray(images) || images.length === 0 || !prompt || typeof prompt !== 'string') {
      res.status(400).json({ code: 'invalid', error: 'Thiếu ảnh hoặc câu lệnh gửi AI.' });
      return;
    }

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const parts: Array<{ inlineData: { mimeType: string; data: string } } | { text: string }> = images
        .slice(0, 6)
        .filter((img) => img && typeof img.data === 'string' && img.data.length > 0)
        .map((img) => ({
          inlineData: {
            mimeType: img.mimeType && img.mimeType.startsWith('image/') ? img.mimeType : 'image/jpeg',
            data: img.data as string,
          },
        }));

      if (parts.length === 0) {
        res.status(400).json({ code: 'invalid', error: 'Dữ liệu ảnh base64 không hợp lệ.' });
        return;
      }

      parts.push({ text: prompt });

      const genConfig = {
        temperature: 0.05,
        topP: 0.85,
        systemInstruction:
          'Bạn là bộ máy OCR chính xác tuyệt đối cho tiếng Việt có dấu, chữ viết tay, tiếng Anh và công thức Toán/Lý/Hóa. Chỉ chép nguyên văn nội dung nhìn thấy trong ảnh, bảo toàn dấu thanh và LaTeX khi được yêu cầu; tuyệt đối không suy diễn hay thêm lời giải thích.',
      };

      let response;
      try {
        response = await ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: { parts },
          config: genConfig,
        });
      } catch (firstErr: unknown) {
        const msg1 = firstErr instanceof Error ? firstErr.message : String(firstErr);
        if (/503|UNAVAILABLE|high demand/i.test(msg1)) {
          await new Promise((r) => setTimeout(r, 450));
          response = await ai.models.generateContent({
            model: 'gemini-4-hydrogen',
            contents: { parts },
            config: genConfig,
          });
        } else {
          throw firstErr;
        }
      }

      res.json({
        text: (response.text || '').trim(),
      });
    } catch (err: unknown) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      let friendly = rawMsg;
      if (/503|UNAVAILABLE|high demand/i.test(rawMsg)) {
        friendly = 'Dịch vụ Gemini Vision đang bận tạm thời (503).';
      } else if (/429|RESOURCE_EXHAUSTED|quota/i.test(rawMsg)) {
        friendly = 'Vượt hạn mức gọi Gemini Vision tạm thời (429).';
      } else if (/permission|api_key|403|401/i.test(rawMsg)) {
        friendly = 'Khóa GEMINI_API_KEY không hợp lệ hoặc thiếu quyền (403).';
      } else {
        try {
          const parsedErr = JSON.parse(rawMsg);
          if (parsedErr?.error?.message) friendly = String(parsedErr.error.message);
        } catch {
          // keep rawMsg
        }
      }
      const status = /permission|api_key|403|400|401/i.test(rawMsg) ? 400 : 502;
      res.status(status).json({
        code: 'network',
        error: friendly,
      });
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Siêu OCR v3 server listening on http://0.0.0.0:${PORT}`);
    warmLocalOcrSessions().catch(() => {});
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
