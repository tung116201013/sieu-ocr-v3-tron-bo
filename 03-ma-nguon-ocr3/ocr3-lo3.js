/* ===== DOBAl OCR v3 — LÔ 3: ocr-hybrid + hw-local slot + ocr-lang + ocr-export (.txt/.md/.docx/.csv/Nạp đề) ===== */
(function () {
  'use strict';
  const win = window, doc = document;
  const $ = id => doc.getElementById(id);
  const say = m => { try { if (typeof toast === 'function') toast(m); } catch (e) {} };
  const yieldTick = () => new Promise(r => setTimeout(r, 0));

  function mkErr(code, detail) {
    try {
      if (win.TL && typeof win.TL.mkErr === 'function') return win.TL.mkErr(code, detail);
      if (win.LIBX && win.LIBX._ && typeof win.LIBX._.mkErr === 'function') return win.LIBX._.mkErr(code, detail);
    } catch (e) {}
    const e = new Error(detail ? String(detail) : ('Lỗi OCR (' + code + ')'));
    e.code = code; return e;
  }
  function checkAbort(signal) {
    if (signal && signal.aborted) { const e = mkErr('invalid', 'Đã hủy xử lý.'); e.aborted = true; throw e; }
  }
  function freeCanvas(cv) { if (cv) try { cv.width = 0; cv.height = 0; } catch (e) {} }

  /* ================= 3C. ĐA NGÔN NGỮ CHỮ LATIN (ocr-lang) ================= */
  const SUPPORTED_LANGS = [
    { code: 'vie', name: 'Tiếng Việt', tess: 'vie', script: 'vi' },
    { code: 'eng', name: 'Tiếng Anh', tess: 'eng', script: 'en' },
    { code: 'vie+eng', name: 'Việt + Anh (mặc định)', tess: 'vie+eng', script: 'mixed' },
    { code: 'fra', name: 'Tiếng Pháp', tess: 'fra', script: 'fra' },
    { code: 'spa', name: 'Tiếng Tây Ban Nha', tess: 'spa', script: 'spa' },
    { code: 'deu', name: 'Tiếng Đức', tess: 'deu', script: 'deu' },
    { code: 'ita', name: 'Tiếng Ý', tess: 'ita', script: 'ita' },
    { code: 'por', name: 'Tiếng Bồ Đào Nha', tess: 'por', script: 'por' },
    { code: 'ind', name: 'Tiếng Indonesia', tess: 'ind', script: 'ind' }
  ];

  const EN_HINT_RE = /\b(the|and|for|with|this|that|from|have|what|which|when|where|unit|lesson|test|exam|teacher|student|choose|correct|answer|sentence|complete|following)\b/i;
  const VI_CHAR_RE = /[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/i;
  const SPA_CHAR_RE = /[ñ¿¡]|(\b(el|la|los|las|que|por|para|con|una|es)\b)/i;
  const DEU_CHAR_RE = /[ßäöüÄÖÜ]|(\b(der|die|das|und|ist|nicht|mit|ein|eine)\b)/i;
  const FRA_CHAR_RE = /[çœæÇŒÆ«»]|(\b(les|des|une|pour|avec|dans|est|sont)\b)/i;

  function detectLineLang(text) {
    const s = String(text == null ? '' : text).normalize('NFC').trim();
    if (!s) return { lang: 'unknown', conf: 0 };
    if (VI_CHAR_RE.test(s)) {
      if (EN_HINT_RE.test(s)) return { lang: 'mixed', conf: 0.78 };
      return { lang: 'vi', conf: 0.92 };
    }
    if (DEU_CHAR_RE.test(s)) return { lang: 'deu', conf: 0.85 };
    if (SPA_CHAR_RE.test(s)) return { lang: 'spa', conf: 0.82 };
    if (FRA_CHAR_RE.test(s)) return { lang: 'fra', conf: 0.82 };
    if (EN_HINT_RE.test(s)) return { lang: 'eng', conf: 0.86 };
    return { lang: 'mixed', conf: 0.55 };
  }

  /* ================= 3B. CHỮ VIẾT TAY CỤC BỘ ONNX (hw-local) ================= */
  const MAX_LOCAL_HW_PX = 12000000;
  async function canvasToLocalDataUrl(imgOrCv) {
    let cv = null, created = false;
    if (typeof HTMLCanvasElement !== 'undefined' && imgOrCv instanceof HTMLCanvasElement) {
      cv = imgOrCv;
    } else if (win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.pre === 'function') {
      const pr = await win.LIBX.ocr2.pre(imgOrCv, { grayscale: false, inkEnhance: false, illumination: false, sharpen: false, denoise: false, deskew: false, autoRotate: false, trim: false, resize: false, binarize: false });
      cv = pr.canvas; created = true;
    }
    try {
      if (!cv || !cv.width || !cv.height) throw mkErr('empty', 'Ảnh đầu vào trống.');
      const px = cv.width * cv.height;
      let outCv = cv, scaled = false;
      if (px > MAX_LOCAL_HW_PX) {
        const sc = Math.sqrt(MAX_LOCAL_HW_PX / px);
        outCv = doc.createElement('canvas');
        outCv.width = Math.max(1, Math.floor(cv.width * sc));
        outCv.height = Math.max(1, Math.floor(cv.height * sc));
        const octx = outCv.getContext('2d');
        octx.fillStyle = '#ffffff';
        octx.fillRect(0, 0, outCv.width, outCv.height);
        octx.drawImage(cv, 0, 0, outCv.width, outCv.height);
        scaled = true;
      }
      try {
        const mime = (outCv.height > 64 || outCv.width > 220) ? 'image/jpeg' : 'image/png';
        return outCv.toDataURL(mime, 0.92);
      } finally {
        if (scaled) freeCanvas(outCv);
      }
    } finally {
      if (created) freeCanvas(cv);
    }
  }

  const hwLocal = {
    ready: true,
    note: 'Đã nối vudang449/vietocr-vietnamese-handwriting (FP16 ONNX) + Distilled LM qua /api/local-ocr.',
    async recognize(lineCanvas, opts) {
      opts = opts || {};
      checkAbort(opts.signal);
      const imageBase64 = await canvasToLocalDataUrl(lineCanvas);
      const beam = Math.max(1, Math.min(4, Math.round(Number(opts.beam) || 4)));
      let resp;
      try {
        resp = await fetch('/api/local-ocr', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ imageBase64, model: 'hw', beam }),
          signal: opts.signal
        });
      } catch (netErr) {
        if (opts.signal && opts.signal.aborted) { const ab = mkErr('invalid', 'Đã hủy xử lý.'); ab.aborted = true; throw ab; }
        throw mkErr('network', 'Không kết nối được /api/local-ocr cho hwLocal.');
      }
      if (!resp || !resp.ok) {
        const errJ = await resp.json().catch(() => ({}));
        throw mkErr('ocr2-model', (errJ && errJ.error) || ('Lỗi /api/local-ocr (' + (resp && resp.status) + ')'));
      }
      const data = await resp.json();
      const lines = Array.isArray(data && data.lines) ? data.lines : [];
      const conf = lines.length
        ? lines.reduce((s, l) => s + (l.conf == null ? 0.75 : l.conf), 0) / lines.length
        : 0;
      const alts = lines[0] && Array.isArray(lines[0].alts) ? lines[0].alts : [];
      return {
        text: (data && data.text) || '',
        lines,
        conf: Number(conf.toFixed(4)),
        alts,
        via: 'hw-local-onnx',
        modelUsed: (data && data.modelUsed) || ''
      };
    },
    async recognizeBatch(lineCanvases, opts) {
      opts = opts || {};
      const list = Array.isArray(lineCanvases) ? lineCanvases : [];
      if (!list.length) return [];
      checkAbort(opts.signal);
      const beam = Math.max(1, Math.min(4, Math.round(Number(opts.beam) || 4)));
      const items = [];
      for (let i = 0; i < list.length; i++) {
        items.push({ imageBase64: await canvasToLocalDataUrl(list[i]), model: opts.model || 'hw', beam });
      }
      const resp = await fetch('/api/local-ocr-batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items }),
        signal: opts.signal
      });
      if (!resp || !resp.ok) {
        const errJ = await resp.json().catch(() => ({}));
        throw mkErr('ocr2-model', (errJ && errJ.error) || ('Lỗi /api/local-ocr-batch (' + (resp && resp.status) + ')'));
      }
      const data = await resp.json();
      return Array.isArray(data && data.results) ? data.results : [];
    }
  };

  /* ================= 3A. LAI MÁY + AI CHO CHỮ VIẾT TAY (ocr-hybrid) ================= */
  async function cropOrigLineBlob(srcImgOrCv, box) {
    let sx = 0, sy = 0, sw = 0, sh = 0;
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    let baseCv = null, created = false;
    if (typeof HTMLCanvasElement !== 'undefined' && srcImgOrCv instanceof HTMLCanvasElement) {
      baseCv = srcImgOrCv;
    } else if (typeof preFn === 'function') {
      const pr = await preFn(srcImgOrCv, { grayscale: false, inkEnhance: false, illumination: false, sharpen: false, denoise: false, deskew: false, autoRotate: false, trim: false, resize: false, binarize: false });
      baseCv = pr.canvas; created = true;
    }
    try {
      if (!baseCv) throw mkErr('unsupported', 'Không đọc được ảnh gốc để cắt dòng.');
      if (box) {
        sx = Math.max(0, Math.floor(box.x) - 6);
        sy = Math.max(0, Math.floor(box.y) - 6);
        sw = Math.min(baseCv.width - sx, Math.ceil(box.w) + 12);
        sh = Math.min(baseCv.height - sy, Math.ceil(box.h) + 12);
      } else {
        sx = 0; sy = 0; sw = baseCv.width; sh = baseCv.height;
      }
      sw = Math.max(8, sw); sh = Math.max(8, sh);
      const scale = sh < 56 ? Math.min(3.5, Math.min(2000 / Math.max(8, sw), 64 / Math.max(12, sh))) : 1;
      const effScale = Math.max(1, scale);
      const pad = 10;
      const outW = Math.max(8, Math.round(sw * effScale));
      const outH = Math.max(8, Math.round(sh * effScale));
      const crop = doc.createElement('canvas');
      crop.width = outW + pad * 2; crop.height = outH + pad * 2;
      try {
        const ctx = crop.getContext('2d');
        ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, crop.width, crop.height);
        ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(baseCv, sx, sy, sw, sh, pad, pad, outW, outH);
        return await new Promise((ok, no) => {
          if (crop.toBlob) crop.toBlob(b => (b ? ok(b) : no(new Error('toBlob-null'))), 'image/jpeg', 0.93);
          else ok(new Blob([], { type: 'image/jpeg' }));
        });
      } finally { freeCanvas(crop); }
    } finally { if (created) freeCanvas(baseCv); }
  }

  async function runHybrid(imagesIn, opts) {
    opts = opts || {};
    const images = Array.isArray(imagesIn) ? imagesIn : [imagesIn];
    const t0 = Date.now(), onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {}, signal = opts.signal;
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (!ocr2 || typeof ocr2.run !== 'function') throw mkErr('invalid', 'Thiếu LIBX.ocr2.run');

    const confThreshold = opts.confThreshold != null ? Number(opts.confThreshold) : 0.72;
    const baseTier = opts.machineTier || ((await ocr2.hasModelCache(opts.modelBase)) ? 'standard' : 'fast');
    onProg(8, 'Bước 1/2: Máy đọc toàn trang (' + baseTier + ')…');
    const machineRes = await ocr2.run(images, Object.assign({}, opts, { tier: baseTier, mode: undefined, signal }));

    const lines = Array.isArray(machineRes.lines) ? machineRes.lines.slice() : [];
    const suspectIdx = [];
    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      const langRes = detectLineLang(ln.text);
      ln.lang = langRes.lang;
      const lowConf = ln.conf == null || ln.conf < confThreshold;
      const hasWeird = /\[?\?\]|[\u0300-\u036f]|[^\S\r\n]{2,}|\b[bcdfghjklmnpqrstvwxz]{4,}\b/i.test(ln.text || '');
      if (lowConf || hasWeird || ln.regionType === 'handwriting') suspectIdx.push(i);
    }

    const notes = (machineRes.notes || []).slice();
    let aiCalls = 0;
    if (!suspectIdx.length) {
      notes.push('Mọi dòng đều đạt độ tin cậy máy >= ' + Math.round(confThreshold * 100) + '% — không cần gửi AI.');
      return Object.assign({}, machineRes, { tier: 'hybrid', notes, aiCalls: 0, elapsedMs: Date.now() - t0 });
    }

    if (typeof opts.askVision !== 'function') {
      notes.push('Có ' + suspectIdx.length + ' dòng nghi ngờ nhưng chưa nối AI nhìn ảnh — giữ nguyên bản máy đọc.');
      return Object.assign({}, machineRes, { tier: 'hybrid', notes, aiCalls: 0, elapsedMs: Date.now() - t0 });
    }
    if (typeof opts.confirm !== 'function') throw mkErr('invalid', 'Cần xác nhận trước khi gửi dòng cắt cho AI.');
    const okSend = await opts.confirm(suspectIdx.length + ' dòng chữ viết tay / độ tin cậy thấp');
    if (!okSend) {
      notes.push('Người dùng từ chối gửi ' + suspectIdx.length + ' dòng cho AI — giữ kết quả máy.');
      return Object.assign({}, machineRes, { tier: 'hybrid', notes, aiCalls: 0, elapsedMs: Date.now() - t0 });
    }

    onProg(55, 'Bước 2/2: Cắt ' + suspectIdx.length + ' dòng gốc gửi AI kiểm chéo…');
    const blobs = [];
    for (let k = 0; k < suspectIdx.length; k++) {
      checkAbort(signal);
      const ln = lines[suspectIdx[k]];
      const srcImg = images[ln.pageIndex || 0] || images[0];
      blobs.push(await cropOrigLineBlob(srcImg, ln.box));
    }

    const subjHint = opts.subject ? ('Môn học / ngữ cảnh: ' + opts.subject + '. ') : '';
    const langHint = opts.lang ? ('Ngôn ngữ chính: ' + opts.lang + '. ') : 'Tiếng Việt có dấu / tiếng Anh. ';
    const batchSize = 4;
    const totalBatches = Math.ceil(blobs.length / batchSize);
    for (let b = 0; b < blobs.length; b += batchSize) {
      checkAbort(signal);
      const batchIdxs = suspectIdx.slice(b, b + batchSize);
      const batchBlobs = blobs.slice(b, b + batchSize);
      const draftHints = batchIdxs.map((li, j) => (j + 1) + '. Máy đọc: "' + (lines[li].text || '') + '"').join('\n');
      const prompt = 'Đọc chính xác từng ảnh dòng chữ (mỗi ảnh tương ứng 1 dòng kết quả theo đúng thứ tự, đánh số 1.., không giải thích). '
        + subjHint + langHint + 'Giữ nguyên dấu tiếng Việt và ký hiệu; chỗ không đọc được ghi [?].\nGợi ý máy đọc:\n' + draftHints;

      aiCalls++;
      onProg(60 + Math.round(((b / batchSize + 1) / Math.max(1, totalBatches)) * 35), 'AI đọc lại lô ' + (b / batchSize + 1) + '/' + totalBatches + '…');
      let ans1 = String((await opts.askVision(batchBlobs, prompt)) || '').trim();
      let ansLines1 = ans1.split(/\n+/).map(s => s.replace(/^\d+[\.)]\s*/, '').trim()).filter(Boolean);

      let ansLines2 = null;
      if (opts.dualVote) {
        aiCalls++;
        const ans2 = String((await opts.askVision(batchBlobs, prompt + '\nKiểm tra thật kỹ dấu thanh và chữ số.')) || '').trim();
        ansLines2 = ans2.split(/\n+/).map(s => s.replace(/^\d+[\.)]\s*/, '').trim()).filter(Boolean);
      }

      for (let j = 0; j < batchIdxs.length; j++) {
        const li = batchIdxs[j];
        const v1 = ansLines1[j];
        if (!v1) continue;
        if (ansLines2 && ansLines2[j] && ansLines2[j] !== v1) {
          lines[li].text = v1 + ' [Cần soát: ' + ansLines2[j] + ']';
          lines[li].conf = 0.65;
        } else {
          lines[li].text = v1;
          lines[li].conf = 0.94;
        }
        lines[li].via = 'hybrid-ai';
      }
      await yieldTick();
    }

    const stitched = lines.map(l => l.text).filter(Boolean).join('\n');
    notes.push('Chế độ lai: đã gửi ' + suspectIdx.length + '/' + lines.length + ' dòng nghi ngờ cho AI (' + aiCalls + ' lượt).');
    return { text: stitched, pageTexts: [stitched], lines, notes, tier: 'hybrid', aiCalls, elapsedMs: Date.now() - t0 };
  }

  /* ================= 3D. XUẤT KẾT QUẢ & NỐI NẠP ĐỀ (ocr-export) ================= */
  const xmlEsc = s => String(s == null ? '' : s).replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&apos;');

  const SUBTYPE_VI_LABELS = {
    'bar-chart': 'Biểu đồ cột',
    'hbar-chart': 'Biểu đồ cột ngang',
    'pie-chart': 'Biểu đồ tròn / tỉ lệ',
    'wave-diagram': 'Đồ thị sóng / Hàm tuần hoàn',
    'line-chart': 'Biểu đồ đường',
    'axis-plot': 'Đồ thị tọa độ / Biểu đồ',
    'geometry': 'Hình hình học',
    'diagram': 'Hình minh họa / Sơ đồ'
  };

  function formatTableCellsMarkdown(cells, rows, cols) {
    if (!rows || !cols) return '';
    const g = Array.from({ length: rows }, () => new Array(cols).fill(''));
    const spanNotes = [];
    for (const c of cells || []) {
      const clean = String(c.text == null ? '' : c.text).replace(/\r\n?/g, '\n').replace(/\n+/g, '<br/>').replace(/\|/g, '\\|').trim();
      if (g[c.r] && c.c < cols) g[c.r][c.c] = clean;
      const rs = Math.max(1, c.rs || 1), cs = Math.max(1, c.cs || 1);
      if (rs > 1 || cs > 1) {
        for (let dr = 0; dr < rs; dr++) {
          for (let dc = 0; dc < cs; dc++) {
            if ((dr || dc) && g[c.r + dr] && c.c + dc < cols && !g[c.r + dr][c.c + dc]) {
              g[c.r + dr][c.c + dc] = dr === 0 ? '↳' : '″';
            }
          }
        }
        spanNotes.push('"' + (clean || '?') + '" (' + rs + '×' + cs + ')');
      }
    }
    const mdLines = ['| ' + g[0].join(' | ') + ' |', '| ' + new Array(cols).fill('---').join(' | ') + ' |'];
    for (let r = 1; r < rows; r++) mdLines.push('| ' + g[r].join(' | ') + ' |');
    if (spanNotes.length) { mdLines.push(''); mdLines.push('*Ghi chú ô gộp: ' + spanNotes.join(', ') + '*'); }
    return mdLines.join('\n');
  }

  function formatTextAsMarkdown(raw) {
    const src = String(raw || '').replace(/\r\n?/g, '\n').trim();
    if (!src) return '';
    const lines = src.split('\n');
    const out = [];
    for (let i = 0; i < lines.length; i++) {
      const tr = lines[i].trim();
      if (!tr) { if (out.length && out[out.length - 1] !== '') out.push(''); continue; }
      if (/^(?:#{1,6}\s|>\s|[-*+]\s|\d+\.\s|\$\$|\|)/.test(tr)) { out.push(tr); continue; }
      if (/^[•▪◦‣]\s*/.test(tr)) { out.push('- ' + tr.replace(/^[•▪◦‣]\s*/, '')); continue; }
      if (/^(CHƯƠNG|PHẦN|MỤC)\s+[IVXLCDM0-9]+\b/i.test(tr) && tr.length <= 90) { out.push('## ' + tr); continue; }
      if (/^(Bài|Câu|Ví dụ|Thí nghiệm)\s+\d+[\.:]/.test(tr) && tr.length <= 110) { out.push('### ' + tr); continue; }
      out.push(tr);
    }
    return out.join('\n').replace(/\n{3,}/g, '\n\n').trim();
  }

  function toText(blocksOrRes) {
    const blocks = Array.isArray(blocksOrRes) ? blocksOrRes : (blocksOrRes && Array.isArray(blocksOrRes.blocks) ? blocksOrRes.blocks : null);
    if (!blocks) return String((blocksOrRes && blocksOrRes.text) || blocksOrRes || '');
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    return blocks.slice().sort((a, b) => (a.order || 0) - (b.order || 0)).map(b => {
      if (b.type === 'formula') return b.unicode || (ocr2 && ocr2.latexToUnicode ? ocr2.latexToUnicode(b.latex || b.text) : (b.latex || b.text || ''));
      if (b.type === 'table' && Array.isArray(b.cells) && b.rows && b.cols) {
        const g = Array.from({ length: b.rows }, () => new Array(b.cols).fill(''));
        b.cells.forEach(c => { if (g[c.r] && c.c < b.cols) g[c.r][c.c] = c.text || ''; });
        return g.map(r => r.join(' | ')).join('\n');
      }
      if (b.type === 'figure') {
        const series = Array.isArray(b.chartSeries) && b.chartSeries.length
          ? b.chartSeries.map(pt => pt.label + ': ' + (pt.value != null ? pt.value : (pt.pct + '%'))).join('; ')
          : '';
        const lbls = Array.isArray(b.labels) && b.labels.length ? b.labels.join(', ') : '';
        if (b.text && series && !b.text.includes(b.chartSeries[0].label)) return b.text + '\n' + series;
        if (b.text && lbls && !b.text.includes(lbls)) return b.text + ' (Nhãn: ' + lbls + ')';
        return b.text || (series ? '[Biểu đồ: ' + series + ']' : (lbls ? '[Hình: ' + lbls + ']' : ''));
      }
      return b.text || b.md || '';
    }).filter(Boolean).join('\n\n').trim();
  }

  function toMarkdown(blocksOrRes, opts) {
    opts = opts || {};
    const imageMode = opts.imageMode || 'ref';
    const blocks = Array.isArray(blocksOrRes) ? blocksOrRes : (blocksOrRes && Array.isArray(blocksOrRes.blocks) && blocksOrRes.blocks.length ? blocksOrRes.blocks : null);
    if (!blocks) {
      const raw = String((blocksOrRes && (blocksOrRes.md || blocksOrRes.text)) || '');
      const body = formatTextAsMarkdown(raw);
      return opts.title && body ? ('# ' + opts.title.trim() + '\n\n' + body) : body;
    }
    const imgRefs = [];
    const parts = [];
    if (opts.title) parts.push('# ' + String(opts.title).trim());

    for (const b of blocks.slice().sort((a, b) => (a.order || 0) - (b.order || 0))) {
      if (b.type === 'formula') {
        const ltx = String(b.latex || b.text || '').replace(/^\$\$|\$\$$/g, '').trim();
        if (ltx) parts.push('$$' + ltx + '$$');
        continue;
      }
      if (b.type === 'table') {
        let mdTable = String(b.md || '').trim();
        if (!mdTable && Array.isArray(b.cells) && b.rows && b.cols) {
          mdTable = formatTableCellsMarkdown(b.cells, b.rows, b.cols);
        } else if (mdTable && Array.isArray(b.cells) && !mdTable.includes('Ghi chú ô gộp')) {
          const merged = b.cells.filter(c => (c.rs || 1) > 1 || (c.cs || 1) > 1);
          if (merged.length) {
            mdTable += '\n\n*Ghi chú ô gộp: ' + merged.map(c => '"' + (c.text || '?').trim() + '" (' + (c.rs || 1) + '×' + (c.cs || 1) + ')').join(', ') + '*';
          }
        }
        if (mdTable || b.text) parts.push(mdTable || b.text);
        continue;
      }
      if (b.type === 'figure') {
        const typeLabel = (b.subType && SUBTYPE_VI_LABELS[b.subType]) ||
          (b.figureType === 'chart' ? 'Đồ thị / Biểu đồ' : (b.figureType === 'geometry' ? 'Hình hình học' : 'Hình minh họa'));
        const alt = (Array.isArray(b.labels) && b.labels.length ? (typeLabel + ': ' + b.labels.join(', ')) : (b.text || typeLabel)).replace(/[\[\]]/g, '');
        const dim = b.box && b.box.w && b.box.h ? (' · ' + Math.round(b.box.w) + '×' + Math.round(b.box.h) + 'px') : '';
        const figLines = ['> **[' + typeLabel + dim + ']**'];
        if (b.img && imageMode !== 'none') {
          if (imageMode === 'inline') {
            figLines.push('');
            figLines.push('![' + alt + '](' + b.img + ')');
          } else {
            const refId = 'fig-' + (imgRefs.length + 1);
            imgRefs.push({ id: refId, dataUri: b.img });
            figLines.push('');
            figLines.push('![' + alt + '][' + refId + ']');
          }
        }
        if (Array.isArray(b.chartSeries) && b.chartSeries.length > 0) {
          figLines.push('');
          const hasVal = b.chartSeries.some(pt => pt.value != null && pt.value !== '');
          const hasPct = b.chartSeries.some(pt => pt.pct != null);
          figLines.push(hasVal && hasPct ? '| Mục / Trục | Giá trị | Tỉ lệ (%) |' : (hasPct ? '| Mục / Thành phần | Tỉ lệ (%) |' : '| Mục / Trục | Giá trị đo |'));
          figLines.push(hasVal && hasPct ? '| --- | --- | --- |' : '| --- | --- |');
          for (const pt of b.chartSeries) {
            const lbl = String(pt.label || '—').replace(/\|/g, '\\|');
            const val = pt.value != null && pt.value !== '' ? String(pt.value).replace(/\|/g, '\\|') : '—';
            const pct = pt.pct != null ? (pt.pct + '%') : '—';
            if (hasVal && hasPct) figLines.push('| ' + lbl + ' | ' + val + ' | ' + pct + ' |');
            else if (hasPct) figLines.push('| ' + lbl + ' | ' + pct + ' |');
            else figLines.push('| ' + lbl + ' | ' + val + ' |');
          }
        } else if (Array.isArray(b.labels) && b.labels.length > 0) {
          figLines.push('');
          figLines.push('- Nhãn / Đỉnh đọc được: `' + b.labels.join('`, `') + '`');
        }
        if (b.summaryMd) {
          figLines.push('');
          figLines.push(String(b.summaryMd).trim());
        } else if (b.text && !String(b.text).startsWith('[')) {
          figLines.push('');
          figLines.push('*' + String(b.text).trim() + '*');
        }
        parts.push(figLines.join('\n'));
        continue;
      }
      if (b.type === 'header') { if (b.text) parts.push('> ' + String(b.text).trim()); continue; }
      if (b.type === 'footer') { if (b.text) parts.push('*' + String(b.text).trim() + '*'); continue; }
      const ft = formatTextAsMarkdown(b.text || '');
      if (ft) parts.push(ft);
    }

    if (imgRefs.length > 0) {
      parts.push(imgRefs.map(r => '[' + r.id + ']: ' + r.dataUri).join('\n'));
    }
    return parts.filter(Boolean).join('\n\n').trim();
  }

  function toCsv(tableBlock) {
    if (!tableBlock) return '';
    if (tableBlock.csv) return tableBlock.csv;
    const rows = tableBlock.rows || 0, cols = tableBlock.cols || 0, cells = tableBlock.cells || [];
    const g = Array.from({ length: rows }, () => new Array(cols).fill(''));
    cells.forEach(c => { if (g[c.r] && c.c < cols) g[c.r][c.c] = c.text || ''; });
    const esc = v => (/[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v);
    return g.map(r => r.map(esc).join(',')).join('\n');
  }

  function toNapDe(blocksOrRes) {
    // Converts mixed OCR result into clean exam parser text (Unicode chemistry/math + linear table summary)
    return toText(blocksOrRes).replace(/\r\n?/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  }

  function dataUrlToUint8(dataUrl) {
    const comma = String(dataUrl || '').indexOf(',');
    if (comma < 0) return null;
    const b64 = dataUrl.slice(comma + 1), bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8;
  }

  function buildOoxmlTable(b) {
    const rows = b.rows || 0, cols = b.cols || 0, cells = b.cells || [];
    if (!rows || !cols) return '<w:p><w:r><w:t xml:space="preserve">' + xmlEsc(b.text || '') + '</w:t></w:r></w:p>';
    const map = new Map(), vMergeCont = new Set(), skipHoriz = new Set();
    cells.forEach(c => {
      map.set(c.r + ':' + c.c, c);
      const rs = Math.max(1, c.rs || 1), cs = Math.max(1, c.cs || 1);
      for (let dr = 0; dr < rs; dr++) {
        for (let dc = 0; dc < cs; dc++) {
          if (dr === 0 && dc === 0) continue;
          if (dr === 0 && dc > 0) skipHoriz.add(c.r + ':' + (c.c + dc));
          else if (dr > 0 && dc === 0) vMergeCont.add((c.r + dr) + ':' + c.c + ':' + cs);
          else skipHoriz.add((c.r + dr) + ':' + (c.c + dc));
        }
      }
    });
    const vContMap = new Map();
    vMergeCont.forEach(k => {
      const parts = k.split(':');
      vContMap.set(parts[0] + ':' + parts[1], Number(parts[2]) || 1);
    });
    let x = '<w:tbl><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4" w:color="CBD5E1"/><w:left w:val="single" w:sz="4" w:color="CBD5E1"/><w:bottom w:val="single" w:sz="4" w:color="CBD5E1"/><w:right w:val="single" w:sz="4" w:color="CBD5E1"/><w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/><w:insideV w:val="single" w:sz="4" w:color="CBD5E1"/></w:tblBorders></w:tblPr>';
    for (let r = 0; r < rows; r++) {
      x += '<w:tr>';
      for (let c = 0; c < cols; c++) {
        const key = r + ':' + c;
        if (skipHoriz.has(key)) continue;
        if (vContMap.has(key)) {
          const contCs = vContMap.get(key);
          x += '<w:tc><w:tcPr>' + (contCs > 1 ? '<w:gridSpan w:val="' + contCs + '"/>' : '') + '<w:vMerge/></w:tcPr><w:p/></w:tc>';
          continue;
        }
        const cell = map.get(key) || { r, c, rs: 1, cs: 1, text: '' };
        const cs = Math.max(1, cell.cs || 1), rs = Math.max(1, cell.rs || 1);
        let tcPr = '';
        if (cs > 1) tcPr += '<w:gridSpan w:val="' + cs + '"/>';
        if (rs > 1) tcPr += '<w:vMerge w:val="restart"/>';
        x += '<w:tc>' + (tcPr ? '<w:tcPr>' + tcPr + '</w:tcPr>' : '') + '<w:p><w:r><w:t xml:space="preserve">' + xmlEsc(cell.text || '') + '</w:t></w:r></w:p></w:tc>';
      }
      x += '</w:tr>';
    }
    x += '</w:tbl><w:p/>';
    return x;
  }

  async function toDocx(blocksOrRes) {
    if (!win.TL || typeof win.TL.lib !== 'function') throw mkErr('unsupported', 'Thiếu TL.lib("jszip") để xuất .docx');
    const Z = await win.TL.lib('jszip');
    const zip = new Z();
    const blocks = Array.isArray(blocksOrRes) ? blocksOrRes : (blocksOrRes && Array.isArray(blocksOrRes.blocks) ? blocksOrRes.blocks : [{ type: 'text', order: 1, text: String((blocksOrRes && blocksOrRes.text) || blocksOrRes || '') }]);
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    let bodyXml = '', imgRelXml = '', imgCount = 0;

    for (const b of blocks.slice().sort((a, c) => (a.order || 0) - (c.order || 0))) {
      if (b.type === 'table') {
        bodyXml += buildOoxmlTable(b);
      } else if (b.type === 'formula') {
        const u = b.unicode || (ocr2 && ocr2.latexToUnicode ? ocr2.latexToUnicode(b.latex || b.text) : (b.latex || b.text || ''));
        bodyXml += '<w:p><w:r><w:t xml:space="preserve">' + xmlEsc(u) + '</w:t></w:r></w:p>';
      } else if (b.type === 'figure' && b.img) {
        const u8 = dataUrlToUint8(b.img);
        if (u8) {
          imgCount++;
          const mediaName = 'image' + imgCount + '.png';
          const rId = 'rIdImg' + imgCount;
          zip.file('word/media/' + mediaName, u8);
          imgRelXml += '<Relationship Id="' + rId + '" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/' + mediaName + '"/>';
          bodyXml += '<w:p><w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"><wp:extent cx="3600000" cy="2400000"/><wp:docPr id="' + imgCount + '" name="Figure ' + imgCount + '"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="' + imgCount + '" name="' + mediaName + '"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="' + rId + '" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="3600000" cy="2400000"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>';
        }
        if (b.text) bodyXml += '<w:p><w:r><w:t xml:space="preserve">' + xmlEsc(b.text) + '</w:t></w:r></w:p>';
      } else {
        String(b.text || '').replace(/\r\n?/g, '\n').split('\n').forEach(l => {
          bodyXml += '<w:p><w:r><w:t xml:space="preserve">' + xmlEsc(l) + '</w:t></w:r></w:p>';
        });
      }
    }

    const H = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
    zip.file('[Content_Types].xml', H + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-officedocument.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>');
    zip.file('_rels/.rels', H + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>');
    zip.file('word/_rels/document.xml.rels', H + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + imgRelXml + '</Relationships>');
    zip.file('word/document.xml', H + '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + bodyXml + '</w:body></w:document>');
    return await zip.generateAsync({ type: 'blob', mimeType: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' });
  }

  function attach(libx) {
    libx.ocr2 = libx.ocr2 || {};
    libx.ocr2.lang = {
      SUPPORTED_LANGS,
      detectLineLang,
      getList: () => SUPPORTED_LANGS.slice()
    };
    libx.ocr2.hwLocal = hwLocal;
    libx.ocr2._runHybrid = runHybrid;
    libx.ocr2.hybrid = runHybrid;
    libx.ocr2.export = { toText, toMarkdown, toCsv, toDocx, toNapDe };
  }

  if (win.LIBX) attach(win.LIBX);
  else {
    const t0 = Date.now();
    const iv = setInterval(() => {
      if (win.LIBX) { clearInterval(iv); attach(win.LIBX); }
      else if (Date.now() - t0 >= 3000) { clearInterval(iv); say('ocr3-lo3: thiếu LIBX'); }
    }, 100);
  }
})();
