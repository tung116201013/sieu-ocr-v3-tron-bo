/* ===== Bộ THỬ nguyên văn cho OCR v3 (Lô 1 + Lô 2 + Lô 3 + hồi quy v2.1) — chạy offline không mạng ===== */
(function () {
  'use strict';
  const win = window, doc = document;

  async function testLo1BenchAndDecoder() {
    const loi = [], so = {};
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (!ocr2 || !ocr2.bench) return { ten: 'v3-lo1-bench-decoder', dat: false, loi: ['Thiếu LIBX.ocr2.bench'], so };

    const origFetch = win.fetch, origOrt = win.ort;
    const base = '/__test_ocr3/vietocr/';
    const metaJson = JSON.stringify({
      image_height: 32, image_min_width: 32, image_max_width: 512,
      max_seq_length: 32, sos: 1, eos: 2, offset: 4,
      vocab: 'aAàÀbBcCdDeEêÊgGhHiIkKlLmMnNoOôÔơƠpPqQrRsStTuUưƯvVxXyY '
    });
    const metaObj = JSON.parse(metaJson);

    const cv = doc.createElement('canvas');
    cv.width = 280; cv.height = 80;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, 280, 80);
    ctx.fillStyle = '#000'; ctx.font = 'bold 28px Arial'; ctx.fillText('bà', 20, 50);

    try {
      // 1) Pure metric assertions: cer, wer, dauErr
      const c1 = ocr2.bench.cer('Xin   chào\nViệt', 'Xin chào Vi\u0065\u0323\u0302t');
      const d1 = ocr2.bench.dauErr('van sach', 'vẫn sạch');
      so.cerNfc = c1; so.dauErr = d1;
      if (c1 !== 0) loi.push('cer NFC sai: ' + c1);
      if (Math.abs(d1 - 0.25) > 1e-6) loi.push('dauErr sai: ' + d1 + ' (kỳ vọng 0.25)');

      // 2) Beam = 1 (greedy) vs Beam = 3 (beam search beats greedy trap!)
      await ocr2.clearModelCache();
      const cache = await caches.open('dobai-ocr2-v1');
      await cache.put(base + 'vietocr.json', new Response(metaJson));
      await cache.put(base + 'det.onnx', new Response(new Uint8Array([1, 2, 3, 4])));
      await cache.put(base + 'vietocr_decoder.onnx', new Response(new Uint8Array([5, 6, 7, 8])));
      await cache.put(base + 'vietocr_encoder.onnx', new Response(new Uint8Array([9, 10, 11, 12])));

      class FakeTensor {
        constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
        dispose() {}
      }
      const idxA = metaObj.vocab.indexOf('a') + metaObj.offset;
      const idxB = metaObj.vocab.indexOf('b') + metaObj.offset;
      const idxAgrave = metaObj.vocab.indexOf('à') + metaObj.offset;

      win.ort = {
        env: { wasm: {} },
        Tensor: FakeTensor,
        InferenceSession: {
          async create(buf) {
            const tag = buf[0];
            if (tag === 1) {
              return {
                outputNames: ['out'],
                async run(feeds) {
                  const [, , ph, pw] = feeds.x.dims;
                  const map = new Float32Array(pw * ph);
                  for (let y = 10; y < 38 && y < ph; y++) for (let x = 12; x < 160 && x < pw; x++) map[y * pw + x] = 0.92;
                  return { out: new FakeTensor('float32', map, [1, 1, ph, pw]) };
                },
                async release() {}
              };
            }
            if (tag === 9) {
              return {
                outputNames: ['hidden', 'encoder_outputs'],
                async run() {
                  return {
                    hidden: new FakeTensor('float32', new Float32Array(64), [1, 64]),
                    encoder_outputs: new FakeTensor('float32', new Float32Array(128), [1, 1, 128])
                  };
                },
                async release() {}
              };
            }
            return {
              outputNames: ['log_probs', 'new_hidden'],
              async run(feeds) {
                const tok = Number(feeds.tgt.data[0]);
                const lp = new Float32Array(metaObj.vocab.length + metaObj.offset + 2).fill(-15);
                if (tok === metaObj.sos) {
                  lp[idxA] = -0.35; // greedy picks 'a'
                  lp[idxB] = -0.55; // beam also keeps 'b'
                } else if (tok === idxA) {
                  lp[idxAgrave] = -6.0; // dead end for greedy
                } else if (tok === idxB) {
                  lp[idxAgrave] = -0.02; // strong continuation 'bà'
                } else {
                  lp[metaObj.eos] = -0.01;
                }
                return {
                  log_probs: new FakeTensor('float32', lp, [1, lp.length]),
                  new_hidden: new FakeTensor('float32', new Float32Array(64), [1, 64])
                };
              },
              async release() {}
            };
          }
        }
      };

      const rGreedy = await ocr2.run(cv, { tier: 'standard', beam: 1, modelBase: base, pre: { autoRotate: false, deskew: false, trim: false } });
      const rBeam = await ocr2.run(cv, { tier: 'standard', beam: 3, modelBase: base, adaptive: false, pre: { autoRotate: false, deskew: false, trim: false } });
      so.beam1 = rGreedy.text; so.beam3 = rBeam.text;
      if (rGreedy.text !== 'aà') loi.push('beam=1 không khớp greedy: "' + rGreedy.text + '"');
      if (rBeam.text !== 'bà') loi.push('beam=3 không thắng bẫy greedy: "' + rBeam.text + '"');
      if (!rBeam.lines[0] || !Array.isArray(rBeam.lines[0].charConf) || rBeam.lines[0].charConf.length !== 2) {
        loi.push('Thiếu charConf[] từng ký tự');
      }
      if (!rBeam.lines[0] || !Array.isArray(rBeam.lines[0].alts) || rBeam.lines[0].alts.length < 2) {
        loi.push('Thiếu n-best alts[]');
      }

      // 3) Context-aware ocr-post + personal dict + English/scientific protection + chemical formula fix + ROVER + ultra beam=8
      const miniDict = ['thường', 'trường', 'tiếng', 'việt', 'chương', 'phương'];
      const fx = await ocr2.fix('teacher acid trườmg cos 2a H2S04 Na2Ss04 2H20 SBD', { syllables: miniDict, autoApply: true, lines: [{ text: 'teacher acid trườmg cos 2a H2S04 Na2Ss04 2H20 SBD', conf: 0.65 }] });
      so.postFixed = fx.text;
      if (fx.text !== 'teacher acid trường cos 2a H2SO4 Na2SO4 2H2O SBD') loi.push('ocr-post v3 sửa sai/làm hỏng ký hiệu: "' + fx.text + '"');

      if (!ocr2.MODEL_PROFILES || !ocr2.MODEL_PROFILES.ultra || ocr2.MODEL_PROFILES.ultra.beam !== 8) {
        loi.push('Thiếu cấu hình MODEL_PROFILES.ultra (beam=8)');
      }
      if (typeof ocr2.fuseVariantsROVER === 'function') {
        const rv = ocr2.fuseVariantsROVER([
          { text: 'Họ vẫn lau sach từng vết bẩn', conf: 0.72 },
          { text: 'Họ vẫn Iau sạch từng vết bẩn', conf: 0.70 },
          { text: 'Họ văn lau sạch từng vết bẩn', conf: 0.68 }
        ]);
        so.rover = rv.text;
        if (rv.text !== 'Họ vẫn lau sạch từng vết bẩn') loi.push('ROVER consensus fusion sai: "' + rv.text + '"');
      }

      await ocr2.learnEdit('fap', 'pháp');
      const fxPersonal = await ocr2.fix('fap', { syllables: miniDict, autoApply: true, lines: [{ text: 'fap', conf: 0.5 }] });
      if (fxPersonal.text !== 'pháp') loi.push('Từ điển cá nhân không có tác dụng: "' + fxPersonal.text + '"');

      // 4) Distilled contextual bigram repair + hwLocal / distilled tier offline routing
      const fxDistilled = await ocr2.fix('vớt trở lại vết bẩm đi bộ', {
        syllables: ['vớt', 'vứt', 'trở', 'lại', 'vết', 'bẩm', 'bẩn', 'đi', 'bộ'],
        distilled: false,
        autoApply: true,
        lines: [{ text: 'vớt trở lại vết bẩm đi bộ', conf: 0.7 }]
      });
      so.distilledFix = fxDistilled.text;
      if (fxDistilled.text !== 'vứt trở lại vết bẩn đi bộ') {
        loi.push('Sửa ngữ cảnh bigram chưng cất sai: "' + fxDistilled.text + '"');
      }

      if (!ocr2.hwLocal || !ocr2.hwLocal.ready) {
        loi.push('Thiếu LIBX.ocr2.hwLocal.ready === true');
      } else {
        win.fetch = async (url, init) => {
          if (String(url).includes('/api/local-ocr')) {
            const body = JSON.parse((init && init.body) || '{}');
            return new Response(JSON.stringify({
              text: body.model === 'hw' ? 'cẩn thận' : 'Chữ in',
              lines: [{ text: body.model === 'hw' ? 'cẩn thận' : 'Chữ in', conf: 0.91, box: { x: 0, y: 0, w: 120, h: 32 }, via: 'mock-local' }],
              modelUsed: 'mock-distilled',
              elapsedMs: 12
            }), { status: 200, headers: { 'Content-Type': 'application/json' } });
          }
          return origFetch(url, init);
        };
        const hwMockRes = await ocr2.hwLocal.recognize(cv, { beam: 4 });
        const distRes = await ocr2.run(cv, { tier: 'distilled', localModel: 'hw', pre: { trim: false, deskew: false, autoRotate: false } });
        so.distilledRoute = distRes.text;
        if (hwMockRes.text !== 'cẩn thận' || distRes.text !== 'cẩn thận') {
          loi.push('Định tuyến tier distilled / hwLocal sai: ' + distRes.text);
        }

        // 5) Combined v3 + Distilled ensemble fusion + tier='combined' offline fallback
        const fusedLine = await ocr2.fuseEngines(
          [{ text: 'trườmg cos H2SO4', conf: 0.91, box: { x: 0, y: 0, w: 180, h: 30 } }],
          [{ text: 'trường cos H2S04', conf: 0.86, box: { x: 2, y: 1, w: 175, h: 28 } }],
          { syllables: miniDict, distilled: false }
        );
        so.fusedCombined = fusedLine.text;
        if (fusedLine.text !== 'trường cos H2SO4') {
          loi.push('Hợp nhất fuseEngines v3 + chưng cất sai: "' + fusedLine.text + '"');
        }

        const origTess = win.Tesseract;
        win.Tesseract = {
          async createWorker() {
            return {
              async setParameters() {},
              async recognize() {
                return {
                  data: {
                    text: 'H2SO4 va truong hoc',
                    confidence: 92,
                    lines: [{ text: 'H2SO4 va trường', confidence: 92, bbox: { x0: 0, y0: 0, x1: 120, y1: 32 } }]
                  }
                };
              },
              async terminate() {}
            };
          }
        };
        try {
          const combRes = await ocr2.run(cv, {
            tier: 'combined',
            syllables: ['trường', 'tiếng', 'việt'],
            distilled: false,
            pre: { trim: false, deskew: false, autoRotate: false }
          });
          so.combinedText = combRes.text;
          if (!combRes.text) loi.push('tier combined trả về chuỗi rỗng');

          // Fallback when /api/local-ocr is offline
          win.fetch = async (url, init) => {
            if (String(url).includes('/api/local-ocr')) throw new Error('offline');
            return origFetch(url, init);
          };
          const combOffline = await ocr2.run(cv, {
            tier: 'combined',
            syllables: ['trường', 'tiếng', 'việt'],
            distilled: false,
            pre: { trim: false, deskew: false, autoRotate: false }
          });
          if (!combOffline.text || !combOffline.notes.some(n => /dự phòng/i.test(n))) {
            loi.push('tier combined không tự dự phòng mượt khi ngoại tuyến');
          }
        } finally { win.Tesseract = origTess; }
      }
    } catch (e) {
      loi.push('Ngoại lệ: ' + ((e && e.message) || e));
    } finally {
      win.fetch = origFetch; win.ort = origOrt;
      cv.width = cv.height = 0;
      await ocr2.clearModelCache().catch(() => {});
    }
    return { ten: 'v3-lo1-bench-decoder', dat: loi.length === 0, loi, so };
  }

  async function testLo2LayoutTableMathSuper() {
    const loi = [], so = {};
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (!ocr2 || typeof ocr2.layout !== 'function' || typeof ocr2.table !== 'function' || typeof ocr2.math !== 'function') {
      return { ten: 'v3-lo2-layout-table-math', dat: false, loi: ['Thiếu API Lô 2 (layout/table/math)'], so };
    }

    // Build synthetic composite page canvas: text block + 3x3 ruled table + centered formula + triangle figure
    const cv = doc.createElement('canvas');
    cv.width = 760; cv.height = 980;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, 760, 980);

    // 1. Printed text block (top)
    ctx.fillStyle = '#000000';
    ctx.font = '22px Arial, sans-serif';
    ctx.fillText('Bai 1: Khao sat phan ung hoa hoc trong dung dich', 60, 110);
    ctx.fillText('Tinh nong do mol cua dung dich thu duoc sau phan ung.', 60, 145);

    // 2. Centered formula band (fraction rule + stacked numerator/denominator)
    ctx.font = 'bold 20px Arial, sans-serif';
    ctx.fillText('H2SO4 + 2NaOH', 290, 235);
    ctx.fillRect(280, 248, 200, 3);
    ctx.fillText('Na2SO4 + 2H2O', 290, 275);

    // 3. 3x3 ruled table (middle)
    const tx = 80, ty = 340, cw = 180, ch = 48;
    ctx.strokeStyle = '#000000'; ctx.lineWidth = 3;
    for (let r = 0; r <= 3; r++) {
      ctx.beginPath(); ctx.moveTo(tx, ty + r * ch); ctx.lineTo(tx + 3 * cw, ty + r * ch); ctx.stroke();
    }
    for (let c = 0; c <= 3; c++) {
      ctx.beginPath(); ctx.moveTo(tx + c * cw, ty); ctx.lineTo(tx + c * cw, ty + 3 * ch); ctx.stroke();
    }
    ctx.font = '18px Arial, sans-serif';
    const tblData = [['Chat', 'So mol', 'Khoi luong'], ['Fe', '0.1', '5.6 g'], ['Cu', '0.2', '12.8 g']];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) ctx.fillText(tblData[r][c], tx + c * cw + 14, ty + r * ch + 31);
    }

    // 4. Geometry triangle figure (bottom)
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(380, 580); ctx.lineTo(200, 840); ctx.lineTo(560, 840); ctx.closePath(); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(380, 580); ctx.lineTo(380, 840); ctx.stroke();

    try {
      const lay = await ocr2.layout(cv);
      const types = lay.regions.map(r => r.type);
      so.detectedTypes = types;
      so.regionCount = lay.regions.length;
      if (!types.includes('table')) loi.push('Layout không nhận ra bảng (table): ' + types.join(','));
      if (!types.includes('figure')) loi.push('Layout không nhận ra hình vẽ (figure): ' + types.join(','));
      if (!types.includes('formula')) loi.push('Layout không nhận ra công thức (formula): ' + types.join(','));
      if (!types.includes('text') && !types.includes('handwriting')) loi.push('Layout không nhận ra đoạn chữ');
      // Regression check: no bloated container blob wraps >=2 sub-regions on composite page
      const bloated = lay.regions.some((o, oi) => {
        const oa = o.box.w * o.box.h;
        if (o.type === 'table' || o.type === 'figure' || oa < cv.width * cv.height * 0.22) return false;
        let wrapCnt = 0;
        lay.regions.forEach((inn, ii) => {
          if (ii === oi) return;
          const ix = Math.max(0, Math.min(o.box.x + o.box.w, inn.box.x + inn.box.w) - Math.max(o.box.x, inn.box.x));
          const iy = Math.max(0, Math.min(o.box.y + o.box.h, inn.box.y + inn.box.h) - Math.max(o.box.y, inn.box.y));
          if (ix * iy >= inn.box.w * inn.box.h * 0.65) wrapCnt++;
        });
        return wrapCnt >= 2;
      });
      if (bloated) loi.push('Phân vùng bố cục tạo khung phình chồng chéo lồng nhau');

      // Regression check: centered plain MCQ lines must NOT be misclassified as formula
      const mcqCv = doc.createElement('canvas'); mcqCv.width = 760; mcqCv.height = 180;
      const mctx = mcqCv.getContext('2d'); mctx.fillStyle = '#fff'; mctx.fillRect(0, 0, 760, 180);
      mctx.fillStyle = '#000'; mctx.font = '20px Arial, sans-serif';
      mctx.fillText('A. di len     B. di xuong     C. 90 cm/s     D. 120 cm/s', 90, 95);
      try {
        const mcqLay = await ocr2.layout(mcqCv);
        so.mcqTypes = mcqLay.regions.map(r => r.type);
        if (mcqLay.regions.some(r => r.type === 'formula')) {
          loi.push('Nhận nhầm đáp án trắc nghiệm thường thành Công thức: ' + so.mcqTypes.join(','));
        }
      } finally { mcqCv.width = mcqCv.height = 0; }

      // Test table extractor on cropped table canvas
      const tblReg = lay.regions.find(r => r.type === 'table');
      if (tblReg) {
        const tc = doc.createElement('canvas'); tc.width = tblReg.box.w; tc.height = tblReg.box.h;
        tc.getContext('2d').drawImage(cv, tblReg.box.x, tblReg.box.y, tblReg.box.w, tblReg.box.h, 0, 0, tc.width, tc.height);
        try {
          const tbRes = await ocr2.table(tc, { readCell: (_c, r, c) => tblData[r] && tblData[r][c] ? tblData[r][c] : '' });
          so.tableGrid = tbRes.rows + 'x' + tbRes.cols;
          if (tbRes.rows !== 3 || tbRes.cols !== 3) loi.push('Table sai kích thước lưới: ' + tbRes.rows + 'x' + tbRes.cols + ' (cần 3x3)');
          if (!tbRes.md.includes('| Chat | So mol | Khoi luong |')) loi.push('Markdown bảng không khớp');
        } finally { tc.width = tc.height = 0; }
      }

      // Test merged cell colspan table detection (top row spans 2 columns)
      const spanCv = doc.createElement('canvas'); spanCv.width = 360; spanCv.height = 120;
      const sctx = spanCv.getContext('2d'); sctx.fillStyle = '#fff'; sctx.fillRect(0, 0, 360, 120);
      sctx.strokeStyle = '#000'; sctx.lineWidth = 3;
      sctx.strokeRect(10, 10, 340, 100);
      sctx.beginPath(); sctx.moveTo(10, 60); sctx.lineTo(350, 60); sctx.stroke();
      sctx.beginPath(); sctx.moveTo(180, 60); sctx.lineTo(180, 110); sctx.stroke();
      try {
        const spanRes = await ocr2.table(spanCv, { readCell: (_c, r, c) => (r === 0 ? 'Header' : ('V' + c)) });
        const topCell = spanRes.cells && spanRes.cells.find(c => c.r === 0 && c.c === 0);
        if (!topCell || topCell.cs !== 2 || !spanRes.html.includes('colspan="2"')) {
          loi.push('Không phát hiện ô gộp colspan=2');
        }
        so.mergedTableHtml = spanRes.html.includes('colspan="2"');
      } finally { spanCv.width = spanCv.height = 0; }

      // Test LaTeX validator, Unicode converter, offline fallbackText normalization, and figure subtype detection
      const u1 = ocr2.latexToUnicode('H_2SO_4 + Fe^{3+} \\rightarrow Fe_2(SO_4)_3');
      so.chemUnicode = u1;
      if (u1 !== 'H₂SO₄ + Fe³⁺ → Fe₂(SO₄)₃') loi.push('Chuyển Unicode công thức Hóa sai: ' + u1);
      if (ocr2.mathValidate('\\frac{1}{2').valid !== false) loi.push('mathValidate bỏ sót thiếu ngoặc }');
      if (ocr2.mathValidate('\\left( x + 1 \\right)').valid !== true) loi.push('mathValidate báo sai biểu thức hợp lệ');
      const mOff = await ocr2.math(cv, { fallbackText: 'H2SO4 -> SO4\nH2O' });
      if (!mOff.validLatex || !mOff.latex.includes('\\frac{')) loi.push('Fallback chuẩn hóa phân số LaTeX sai: ' + mOff.latex);

      const chartCv = doc.createElement('canvas'); chartCv.width = 240; chartCv.height = 200;
      const cctx = chartCv.getContext('2d'); cctx.fillStyle = '#fff'; cctx.fillRect(0, 0, 240, 200);
      cctx.strokeStyle = '#000'; cctx.lineWidth = 3;
      cctx.beginPath(); cctx.moveTo(40, 20); cctx.lineTo(40, 170); cctx.lineTo(220, 170); cctx.stroke();
      try {
        const figRes = await ocr2.figure(chartCv);
        so.figureType = figRes.figureType;
        if (figRes.figureType !== 'chart') loi.push('readFigure không nhận ra trục đồ thị (chart): ' + figRes.figureType);
      } finally { chartCv.width = chartCv.height = 0; }

      // Test Super OCR end-to-end router (mock askVision / Tesseract / local-ocr so 0 network)
      const origTess = win.Tesseract;
      const origFetchLo2 = win.fetch;
      win.fetch = async (url, init) => {
        if (String(url).includes('/api/local-ocr')) {
          return new Response(JSON.stringify({
            text: 'Bài 1: Khảo sát phản ứng',
            lines: [{ text: 'Bài 1: Khảo sát phản ứng', conf: 0.9, box: { x: 10, y: 10, w: 200, h: 30 }, via: 'mock-printed' }],
            modelUsed: 'mock-dzngo',
            elapsedMs: 5
          }), { status: 200, headers: { 'Content-Type': 'application/json' } });
        }
        return origFetchLo2(url, init);
      };
      win.Tesseract = {
        async createWorker() {
          return {
            async setParameters() {},
            async recognize() { return { data: { text: 'Bai 1: Khao sat phan ung', confidence: 90, lines: [] } }; },
            async terminate() {}
          };
        }
      };
      try {
        const sRes = await ocr2.run(cv, {
          mode: 'super',
          fallbackTier: 'fast',
          combineDistilled: true,
          pre: { trim: false, deskew: false, autoRotate: false },
          confirm: async () => true,
          askVision: async () => '\\frac{H_2SO_4 + 2NaOH}{Na_2SO_4 + 2H_2O}'
        });
        so.superBlocks = sRes.blocks.length;
        if (!sRes.blocks.some(b => b.type === 'table') || !sRes.blocks.some(b => b.type === 'figure') || !sRes.blocks.some(b => b.type === 'formula')) {
          loi.push('Siêu OCR thiếu block chuyên biệt trong kết quả');
        }
        if (!sRes.md.includes('$$\\frac{H_2SO_4')) loi.push('Markdown tổng hợp thiếu khối $$LaTeX$$');
      } finally { win.Tesseract = origTess; win.fetch = origFetchLo2; }
    } catch (e) {
      loi.push('Ngoại lệ: ' + ((e && e.message) || e));
    } finally { cv.width = cv.height = 0; }
    return { ten: 'v3-lo2-layout-table-math', dat: loi.length === 0, loi, so };
  }

  async function testLo3HybridLangExport() {
    const loi = [], so = {};
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (!ocr2 || !ocr2.lang || !ocr2.export || !ocr2.hybrid) {
      return { ten: 'v3-lo3-hybrid-lang-export', dat: false, loi: ['Thiếu API Lô 3 (lang/export/hybrid)'], so };
    }
    const origTess = win.Tesseract;
    const cv = doc.createElement('canvas'); cv.width = 400; cv.height = 140;
    const cx = cv.getContext('2d'); cx.fillStyle = '#fff'; cx.fillRect(0, 0, 400, 140);
    cx.fillStyle = '#000'; cx.font = '24px Arial'; cx.fillText('Thế nhưng họ vẫn giữ', 20, 60);

    try {
      // 1) Language detector + fix preservation
      const lVi = ocr2.lang.detectLineLang('Thế nhưng những người đã bỏ công');
      const lEn = ocr2.lang.detectLineLang('The teacher writes the equation');
      const lDe = ocr2.lang.detectLineLang('Die Straße und das Buch');
      so.langs = [lVi.lang, lEn.lang, lDe.lang];
      if (lVi.lang !== 'vi' || lEn.lang !== 'eng' || lDe.lang !== 'deu') {
        loi.push('Phát hiện ngôn ngữ sai: ' + so.langs.join(','));
      }

      // 2) Hybrid mode confirmation & gating
      win.Tesseract = {
        async createWorker() {
          return {
            async setParameters() {},
            async recognize() {
              return {
                data: {
                  text: 'Thế nhưng\nhọ vẫm giữ', confidence: 55,
                  lines: [
                    { text: 'Thế nhưng', confidence: 92, bbox: { x0: 10, y0: 10, x1: 200, y1: 40 } },
                    { text: 'họ vẫm giữ', confidence: 48, bbox: { x0: 10, y0: 50, x1: 220, y1: 80 } }
                  ]
                }
              };
            },
            async terminate() {}
          };
        }
      };

      let confirmedMsg = '', sentBlobsCount = 0;
      const hRes = await ocr2.run(cv, {
        tier: 'hybrid',
        machineTier: 'fast',
        confirm: async msg => { confirmedMsg = msg; return true; },
        askVision: async blobs => { sentBlobsCount += blobs.length; return '1. họ vẫn giữ'; }
      });
      so.hybridConfirm = confirmedMsg;
      so.hybridSentBlobs = sentBlobsCount;
      so.hybridText = hRes.text;
      if (sentBlobsCount !== 1) loi.push('Hybrid phải chỉ gửi 1 dòng nghi ngờ, đã gửi: ' + sentBlobsCount);
      if (!hRes.text.includes('họ vẫn giữ')) loi.push('Hybrid không ghép kết quả AI đúng dòng: ' + hRes.text);

      // 3) Export checks (.md, .csv, .txt, napDe, .docx with merged cell gridSpan/vMerge)
      const sampleBlocks = [
        { type: 'text', order: 1, box: { x: 0, y: 0, w: 100, h: 30 }, text: 'Câu 1: Viết phương trình.' },
        { type: 'formula', order: 2, box: { x: 0, y: 40, w: 100, h: 30 }, latex: 'H_2SO_4', unicode: 'H₂SO₄' },
        { type: 'table', order: 3, box: { x: 0, y: 80, w: 200, h: 60 }, rows: 2, cols: 2, cells: [{ r: 0, c: 0, rs: 1, cs: 2, text: 'Header' }, { r: 1, c: 0, rs: 1, cs: 1, text: '1' }, { r: 1, c: 1, rs: 1, cs: 1, text: '2' }], md: '| Header | |\n| --- | --- |\n| 1 | 2 |' }
      ];
      const nap = ocr2.export.toNapDe(sampleBlocks);
      if (!nap.includes('H₂SO₄') || !nap.includes('1 | 2')) loi.push('toNapDe thiếu nội dung Unicode/bảng');
      if (win.TL && typeof win.TL.lib === 'function') {
        const docxBlob = await ocr2.export.toDocx(sampleBlocks);
        so.docxSize = docxBlob.size;
        if (!docxBlob || docxBlob.size < 400) loi.push('toDocx tạo file bất thường: ' + (docxBlob && docxBlob.size));
        const Z = await win.TL.lib('jszip');
        const zip = await Z.loadAsync(docxBlob);
        const docXml = await zip.file('word/document.xml').async('string');
        if (!docXml.includes('<w:gridSpan w:val="2"/>')) loi.push('DOCX thiếu thẻ w:gridSpan cho ô gộp');
      }
    } catch (e) {
      loi.push('Ngoại lệ: ' + ((e && e.message) || e));
    } finally {
      win.Tesseract = origTess;
      cv.width = cv.height = 0;
    }
    return { ten: 'v3-lo3-hybrid-lang-export', dat: loi.length === 0, loi, so };
  }

  win.__OCR3_TESTS = {
    testLo1BenchAndDecoder,
    testLo2LayoutTableMathSuper,
    testLo3HybridLangExport,
    async runAll() {
      const r1 = await testLo1BenchAndDecoder();
      const r2 = await testLo2LayoutTableMathSuper();
      const r3 = await testLo3HybridLangExport();
      const v2 = win.__OCR2_TESTS && typeof win.__OCR2_TESTS.runAll === 'function' ? await win.__OCR2_TESTS.runAll() : [];
      return [r1, r2, r3].concat(v2);
    }
  };
})();
