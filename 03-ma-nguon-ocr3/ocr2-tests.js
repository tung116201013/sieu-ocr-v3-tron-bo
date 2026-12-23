/* ===== Bộ THỬ nguyên văn cho LÔ OCR v2 (chạy offline trong Chromium không mạng) ===== */
(function () {
  'use strict';
  const win = window, doc = document;

  async function testPre() {
    const loi = [], so = {};
    if (!win.LIBX || !win.LIBX.ocr2 || typeof win.LIBX.ocr2.pre !== 'function') {
      return { ten: 'ocr-pre', dat: false, loi: ['Thiếu LIBX.ocr2.pre'], so };
    }
    const pre = win.LIBX.ocr2.pre;
    const free = win.LIBX.ocr2._freeCanvas || (c => { if (c) { c.width = c.height = 0; } });

    // Theo dõi mọi canvas tạm tạo ra để chắc chắn đã giải phóng
    const origCreate = doc.createElement.bind(doc);
    const created = [];
    doc.createElement = function (tag) {
      const el = origCreate(tag);
      if (String(tag).toLowerCase() === 'canvas') created.push(el);
      return el;
    };

    let res1 = null, res2 = null, cvSkew = null, cv180 = null;
    try {
      // 1) Ảnh nghiêng +5°, tối một nửa, kích thước nhỏ (< 1000 px)
      cvSkew = origCreate('canvas');
      cvSkew.width = 900; cvSkew.height = 320;
      const ctx = cvSkew.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, 900, 320);
      ctx.save();
      ctx.translate(450, 160);
      ctx.rotate((5 * Math.PI) / 180);
      ctx.fillStyle = '#000000';
      ctx.font = 'bold 34px Arial, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Xin chao Viet Nam - De kiem tra doc hieu 2025', 0, -45);
      ctx.fillText('Kiem tra OCR tieng Viet co dau va can sang', 0, 10);
      ctx.fillText('Dong chu thu ba keo dai qua vung bong toi', 0, 65);
      ctx.restore();
      // Phủ bóng tối nửa phải
      ctx.fillStyle = 'rgba(0,0,0,0.68)';
      ctx.fillRect(450, 0, 450, 320);

      created.length = 0;
      res1 = await pre(cvSkew, { mode: 'fast', autoRotate: false });
      so.skew = res1.skew;
      so.upscaledW = res1.info.width;
      so.steps = res1.steps.slice();
      if (Math.abs(res1.skew - 5) > 1.5) loi.push('Skew sai: ' + res1.skew + ' (kỳ vọng ~5 ± 1.5)');
      if (res1.info.width <= 900) loi.push('Chưa phóng ảnh nhỏ ×2: width=' + res1.info.width);
      // Kiểm vùng nền nửa phải đã được cân bằng sáng (trắng > 200)
      const pxSample = res1.canvas.getContext('2d').getImageData(Math.floor(res1.canvas.width * 0.9), 10, 1, 1).data[0];
      so.darkHalfPaper = pxSample;
      if (pxSample < 200) loi.push('Nửa tối chưa cân bằng sáng: ' + pxSample);
      const leaked1 = created.filter(c => c !== res1.canvas && (c.width > 0 || c.height > 0)).length;
      if (leaked1 > 0) loi.push('Còn ' + leaked1 + ' canvas tạm chưa giải phóng ở ca 1');

      // 2) Ảnh xoay 180° + chế độ standard không nhị phân
      cv180 = origCreate('canvas');
      cv180.width = 720; cv180.height = 240;
      const c2 = cv180.getContext('2d');
      c2.fillStyle = '#ffffff';
      c2.fillRect(0, 0, 720, 240);
      c2.save();
      c2.translate(360, 120);
      c2.rotate(Math.PI);
      c2.fillStyle = '#000000';
      c2.font = 'bold 36px Arial, sans-serif';
      c2.textAlign = 'center';
      c2.fillText('De kiem tra Tieng Viet 123', 0, -25);
      c2.fillText('Bai hoc lich su van hoa', 0, 35);
      c2.restore();

      created.length = 0;
      res2 = await pre(cv180, { mode: 'standard', deskew: false });
      so.autoRotation = res2.info.autoRotation;
      if (res2.info.autoRotation !== 180) loi.push('Không phát hiện xoay 180° (được ' + res2.info.autoRotation + ')');
      if (res2.info.binarized !== false) loi.push('Chế độ standard không được nhị phân');
      const leaked2 = created.filter(c => c !== res2.canvas && (c.width > 0 || c.height > 0)).length;
      if (leaked2 > 0) loi.push('Còn ' + leaked2 + ' canvas tạm chưa giải phóng ở ca 2');
    } catch (e) {
      loi.push('Ngoại lệ: ' + (e && e.message || e));
    } finally {
      doc.createElement = origCreate;
      free(res1 && res1.canvas);
      free(res2 && res2.canvas);
      free(cvSkew);
      free(cv180);
    }
    return { ten: 'ocr-pre', dat: loi.length === 0, loi, so };
  }

  async function testEng() {
    const loi = [], so = {};
    if (!win.LIBX || !win.LIBX.ocr2 || typeof win.LIBX.ocr2.run !== 'function') {
      return { ten: 'ocr-eng', dat: false, loi: ['Thiếu LIBX.ocr2.run'], so };
    }
    const ocr2 = win.LIBX.ocr2;
    const origFetch = win.fetch;
    const origOrt = win.ort;
    const origTess = win.Tesseract;
    const base = '/__test_ocr/vietocr/';
    const metaJson = JSON.stringify({
      image_height: 32, image_min_width: 32, image_max_width: 512,
      max_seq_length: 128, sos: 1, eos: 2, offset: 4,
      vocab: "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
    });

    const cv = doc.createElement('canvas');
    cv.width = 320; cv.height = 100;
    const cx = cv.getContext('2d');
    cx.fillStyle = '#fff'; cx.fillRect(0, 0, 320, 100);
    cx.fillStyle = '#000'; cx.font = 'bold 28px Arial'; cx.fillText('Chữ Việt', 20, 60);

    try {
      await ocr2.clearModelCache();
      // Đưa 4 tệp giả đã "cache" cho ca 1 để tránh gọi mạng thật
      const cache = await caches.open('dobai-ocr2-v1');
      await cache.put(base + 'vietocr.json', new Response(metaJson));
      await cache.put(base + 'det.onnx', new Response(new Uint8Array([1, 2, 3, 4])));
      await cache.put(base + 'vietocr_decoder.onnx', new Response(new Uint8Array([5, 6, 7, 8])));
      await cache.put(base + 'vietocr_encoder.onnx', new Response(new Uint8Array([9, 10, 11, 12])));

      class FakeTensor {
        constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
        dispose() {}
      }
      const metaObj = JSON.parse(metaJson);
      const wantStr = 'Chữ Việt';
      const seqIds = Array.from(wantStr).map(ch => metaObj.vocab.indexOf(ch) + metaObj.offset).concat([metaObj.eos]);
      let stepIdx = 0;
      let forceOom = false;
      let slowDelay = 0;

      win.ort = {
        env: { wasm: {} },
        Tensor: FakeTensor,
        InferenceSession: {
          async create(buf) {
            if (forceOom) throw new Error('RuntimeError: memory access out of bounds');
            const tag = buf[0];
            if (tag === 1) {
              return {
                outputNames: ['out'],
                async run(feeds) {
                  const [, , ph, pw] = feeds.x.dims;
                  const map = new Float32Array(pw * ph);
                  for (let y = 12; y < 38 && y < ph; y++) {
                    for (let x = 16; x < 180 && x < pw; x++) map[y * pw + x] = 0.92;
                  }
                  return { out: new FakeTensor('float32', map, [1, 1, ph, pw]) };
                },
                async release() {}
              };
            }
            if (tag === 9) {
              return {
                outputNames: ['hidden', 'encoder_outputs'],
                async run() {
                  stepIdx = 0;
                  return {
                    hidden: new FakeTensor('float32', new Float32Array(256), [1, 256]),
                    encoder_outputs: new FakeTensor('float32', new Float32Array(512), [1, 1, 512])
                  };
                },
                async release() {}
              };
            }
            return {
              outputNames: ['log_probs', 'new_hidden'],
              async run() {
                if (slowDelay) await new Promise(r => setTimeout(r, slowDelay));
                const lp = new Float32Array(233).fill(-10);
                const tokId = seqIds[Math.min(stepIdx++, seqIds.length - 1)];
                lp[tokId] = -0.05;
                return {
                  log_probs: new FakeTensor('float32', lp, [1, 233]),
                  new_hidden: new FakeTensor('float32', new Float32Array(256), [1, 256])
                };
              },
              async release() {}
            };
          }
        }
      };

      // Ca 1: giải mã ORT ra đúng chuỗi
      const r1 = await ocr2.run(cv, { tier: 'standard', modelBase: base, pre: { autoRotate: false, deskew: false, trim: false } });
      so.decoded = r1.text;
      so.conf = r1.lines[0] ? Number(r1.lines[0].conf.toFixed(3)) : 0;
      if (r1.text !== wantStr) loi.push('Giải mã sai: "' + r1.text + '" !== "' + wantStr + '"');

      // Ca 2: hủy giữa chừng qua AbortSignal
      const ctl = new AbortController();
      slowDelay = 40;
      setTimeout(() => ctl.abort(), 30);
      let abortedOk = false;
      try {
        await ocr2.run(cv, { tier: 'standard', modelBase: base, signal: ctl.signal, pre: { autoRotate: false, deskew: false, trim: false } });
      } catch (e) {
        abortedOk = !!(e && e.aborted);
      }
      slowDelay = 0;
      if (!abortedOk) loi.push('Hủy AbortSignal không ném lỗi hủy đúng');

      // Ca 3: hết bộ nhớ -> tự hạ xuống mức Nhanh
      await ocr2.releaseSessions();
      forceOom = true;
      win.Tesseract = {
        async createWorker() {
          return {
            async setParameters() {},
            async recognize() { return { data: { text: 'Du phong Nhanh OK', confidence: 82, lines: [{ text: 'Du phong Nhanh OK', confidence: 82, bbox: { x0: 0, y0: 0, x1: 100, y1: 20 } }] } }; },
            async terminate() {}
          };
        }
      };
      const rOom = await ocr2.run(cv, { tier: 'standard', modelBase: base, pre: { autoRotate: false, deskew: false, trim: false } });
      so.oomFallback = rOom.tier;
      if (rOom.tier !== 'fast' || rOom.text !== 'Du phong Nhanh OK') {
        loi.push('Không tự hạ xuống mức Nhanh khi OOM: tier=' + rOom.tier);
      }
      forceOom = false;

      // Ca 4: ghép 4 mảnh encoder + SHA sai -> mã lỗi ocr2-model
      await ocr2.clearModelCache();
      const cache2 = await caches.open('dobai-ocr2-v1');
      await cache2.put(base + 'vietocr.json', new Response(metaJson));
      await cache2.put(base + 'det.onnx', new Response(new Uint8Array([1, 2, 3, 4])));
      await cache2.put(base + 'vietocr_decoder.onnx', new Response(new Uint8Array([5, 6, 7, 8])));
      const fetchedParts = [];
      win.fetch = async url => {
        fetchedParts.push(String(url));
        return new Response(new Uint8Array([9, 8, 7, 6]), { status: 200 });
      };
      let shaErrCode = '';
      try {
        await ocr2.run(cv, { tier: 'standard', modelBase: base });
      } catch (e) {
        shaErrCode = e && e.code;
      }
      so.fetchedParts = fetchedParts.length;
      if (fetchedParts.length !== 4 || shaErrCode !== 'ocr2-model') {
        loi.push('Ghép 4 mảnh / SHA sai trả code="' + shaErrCode + '", parts=' + fetchedParts.length);
      }

      // Ca 5: AI thiếu askVision hoặc confirm() trả false -> không được gọi askVision
      let noVisCode = '';
      try { await ocr2.run(cv, { tier: 'ai' }); } catch (e) { noVisCode = e && e.code; }
      if (noVisCode !== 'invalid') loi.push('AI thiếu askVision phải báo invalid, nhận: ' + noVisCode);
      let visionCalled = false;
      try {
        await ocr2.run(cv, {
          tier: 'ai',
          confirm: async () => false,
          askVision: async () => { visionCalled = true; return 'x'; }
        });
      } catch (e) {}
      if (visionCalled) loi.push('AI vẫn gọi askVision dù confirm trả false');
    } catch (e) {
      loi.push('Ngoại lệ: ' + (e && e.message || e));
    } finally {
      win.fetch = origFetch;
      win.ort = origOrt;
      win.Tesseract = origTess;
      cv.width = cv.height = 0;
      await ocr2.clearModelCache().catch(() => {});
    }
    return { ten: 'ocr-eng', dat: loi.length === 0, loi, so };
  }

  async function testPost(syllablesOpt) {
    const loi = [], so = { suaDung: 0, suaNham: 0, tong: 34 };
    if (!win.LIBX || !win.LIBX.ocr2 || typeof win.LIBX.ocr2.fix !== 'function') {
      return { ten: 'ocr-post', dat: false, loi: ['Thiếu LIBX.ocr2.fix'], so };
    }
    // Từ điển mẫu tối thiểu (khớp cả khi nạp đủ 8875 âm tiết)
    const miniDict = syllablesOpt || [
      'thành', 'chương', 'phương', 'truyền', 'chuyển', 'nguyên', 'tuyệt',
      'thường', 'đường', 'trường', 'tưởng', 'những', 'hoành', 'chính', 'chất',
      'họ', 'học', 'họp', 'tiếng', 'việt'
    ];
    const fix = win.LIBX.ocr2.fix;

    const shouldFix = [
      ['thàuh', 'thành'],
      ['chươmg', 'chương'],
      ['phươmg', 'phương'],
      ['truyềr', 'truyền'],
      ['chuyểr', 'chuyển'],
      ['nguyêr', 'nguyên'],
      ['tuyệr', 'tuyệt'],
      ['thườmg', 'thường'],
      ['đườmg', 'đường'],
      ['trườmg', 'trường'],
      ['tưởmg', 'tưởng'],
      ['nhữnq', 'những'],
      ['hoàuh', 'hoành'],
      ['chínhq', 'chính'],
      ['2O25', '2025'],
      ['1l5', '115'],
      ['2O/1I/2O25', '20/11/2025']
    ];

    const mustNotTouch = [
      { txt: 'hello' },
      { txt: 'teacher' },
      { txt: 'cat' },
      { txt: 'hat' },
      { txt: 'hot' },
      { txt: 'not' },
      { txt: 'pen' },
      { txt: 'test' },
      { txt: 'unit' },
      { txt: 'trường' },
      { txt: 'học' },
      { txt: 'https://dobai.vn/test' },
      { txt: 'gv@truong.edu.vn' },
      { txt: 'I.1' },
      { txt: 'A12B' },
      { txt: 'họç' },
      { txt: 'trườmg', lines: [{ text: 'trườmg', conf: 0.92 }] }
    ];

    try {
      for (const [inp, want] of shouldFix) {
        const r = await fix(inp, { syllables: miniDict, autoApply: true });
        if (r.text === want && r.changes.length === 1) so.suaDung++;
        else loi.push('Bỏ sót/sửa sai "' + inp + '" -> "' + r.text + '" (muốn "' + want + '")');
      }
      for (const item of mustNotTouch) {
        const r = await fix(item.txt, { syllables: miniDict, lines: item.lines, autoApply: true });
        if (r.text !== item.txt || r.changes.length > 0) {
          so.suaNham++;
          loi.push('Sửa nhầm "' + item.txt + '" -> "' + r.text + '"');
        }
      }
    } catch (e) {
      loi.push('Ngoại lệ: ' + (e && e.message || e));
    }
    return { ten: 'ocr-post', dat: loi.length === 0 && so.suaDung === 17 && so.suaNham === 0, loi, so };
  }

  async function testUi() {
    const loi = [], so = {};
    if (!win.TL || !win.LIBX || !win.LIBX.ocr2 || typeof win.LIBX.ocr2.cer !== 'function') {
      return { ten: 'ocr-ui', dat: false, loi: ['Thiếu TL hoặc LIBX.ocr2.cer'], so };
    }
    const origTess = win.Tesseract;
    try {
      // Kiểm CER chuẩn hóa NFC và gộp khoảng trắng
      const c1 = win.LIBX.ocr2.cer('Xin   chào\nViệt', 'Xin chào Vi\u0065\u0323\u0302t');
      so.cerNfc = c1;
      if (c1 !== 0) loi.push('CER không chuẩn hóa NFC/khoảng trắng: ' + c1);
      const c2 = win.LIBX.ocr2.cer('abcd', 'abce');
      if (Math.abs(c2 - 0.25) > 1e-6) loi.push('CER sai: ' + c2);

      // Mở khung Công cụ -> anh-pdf-sang-chu
      win.TL.open('anh-pdf-sang-chu');
      await new Promise(r => setTimeout(r, 80));

      const cards = doc.querySelectorAll('[data-o2-card]');
      so.cardCount = cards.length;
      if (cards.length !== 1) loi.push('Số thẻ o2-card = ' + cards.length + ' (phải bằng 1)');

      const sh = doc.querySelector('#tl-ov .tl-sh');
      if (sh) {
        so.scrollW = sh.scrollWidth;
        so.innerW = win.innerWidth;
        if (sh.scrollWidth > win.innerWidth + 1) loi.push('Tràn ngang ở ' + win.innerWidth + 'px: scrollWidth=' + sh.scrollWidth);
      }
      if (doc.documentElement.scrollWidth > win.innerWidth + 1) {
        loi.push('Trang bị tràn ngang: ' + doc.documentElement.scrollWidth + ' > ' + win.innerWidth);
      }

      // Kiểm bấm nút trong thẻ không bị stopPropagation & không nhân đôi thẻ
      let docSawClick = false;
      const onDocClick = () => { docSawClick = true; };
      doc.addEventListener('click', onDocClick);
      const benchTog = doc.querySelector('[data-o2-togbench]');
      if (benchTog) benchTog.click();
      await new Promise(r => setTimeout(r, 40));
      doc.removeEventListener('click', onDocClick);
      if (!docSawClick) loi.push('Click trong o2-card bị chặn lan truyền (stopPropagation)');

      // Chiều cao nút >= 40 px
      const btns = Array.from(doc.querySelectorAll('[data-o2-card] button')).filter(b => b.offsetHeight > 0);
      const smallBtns = btns.filter(b => b.getBoundingClientRect().height < 40).length;
      so.checkedBtns = btns.length;
      if (smallBtns > 0) loi.push('Có ' + smallBtns + ' nút cao dưới 40px');

      // Kiểm tra "Đo OCR" UI khớp CER tính tay
      const cv = doc.createElement('canvas'); cv.width = 240; cv.height = 80;
      const cx = cv.getContext('2d'); cx.fillStyle = '#fff'; cx.fillRect(0, 0, 240, 80); cx.fillStyle = '#000'; cx.fillText('Xin chao', 20, 40);
      const blob = await new Promise(ok => cv.toBlob(ok, 'image/png'));
      const testFile = new File([blob], 'mau.png', { type: 'image/png' });
      cv.width = cv.height = 0;

      // Đưa ảnh vào input #tl-filein
      const fi = doc.getElementById('tl-filein');
      if (fi) {
        const dt = new DataTransfer();
        dt.items.add(testFile);
        fi.files = dt.files;
        fi.dispatchEvent(new Event('change', { bubbles: true }));
        await new Promise(r => setTimeout(r, 80));
      }
      if (doc.querySelectorAll('[data-o2-card]').length !== 1) {
        loi.push('Thẻ o2-card bị nhân đôi sau khi nạp tệp');
      }

      const refTa = doc.querySelector('[data-o2-ref]');
      const runBenchBtn = doc.querySelector('[data-o2-runbench]');
      if (refTa && runBenchBtn) {
        refTa.value = 'Xin chao';
        win.Tesseract = {
          async createWorker() {
            return {
              async setParameters() {},
              async recognize() { return { data: { text: 'Xin chao', confidence: 95, lines: [] } }; },
              async terminate() {}
            };
          }
        };
        runBenchBtn.click();
        await new Promise(r => setTimeout(r, 150));
        const bres = doc.querySelector('[data-o2-bres]');
        so.benchHtml = bres ? bres.textContent : '';
        if (!bres || !/CER:\s*0\.00%/.test(bres.textContent || '')) {
          loi.push('Đo OCR không khớp CER 0.00%: ' + (bres && bres.textContent));
        }
      }
    } catch (e) {
      loi.push('Ngoại lệ: ' + (e && e.message || e));
    } finally {
      win.Tesseract = origTess;
      try { win.TL.close(); } catch (e) {}
    }
    return { ten: 'ocr-ui', dat: loi.length === 0, loi, so };
  }

  win.__OCR2_TESTS = {
    testPre,
    testEng,
    testPost,
    testUi,
    async runAll(syllablesOpt) {
      const r1 = await testPre();
      const r2 = await testEng();
      const r3 = await testPost(syllablesOpt);
      const r4 = await testUi();
      return [r1, r2, r3, r4];
    }
  };
})();
