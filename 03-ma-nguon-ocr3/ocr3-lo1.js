/* ===== DOBAl OCR v3 — LÔ 1: ocr-bench + ocr-eng v3 (Beam/Adaptive/Rot) + ocr-post v3 (Context/EN/Personal) + ocr-ui v3 (Quick Review) ===== */
(function () {
  'use strict';
  const win = window, doc = document;
  const $ = id => doc.getElementById(id);
  const ORT_VER = '1.20.1';
  const ORT_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + ORT_VER + '/dist/ort.min.js';
  const ORT_WASM_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + ORT_VER + '/dist/';
  const CACHE_NAME = 'dobai-ocr2-v1';
  const DEF_MODEL_BASE = '/ocr/vietocr/';
  const MAX_CANVAS_PX = 12000000;
  const DEF_DICT_URL = '/ocr/am_tiet_vi.txt';
  const DEF_DISTILLED_URL = '/ocr3/vi-distilled.json';
  const VISION_PROMPT = 'Hãy chép nguyên văn từng dòng chữ trong ảnh (giữ nguyên dấu tiếng Việt, chính tả, ký hiệu toán học và xuống dòng). Nếu ảnh có 2 cột, đọc hết cột trái từ trên xuống dưới rồi mới sang cột phải. Chỗ nào thật sự không đọc được thì ghi [?]. Không tự đoán thêm từ, không bình luận hay giải thích.';

  const SHA256 = {
    'vietocr.json': '518345b7672fd36e534fb8ffcf6f6599c687793541259170834789fe2f7dd6e6',
    'det.onnx': '090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f',
    'vietocr_decoder.onnx': '73b92cd370563952b345703ecdce84d8374a9f0a7018afee062170efe04f21f5',
    'vietocr_encoder.onnx': '7375c11ad23d52547a344ec5f53adf89db8302f035ceb3f1e67cff2c04069ae7'
  };
  const ENC_PARTS = ['vietocr_encoder.onnx.part00', 'vietocr_encoder.onnx.part01', 'vietocr_encoder.onnx.part02', 'vietocr_encoder.onnx.part03'];

  const say = m => { try { if (typeof toast === 'function') toast(m); } catch (e) {} };
  const E = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const yieldTick = () => new Promise(r => setTimeout(r, 0));

  function mkErr(code, detail) {
    try {
      if (win.TL && typeof win.TL.mkErr === 'function') return win.TL.mkErr(code, detail);
      if (win.LIBX && win.LIBX._ && typeof win.LIBX._.mkErr === 'function') return win.LIBX._.mkErr(code, detail);
    } catch (e) {}
    const e = new Error(detail ? String(detail) : ('Lỗi OCR (' + code + ')'));
    e.code = code;
    return e;
  }

  function checkAbort(signal) {
    if (signal && signal.aborted) { const e = mkErr('invalid', 'Đã hủy xử lý.'); e.aborted = true; throw e; }
  }
  function freeCanvas(cv) { if (cv) try { cv.width = 0; cv.height = 0; } catch (e) {} }
  function isOomErr(e) {
    if (!e || e.aborted) return false;
    if (e instanceof RangeError || e.code === 'too-large-for-device') return true;
    return /out of memory|oom|cannot enlarge memory|wasm memory|allocat|memory access out of bounds/i.test(String((e && e.message) || e || ''));
  }

  /* ================= 1A. THƯỚC ĐO (ocr-bench) ================= */
  const normText = s => String(s == null ? '' : s).normalize('NFC').replace(/\s+/g, ' ').trim();
  const stripViDau = s => String(s == null ? '' : s).normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd').replace(/Đ/g, 'D').normalize('NFC');

  function editDist(seqA, seqB) {
    const m = seqA.length, n = seqB.length;
    if (!m) return n; if (!n) return m;
    let prev = new Int32Array(n + 1), curr = new Int32Array(n + 1);
    for (let j = 0; j <= n; j++) prev[j] = j;
    for (let i = 1; i <= m; i++) {
      curr[0] = i; const ai = seqA[i - 1];
      for (let j = 1; j <= n; j++) {
        const cost = ai === seqB[j - 1] ? 0 : 1, del = prev[j] + 1, ins = curr[j - 1] + 1, sub = prev[j - 1] + cost;
        curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
      }
      const tmp = prev; prev = curr; curr = tmp;
    }
    return prev[n];
  }

  function cer(hyp, ref) {
    const a = Array.from(normText(hyp)), b = Array.from(normText(ref));
    return !b.length ? (a.length ? 1 : 0) : editDist(a, b) / b.length;
  }

  function wer(hyp, ref) {
    const na = normText(hyp), nb = normText(ref), a = na ? na.split(' ') : [], b = nb ? nb.split(' ') : [];
    return !b.length ? (a.length ? 1 : 0) : editDist(a, b) / b.length;
  }

  function dauErr(hyp, ref) {
    const a = Array.from(normText(hyp)), b = Array.from(normText(ref));
    if (!b.length) return 0;
    const baseA = a.map(stripViDau), baseB = b.map(stripViDau);
    const m = baseA.length, n = baseB.length;
    const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
    for (let i = 0; i <= m; i++) dp[i][0] = i;
    for (let j = 0; j <= n; j++) dp[0][j] = j;
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        const c = baseA[i - 1] === baseB[j - 1] ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + c);
      }
    }
    let i = m, j = n, dauMismatch = 0;
    while (i > 0 && j > 0) {
      if (baseA[i - 1] === baseB[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
        if (a[i - 1] !== b[j - 1]) dauMismatch++;
        i--; j--;
      } else if (dp[i][j] === dp[i - 1][j - 1] + 1) { i--; j--; }
      else if (dp[i][j] === dp[i - 1][j] + 1) i--;
      else j--;
    }
    return dauMismatch / b.length;
  }

  async function metaGet(key, defVal) {
    try {
      if (win.LIBX && win.LIBX._ && typeof win.LIBX._.metaGet === 'function') return await win.LIBX._.metaGet(key, defVal);
    } catch (e) {}
    return defVal;
  }
  async function metaSet(key, val) {
    try {
      if (win.LIBX && win.LIBX._ && typeof win.LIBX._.metaSet === 'function') return await win.LIBX._.metaSet(key, val);
    } catch (e) {}
    return false;
  }

  const BENCH_META_KEY = 'ocr3_bench_samples';
  async function getSamples() {
    const saved = await metaGet(BENCH_META_KEY, []);
    return Array.isArray(saved) ? saved : [];
  }
  async function addSample(sample) {
    if (!sample || !sample.text) throw mkErr('invalid', 'Mẫu đo cần có văn bản đáp án.');
    const list = await getSamples();
    const item = {
      id: sample.id || ('smp_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6)),
      file: sample.file || 'user-sample.png',
      dataUrl: sample.dataUrl || null,
      text: String(sample.text),
      type: sample.type || 'text',
      expectedRegions: sample.expectedRegions || null,
      expectedTable: sample.expectedTable || null,
      expectedLatex: sample.expectedLatex || null,
      createdAt: Date.now()
    };
    const next = list.filter(x => x.id !== item.id);
    next.push(item);
    await metaSet(BENCH_META_KEY, next);
    return item;
  }
  async function removeSample(id) {
    const list = await getSamples();
    const next = list.filter(x => x.id !== id);
    await metaSet(BENCH_META_KEY, next);
    return next;
  }
  async function clearSamples() {
    await metaSet(BENCH_META_KEY, []);
    return [];
  }

  async function resolveSampleSource(sample) {
    if (sample.source) return sample.source;
    if (sample.canvas) return sample.canvas;
    const url = sample.dataUrl || sample.url || (sample.file && (/^(https?:|data:|blob:|\/)/.test(sample.file) ? sample.file : '/assets/aistudio/' + sample.file));
    if (!url) throw mkErr('empty', 'Mẫu thiếu nguồn ảnh.');
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise((ok, no) => {
      img.onload = ok;
      img.onerror = () => no(mkErr('network', 'Không tải được ảnh mẫu: ' + url));
      img.src = url;
    });
    return img;
  }

  async function runBench(opts) {
    opts = opts || {};
    const tiers = Array.isArray(opts.tiers) && opts.tiers.length ? opts.tiers : ['fast', 'standard'];
    const customSet = Array.isArray(opts.set) ? opts.set : await getSamples();
    if (!customSet.length) throw mkErr('empty', 'Bộ mẫu đo đang trống.');
    const onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {};
    const signal = opts.signal;
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (!ocr2 || typeof ocr2.run !== 'function') throw mkErr('invalid', 'Thiếu LIBX.ocr2.run');

    const perTier = {};
    const perSample = [];
    const totalJobs = tiers.length * customSet.length;
    let done = 0;

    for (const tier of tiers) {
      let sumCer = 0, sumWer = 0, sumDau = 0, sumMs = 0, count = 0;
      let tblOk = 0, tblTotal = 0, sumCellCer = 0, ltxOk = 0, ltxTotal = 0, regOk = 0, regTotal = 0, aiCalls = 0;

      for (const smp of customSet) {
        checkAbort(signal);
        done++;
        onProg(Math.round((done / Math.max(1, totalJobs)) * 100), 'Đo ' + tier + ': ' + (smp.file || smp.id || done));
        const t0 = performance.now();
        let hypText = '', runRes = null, errMsg = null;
        try {
          const src = await resolveSampleSource(smp);
          const runOpts = Object.assign({}, opts.runOpts || {}, {
            signal,
            askVision: opts.askVision || (ocr2.cfg && ocr2.cfg.askVision),
            confirm: opts.confirm || (async () => true)
          });
          if (tier === 'super') runOpts.mode = 'super';
          else runOpts.tier = tier;
          if (smp.pre) runOpts.pre = smp.pre;
          runRes = await ocr2.run(src, runOpts);
          hypText = runRes.text || '';
          if (opts.applyFix && typeof ocr2.fix === 'function' && hypText) {
            const fx = await ocr2.fix(hypText, { lines: runRes.lines, autoApply: true });
            hypText = fx.text;
          }
          if (runRes.aiCalls) aiCalls += runRes.aiCalls;
        } catch (e) {
          if (e && e.aborted) throw e;
          errMsg = (e && e.message) || String(e);
        }
        const elapsedMs = runRes && runRes.elapsedMs != null ? runRes.elapsedMs : Math.round(performance.now() - t0);
        const refText = smp.text || '';
        const cVal = errMsg ? 1 : cer(hypText, refText);
        const wVal = errMsg ? 1 : wer(hypText, refText);
        const dVal = errMsg ? 1 : dauErr(hypText, refText);

        let gridExact = null, cellCer = null, latexValid = null, regionMatch = null;
        if (smp.expectedTable && runRes && Array.isArray(runRes.blocks)) {
          tblTotal++;
          const tblBlk = runRes.blocks.find(b => b.type === 'table');
          if (tblBlk && tblBlk.rows === smp.expectedTable.rows && tblBlk.cols === smp.expectedTable.cols) {
            tblOk++; gridExact = true;
          } else gridExact = false;
          if (tblBlk && Array.isArray(tblBlk.cells) && Array.isArray(smp.expectedTable.cells)) {
            let cs = 0, cn = 0;
            for (const ec of smp.expectedTable.cells) {
              const hc = tblBlk.cells.find(x => x.r === ec.r && x.c === ec.c);
              cs += cer(hc ? hc.text : '', ec.text || '');
              cn++;
            }
            cellCer = cn ? cs / cn : 0;
            sumCellCer += cellCer;
          }
        }
        if (smp.expectedLatex && runRes && Array.isArray(runRes.blocks)) {
          ltxTotal++;
          const fBlk = runRes.blocks.find(b => b.type === 'formula');
          if (fBlk && typeof ocr2.mathValidate === 'function') {
            latexValid = ocr2.mathValidate(fBlk.latex || fBlk.text || '').valid;
            if (latexValid) ltxOk++;
          }
        }
        if (Array.isArray(smp.expectedRegions) && runRes && Array.isArray(runRes.regions)) {
          for (const er of smp.expectedRegions) {
            regTotal++;
            if (runRes.regions.some(rr => rr.type === er)) regOk++;
          }
          regionMatch = regTotal ? regOk / regTotal : 1;
        }

        sumCer += cVal; sumWer += wVal; sumDau += dVal; sumMs += elapsedMs; count++;
        perSample.push({
          tier, file: smp.file || smp.id, ref: refText, hyp: hypText,
          cer: cVal, wer: wVal, dauErr: dVal, ms: elapsedMs,
          gridExact, cellCer, latexValid, regionMatch, error: errMsg
        });
        await yieldTick();
      }

      perTier[tier] = {
        cer: count ? sumCer / count : 0,
        wer: count ? sumWer / count : 0,
        dauErr: count ? sumDau / count : 0,
        ms: count ? Math.round(sumMs / count) : 0,
        samples: count,
        tableGridAcc: tblTotal ? tblOk / tblTotal : null,
        cellCer: tblTotal ? sumCellCer / tblTotal : null,
        latexValidRate: ltxTotal ? ltxOk / ltxTotal : null,
        regionAcc: regTotal ? regOk / regTotal : null,
        aiCalls
      };
    }

    return { perTier, perSample };
  }

  /* ================= 1B. NÂNG CẤP ocr-eng (Beam search + Adaptive re-read + Rotated/Adaptive Det) ================= */
  async function sha256Hex(buf) {
    if (!win.crypto || !win.crypto.subtle || typeof win.crypto.subtle.digest !== 'function') throw mkErr('unsupported', 'Thiếu crypto.subtle');
    const dig = await win.crypto.subtle.digest('SHA-256', buf), arr = new Uint8Array(dig);
    let hex = ''; for (let i = 0; i < arr.length; i++) hex += arr[i].toString(16).padStart(2, '0');
    return hex;
  }
  function concatBuffers(parts) {
    let total = 0; for (let i = 0; i < parts.length; i++) total += parts[i].byteLength;
    const out = new Uint8Array(total); let off = 0;
    for (let i = 0; i < parts.length; i++) { out.set(new Uint8Array(parts[i]), off); off += parts[i].byteLength; }
    return out.buffer;
  }
  async function fetchWithProgress(url, signal, onChunk) {
    let res;
    try { res = await fetch(url, { signal }); }
    catch (e) { if (signal && signal.aborted) { const ab = mkErr('invalid', 'Đã hủy xử lý.'); ab.aborted = true; throw ab; } throw mkErr('network', 'Chưa cài mô hình OCR — xem hướng dẫn'); }
    if (!res || !res.ok) throw mkErr('network', 'Chưa cài mô hình OCR — xem hướng dẫn');
    if (res.body && typeof res.body.getReader === 'function') {
      const reader = res.body.getReader(), chunks = []; let received = 0;
      while (true) {
        checkAbort(signal);
        const step = await reader.read(); if (step.done) break;
        if (step.value) {
          chunks.push(step.value.buffer.slice(step.value.byteOffset, step.value.byteOffset + step.value.byteLength));
          received += step.value.byteLength;
          if (onChunk) onChunk(step.value.byteLength, received);
        }
      }
      return concatBuffers(chunks);
    }
    const ab = await res.arrayBuffer(); if (onChunk) onChunk(ab.byteLength, ab.byteLength); return ab;
  }
  async function openCache() {
    if (typeof caches === 'undefined' || !caches || typeof caches.open !== 'function') return null;
    try { return await caches.open(CACHE_NAME); } catch (e) { return null; }
  }
  async function hasModelCache(modelBase) {
    const base = (modelBase == null ? DEF_MODEL_BASE : String(modelBase)).replace(/\/?$/, '/');
    const c = await openCache(); if (!c) return false;
    try {
      const keys = ['vietocr.json', 'det.onnx', 'vietocr_decoder.onnx', 'vietocr_encoder.onnx'];
      for (let i = 0; i < keys.length; i++) if (!(await c.match(base + keys[i]))) return false;
      return true;
    } catch (e) { return false; }
  }
  let SESS_STATE = { base: '', det: null, enc: null, dec: null, meta: null };
  async function releaseSessions() {
    const list = [SESS_STATE.det, SESS_STATE.enc, SESS_STATE.dec];
    SESS_STATE = { base: '', det: null, enc: null, dec: null, meta: SESS_STATE.meta };
    for (let i = 0; i < list.length; i++) if (list[i] && typeof list[i].release === 'function') try { await list[i].release(); } catch (e) {}
  }
  async function clearModelCache() {
    await releaseSessions();
    if (typeof caches === 'undefined' || !caches || typeof caches.delete !== 'function') return false;
    try { return await caches.delete(CACHE_NAME); } catch (e) { return false; }
  }
  async function getCachedOrFetchModel(name, base, signal, progTracker) {
    const url = base + name, cache = await openCache();
    if (cache) { try { const cached = await cache.match(url); if (cached) return await cached.arrayBuffer(); } catch (e) {} }
    let buf;
    if (name === 'vietocr_encoder.onnx') {
      const partBufs = [];
      for (let i = 0; i < ENC_PARTS.length; i++) {
        checkAbort(signal);
        partBufs.push(await fetchWithProgress(base + ENC_PARTS[i], signal, inc => { progTracker.loaded += inc; progTracker.emit(); }));
      }
      buf = concatBuffers(partBufs);
    } else {
      buf = await fetchWithProgress(url, signal, inc => { progTracker.loaded += inc; progTracker.emit(); });
    }
    const expectSha = SHA256[name];
    if (expectSha) {
      const actualSha = await sha256Hex(buf);
      if (actualSha !== expectSha) throw mkErr('ocr2-model', 'Tệp mô hình "' + name + '" bị hỏng hoặc sai SHA-256.');
    }
    if (cache) {
      try { await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': name.endsWith('.json') ? 'application/json' : 'application/octet-stream' } })); } catch (e) {}
    }
    return buf;
  }
  let ORT_PROM = null;
  function loadOrt(signal) {
    if (win.ort && typeof win.ort.InferenceSession !== 'undefined') return Promise.resolve(win.ort);
    if (ORT_PROM) return ORT_PROM;
    ORT_PROM = new Promise((ok, no) => {
      checkAbort(signal);
      const s = doc.createElement('script'); s.src = ORT_CDN; s.async = true; s.crossOrigin = 'anonymous';
      s.onload = () => { if (win.ort) ok(win.ort); else no(mkErr('network', 'Không khởi tạo được onnxruntime-web')); };
      s.onerror = () => { s.remove(); ORT_PROM = null; no(mkErr('network', 'Không tải được onnxruntime-web từ CDN')); };
      doc.head.appendChild(s);
    }).catch(e => { ORT_PROM = null; throw e; });
    return ORT_PROM;
  }
  async function ensureStandardModels(modelBase, onProg, signal) {
    const base = (modelBase == null ? DEF_MODEL_BASE : String(modelBase)).replace(/\/?$/, '/');
    const progTracker = {
      loaded: 0, total: 99.3 * 1048576,
      emit() {
        if (!onProg) return;
        const pct = Math.min(48, 4 + Math.round((this.loaded / this.total) * 44));
        onProg(pct, 'Đang tải mô hình… (' + (this.loaded / 1048576).toFixed(1) + '/' + (this.total / 1048576).toFixed(1) + ' MB)');
      }
    };
    const meta = JSON.parse(new TextDecoder().decode(await getCachedOrFetchModel('vietocr.json', base, signal, progTracker)));
    if (SESS_STATE.det && SESS_STATE.enc && SESS_STATE.dec && SESS_STATE.base === base) {
      return { ort: win.ort, det: SESS_STATE.det, enc: SESS_STATE.enc, dec: SESS_STATE.dec, meta };
    }
    const ort = await loadOrt(signal); checkAbort(signal);
    if (ort.env && ort.env.wasm) {
      if (!ort.env.wasm.wasmPaths) ort.env.wasm.wasmPaths = ORT_WASM_BASE;
      ort.env.wasm.numThreads = win.crossOriginIsolated ? Math.min(4, (navigator.hardwareConcurrency || 2)) : 1;
    }
    const detBuf = await getCachedOrFetchModel('det.onnx', base, signal, progTracker);
    const decBuf = await getCachedOrFetchModel('vietocr_decoder.onnx', base, signal, progTracker);
    const encBuf = await getCachedOrFetchModel('vietocr_encoder.onnx', base, signal, progTracker);
    checkAbort(signal);
    if (onProg) onProg(50, 'Đang nạp bộ máy OCR vào bộ nhớ…');
    await releaseSessions();
    const sessOpts = { executionProviders: ['wasm'] };
    const det = await ort.InferenceSession.create(new Uint8Array(detBuf), sessOpts);
    const enc = await ort.InferenceSession.create(new Uint8Array(encBuf), sessOpts);
    const dec = await ort.InferenceSession.create(new Uint8Array(decBuf), sessOpts);
    SESS_STATE = { base, det, enc, dec, meta };
    return { ort, det, enc, dec, meta };
  }
  async function installModels(onProg, signal, modelBase) {
    const base = (modelBase == null ? DEF_MODEL_BASE : String(modelBase)).replace(/\/?$/, '/');
    const progTracker = {
      loaded: 0, total: 99.3 * 1048576,
      emit() {
        if (!onProg) return;
        const pct = Math.min(99, Math.max(1, Math.round((this.loaded / this.total) * 100)));
        onProg(pct, 'Đang tải mô hình… (' + (this.loaded / 1048576).toFixed(1) + '/' + (this.total / 1048576).toFixed(1) + ' MB)');
      }
    };
    await getCachedOrFetchModel('vietocr.json', base, signal, progTracker);
    await getCachedOrFetchModel('det.onnx', base, signal, progTracker);
    await getCachedOrFetchModel('vietocr_decoder.onnx', base, signal, progTracker);
    await getCachedOrFetchModel('vietocr_encoder.onnx', base, signal, progTracker);
    if (onProg) onProg(100, 'Đã cài xong mô hình OCR chính xác.');
    return true;
  }

  const MODEL_PROFILES = {
    standard: { id: 'standard', label: 'Chuẩn · Beam 3 · 960px', beam: 3, detMaxSide: 960, detBoxExpand: 2.15, lengthPenalty: 0.70, lmWeight: 0.25, bigramBoost: 0.25, variants: ['contrast', 'sauvola'], roverVote: false, fastUpscaleMinH: 40 },
    high: { id: 'high', label: 'Nâng cao · Beam 5 · 1280px', beam: 5, detMaxSide: 1280, detBoxExpand: 2.25, lengthPenalty: 0.72, lmWeight: 0.35, bigramBoost: 0.35, variants: ['contrast', 'sauvola', 'sharpen', 'clahe'], roverVote: true, fastUpscaleMinH: 52 },
    ultra: { id: 'ultra', label: 'Siêu sâu · Beam 8 · 1600px + ROVER', beam: 8, detMaxSide: 1600, detBoxExpand: 2.35, lengthPenalty: 0.75, lmWeight: 0.45, bigramBoost: 0.45, variants: ['contrast', 'sauvola', 'tall', 'sharpen', 'clahe'], roverVote: true, fastUpscaleMinH: 64 }
  };
  function resolveProfile(opts) {
    const p = opts && opts.profile;
    return (p && MODEL_PROFILES[p]) ? MODEL_PROFILES[p] : MODEL_PROFILES.high;
  }

  function prepareDetInput(cv, maxSideOpt) {
    const ow = cv.width, oh = cv.height, maxSide = Math.max(640, Math.min(1920, Number(maxSideOpt) || 1280));
    const sc = Math.min(1, maxSide / Math.max(ow, oh));
    const rw = Math.max(1, Math.round(ow * sc)), rh = Math.max(1, Math.round(oh * sc));
    const pw = Math.max(32, Math.ceil(rw / 32) * 32), ph = Math.max(32, Math.ceil(rh / 32) * 32);
    if (pw * ph > MAX_CANVAS_PX) throw mkErr('too-large-for-device');
    const padCv = doc.createElement('canvas'); padCv.width = pw; padCv.height = ph;
    const ctx = padCv.getContext('2d'); ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, pw, ph);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(cv, 0, 0, rw, rh);
    const data = ctx.getImageData(0, 0, pw, ph).data; freeCanvas(padCv);
    const n = pw * ph, arr = new Float32Array(3 * n);
    for (let i = 0, p = 0; i < n; i++, p += 4) {
      arr[i] = (data[p] / 255 - 0.485) / 0.229;
      arr[n + i] = (data[p + 1] / 255 - 0.456) / 0.224;
      arr[2 * n + i] = (data[p + 2] / 255 - 0.406) / 0.225;
    }
    return { arr, pw, ph, scaleX: rw / ow, scaleY: rh / oh, rw, rh };
  }

  function chooseAdaptiveDetThreshold(probData, pw, rw, rh, explicitThr) {
    if (explicitThr != null) return Number(explicitThr);
    let hit02 = 0, hit03 = 0, hit05 = 0, samples = 0;
    const stepY = Math.max(1, Math.floor(rh / 120)), stepX = Math.max(1, Math.floor(rw / 120));
    for (let y = 0; y < rh; y += stepY) {
      const off = y * pw;
      for (let x = 0; x < rw; x += stepX) {
        const p = probData[off + x];
        if (p >= 0.2) hit02++;
        if (p >= 0.3) hit03++;
        if (p >= 0.5) hit05++;
        samples++;
      }
    }
    const ratio03 = hit03 / Math.max(1, samples);
    const ratio02 = hit02 / Math.max(1, samples);
    if (ratio03 < 0.008 && ratio02 > ratio03 * 1.6) return 0.22; // Faint ink / faded scan
    if (ratio03 > 0.35 && hit05 / Math.max(1, hit03) > 0.4) return 0.38; // Dense bleed-through
    return 0.3;
  }

  function mergeDiacriticBoxes(boxes) {
    if (boxes.length <= 1) return boxes.slice();
    const hs = boxes.map(b => b.h).sort((a, b) => a - b), medH = hs[hs.length >> 1] || 16;
    const sorted = boxes.slice().sort((a, b) => b.w * b.h - a.w * a.h || a.y - b.y), used = new Uint8Array(sorted.length), out = [];
    for (let i = 0; i < sorted.length; i++) {
      if (used[i]) continue;
      let cur = Object.assign({}, sorted[i]);
      for (let j = 0; j < sorted.length; j++) {
        if (i === j || used[j]) continue;
        const cand = sorted[j];
        if (cand.h > medH * 0.65 || cand.w > medH * 1.1) continue;
        const hOverlap = Math.min(cur.x + cur.w, cand.x + cand.w) - Math.max(cur.x, cand.x) > -Math.max(4, medH * 0.25);
        const vDist = Math.max(cur.y - (cand.y + cand.h), cand.y - (cur.y + cur.h), 0);
        const hAlign = Math.abs((cur.x + cur.w / 2) - (cand.x + cand.w / 2)) <= Math.max(cur.w * 0.65, medH * 0.8);
        if (hOverlap && hAlign && vDist <= medH * 0.55) {
          const x1 = Math.min(cur.x, cand.x), y1 = Math.min(cur.y, cand.y);
          const x2 = Math.max(cur.x + cur.w, cand.x + cand.w), y2 = Math.max(cur.y + cur.h, cand.y + cand.h);
          cur = { x: x1, y: y1, w: x2 - x1, h: y2 - y1, score: (cur.score + cand.score) * 0.5 };
          used[j] = 1;
        }
      }
      out.push(cur);
    }
    return out;
  }

  function sortSingleColumn(boxes) {
    const sorted = boxes.slice().sort((a, b) => a.y - b.y || a.x - b.x), ordered = [];
    for (let i = 0; i < sorted.length; i++) {
      const b = sorted[i]; let placed = false;
      for (let j = ordered.length - 1; j >= 0 && j >= ordered.length - 4; j--) {
        const grp = ordered[j];
        if (Math.abs(grp.cy - (b.y + b.h / 2)) <= Math.max(8, Math.min(grp.h, b.h) * 0.55)) { grp.items.push(b); placed = true; break; }
      }
      if (!placed) ordered.push({ cy: b.y + b.h / 2, h: b.h, items: [b] });
    }
    const flat = [];
    for (let i = 0; i < ordered.length; i++) {
      ordered[i].items.sort((a, b) => a.x - b.x);
      for (let j = 0; j < ordered[i].items.length; j++) flat.push(ordered[i].items[j]);
    }
    return flat;
  }

  function sortColumnAware(boxes, pageW) {
    if (boxes.length >= 6 && pageW > 0) {
      const hs = boxes.map(b => b.h).sort((a, b) => a - b), medH = hs[hs.length >> 1] || 18;
      const xL = Math.floor(pageW * 0.28), xR = Math.ceil(pageW * 0.72), step = Math.max(2, Math.round(pageW / 240));
      let bestStart = -1, bestW = 0, curStart = -1;
      for (let x = xL; x <= xR; x += step) {
        let crossed = false;
        for (let i = 0; i < boxes.length; i++) if (boxes[i].x < x && boxes[i].x + boxes[i].w > x) { crossed = true; break; }
        if (!crossed) {
          if (curStart < 0) curStart = x;
          const gw = x - curStart + step;
          if (gw > bestW) { bestW = gw; bestStart = curStart; }
        } else curStart = -1;
      }
      if (bestW >= Math.max(14, medH * 1.1)) {
        const splitX = bestStart + bestW / 2;
        const left = boxes.filter(b => b.x + b.w / 2 < splitX), right = boxes.filter(b => b.x + b.w / 2 >= splitX);
        if (left.length >= 2 && right.length >= 2) return sortSingleColumn(left).concat(sortSingleColumn(right));
      }
    }
    return sortSingleColumn(boxes);
  }

  function estimateBoxAngle(srcCv, box) {
    if (!srcCv || box.w < 36 || box.h < 14) return 0;
    const sw = Math.min(200, Math.max(24, Math.round(box.w * 0.5)));
    const sh = Math.min(120, Math.max(12, Math.round((box.h / Math.max(1, box.w)) * sw)));
    const tmp = doc.createElement('canvas'); tmp.width = sw; tmp.height = sh;
    try {
      const ctx = tmp.getContext('2d');
      ctx.drawImage(srcCv, box.x, box.y, box.w, box.h, 0, 0, sw, sh);
      const d = ctx.getImageData(0, 0, sw, sh).data;
      const ptsX = [], ptsY = [];
      for (let y = 0; y < sh; y++) {
        for (let x = 0; x < sw; x++) {
          const p = (y * sw + x) * 4;
          const luma = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
          if (luma < 170) { ptsX.push(x); ptsY.push(y); }
        }
      }
      if (ptsX.length < 25) return 0;
      const cx = sw / 2, cy = sh / 2, bins = sh * 2, proj = new Int32Array(bins), off = sh;
      function score(deg) {
        const rad = deg * Math.PI / 180, c = Math.cos(rad), s = Math.sin(rad);
        proj.fill(0);
        for (let i = 0; i < ptsX.length; i++) {
          const y2 = Math.round((ptsY[i] - cy) * c - (ptsX[i] - cx) * s + off);
          if (y2 >= 0 && y2 < bins) proj[y2]++;
        }
        let sq = 0; for (let i = 0; i < bins; i++) sq += proj[i] * proj[i];
        return sq;
      }
      let bestD = 0, bestS = score(0), zScore = bestS;
      for (let d2 = -12; d2 <= 12; d2 += 1.5) {
        const sc = score(d2); if (sc > bestS) { bestS = sc; bestD = d2; }
      }
      if (Math.abs(bestD) < 1.8 || bestS < zScore * 1.06) return 0;
      return Number(bestD.toFixed(1));
    } finally { freeCanvas(tmp); }
  }

  function splitStackedBoxes(boxes, srcCv) {
    if (!srcCv || !boxes.length) return boxes;
    const hs = boxes.map(b => b.h).sort((a, b) => a - b);
    const medH = hs[hs.length >> 1] || 20;
    const out = [];
    for (const b of boxes) {
      if (b.h < Math.max(medH * 1.85, 38) || b.w < 40) { out.push(b); continue; }
      const sw = Math.min(240, b.w), sh = Math.min(200, b.h);
      const cv = doc.createElement('canvas'); cv.width = sw; cv.height = sh;
      try {
        const ctx = cv.getContext('2d');
        ctx.drawImage(srcCv, b.x, b.y, b.w, b.h, 0, 0, sw, sh);
        const d = ctx.getImageData(0, 0, sw, sh).data;
        const rowInk = new Float32Array(sh);
        let maxInk = 0;
        for (let y = 0; y < sh; y++) {
          let cnt = 0;
          for (let x = 0; x < sw; x++) {
            const p = (y * sw + x) * 4;
            if (0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2] < 175) cnt++;
          }
          rowInk[y] = cnt; if (cnt > maxInk) maxInk = cnt;
        }
        const valleys = [];
        const thr = Math.max(1.5, maxInk * 0.08);
        for (let y = Math.floor(sh * 0.18); y < Math.ceil(sh * 0.82); y++) {
          if (rowInk[y] <= thr && rowInk[y - 1] <= thr) {
            if (!valleys.length || y - valleys[valleys.length - 1] > Math.max(6, sh * 0.18)) {
              const hasAbove = rowInk.slice(Math.max(0, y - Math.floor(sh * 0.25)), y).some(v => v > maxInk * 0.28);
              const hasBelow = rowInk.slice(y + 1, Math.min(sh, y + Math.floor(sh * 0.25))).some(v => v > maxInk * 0.28);
              if (hasAbove && hasBelow) valleys.push(y);
            }
          }
        }
        if (!valleys.length) { out.push(b); continue; }
        let prevY = 0;
        for (const vy of valleys.concat([sh])) {
          const subY = b.y + Math.round((prevY / sh) * b.h);
          const subH = Math.max(8, Math.round(((vy - prevY) / sh) * b.h));
          if (subH >= 10) out.push({ x: b.x, y: subY, w: b.w, h: subH, score: b.score });
          prevY = vy;
        }
      } finally { freeCanvas(cv); }
    }
    return out;
  }

  function extractDbBoxes(probData, pw, ph, rw, rh, scaleX, scaleY, origW, origH, notes, detThrOpt, srcCvOpt, boxExpandOpt) {
    const detThr = chooseAdaptiveDetThreshold(probData, pw, rw, rh, detThrOpt);
    const boxExpand = Number(boxExpandOpt) || 2.25;
    const visited = new Uint8Array(pw * ph), queue = new Int32Array(Math.min(pw * ph, 262144)), boxes = [];
    let skippedVert = 0;
    for (let y = 0; y < rh; y++) {
      for (let x = 0; x < rw; x++) {
        const start = y * pw + x;
        if (visited[start] || probData[start] < detThr) continue;
        let qHead = 0, qTail = 0; queue[qTail++] = start; visited[start] = 1;
        let minX = x, maxX = x, minY = y, maxY = y, cnt = 0;
        while (qHead < qTail) {
          const cur = queue[qHead++], cx = cur % pw, cy = (cur / pw) | 0; cnt++;
          if (cx < minX) minX = cx; if (cx > maxX) maxX = cx; if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy; if (ny < 0 || ny >= rh) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (!dx && !dy) continue;
              const nx = cx + dx; if (nx < 0 || nx >= rw) continue;
              const ni = ny * pw + nx;
              if (!visited[ni] && probData[ni] >= detThr) { visited[ni] = 1; if (qTail < queue.length) queue[qTail++] = ni; }
            }
          }
        }
        if (cnt < 8) continue;
        let sumProb = 0; const bw = maxX - minX + 1, bh = maxY - minY + 1;
        for (let yy = minY; yy <= maxY; yy++) { const row = yy * pw; for (let xx = minX; xx <= maxX; xx++) sumProb += probData[row + xx]; }
        const boxScore = sumProb / (bw * bh);
        if (boxScore < Math.max(0.42, detThr + 0.16)) continue;
        const d = (cnt * boxExpand) / Math.max(4, 2 * (bw + bh));
        const padX = Math.max(4, Math.round((bh / Math.max(0.01, scaleY)) * 0.08));
        const bx = Math.max(0, Math.floor((minX - d) / scaleX) - padX), by = Math.max(0, Math.floor((minY - d) / scaleY) - 5);
        const bx2 = Math.min(origW, Math.ceil((maxX + 1 + d) / scaleX) + padX), by2 = Math.min(origH, Math.ceil((maxY + 1 + d) / scaleY) + 5);
        const fw = bx2 - bx, fh = by2 - by;
        if (fw < 6 || fh < 6) continue;
        if ((bh > 3 * bw && fh > 2.0 * fw) || fh > 3 * fw) { skippedVert++; continue; }
        boxes.push({ x: bx, y: by, w: fw, h: fh, score: boxScore });
      }
    }
    if (skippedVert && notes) notes.push('Đã bỏ qua ' + skippedVert + ' vùng dọc/nhiễu (chiều cao > 3× chiều rộng).');
    let merged = mergeDiacriticBoxes(boxes);
    // Deduplicate/merge same-row overlapping horizontal DBNet boxes
    let ovChanged = true;
    while (ovChanged) {
      ovChanged = false;
      for (let i = 0; i < merged.length && !ovChanged; i++) {
        for (let j = i + 1; j < merged.length; j++) {
          const a = merged[i], b = merged[j];
          const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
          const minH = Math.max(1, Math.min(a.h, b.h)), maxH = Math.max(a.h, b.h);
          if (yOv < minH * 0.48 || maxH > minH * 1.9) continue;
          const xOv = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
          const minW = Math.max(1, Math.min(a.w, b.w));
          if (xOv >= minW * 0.25 || xOv >= 2) {
            const x1 = Math.min(a.x, b.x), y1 = Math.min(a.y, b.y);
            const x2 = Math.max(a.x + a.w, b.x + b.w), y2 = Math.max(a.y + a.h, b.y + b.h);
            merged[i] = { x: x1, y: y1, w: x2 - x1, h: y2 - y1, score: Math.max(a.score, b.score) };
            merged.splice(j, 1);
            ovChanged = true; break;
          }
        }
      }
    }
    if (srcCvOpt) {
      merged = splitStackedBoxes(merged, srcCvOpt);
      for (let i = 0; i < merged.length; i++) merged[i].angle = estimateBoxAngle(srcCvOpt, merged[i]);
    }
    return sortColumnAware(merged, origW);
  }

  function applyBoxVariant(cv, variant) {
    if (!variant || variant === 'base') return cv;
    const w = cv.width, h = cv.height, out = doc.createElement('canvas');
    const hScale = variant === 'tall' ? 1.12 : (variant === 'short' ? 0.9 : 1);
    out.width = w; out.height = Math.max(16, Math.round(h * hScale));
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, out.width, out.height);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(cv, 0, 0, out.width, out.height);
    if (variant === 'contrast' || variant === 'sauvola' || variant === 'sharpen' || variant === 'clahe') {
      const id = ctx.getImageData(0, 0, out.width, out.height), d = id.data, ow = out.width, oh = out.height;
      if (variant === 'contrast') {
        for (let p = 0; p < d.length; p += 4) {
          for (let c = 0; c < 3; c++) {
            const v = Math.round((d[p + c] - 128) * 1.48 + 128);
            d[p + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
          }
        }
      } else if (variant === 'sharpen') {
        const src = new Uint8ClampedArray(d);
        const wK = 0.55;
        for (let y = 1; y < oh - 1; y++) {
          for (let x = 1; x < ow - 1; x++) {
            const idx = (y * ow + x) * 4;
            for (let c = 0; c < 3; c++) {
              const center = src[idx + c];
              const nb = (src[((y - 1) * ow + x) * 4 + c] + src[((y + 1) * ow + x) * 4 + c] + src[(y * ow + x - 1) * 4 + c] + src[(y * ow + x + 1) * 4 + c]) * 0.25;
              const v = Math.round(center + (center - nb) * (wK * 3.2));
              d[idx + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
            }
          }
        }
      } else if (variant === 'clahe') {
        const gx = 4, gy = 2, cw = Math.max(4, Math.ceil(ow / gx)), ch = Math.max(4, Math.ceil(oh / gy));
        for (let ty = 0; ty < gy; ty++) {
          const y0 = ty * ch, y1 = Math.min(oh, y0 + ch);
          for (let tx = 0; tx < gx; tx++) {
            const x0 = tx * cw, x1 = Math.min(ow, x0 + cw);
            let mn = 255, mx = 0;
            for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
              const p = (y * ow + x) * 4, lum = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
              if (lum < mn) mn = lum; if (lum > mx) mx = lum;
            }
            const span = Math.max(36, mx - mn);
            for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
              const p = (y * ow + x) * 4;
              for (let c = 0; c < 3; c++) {
                const v = Math.round(((d[p + c] - mn) / span) * 255);
                d[p + c] = v < 0 ? 0 : (v > 255 ? 255 : v);
              }
            }
          }
        }
      } else {
        let sum = 0, cnt = ow * oh;
        for (let p = 0; p < d.length; p += 4) sum += 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
        const thr = Math.max(85, Math.min(210, (sum / Math.max(1, cnt)) * 0.88));
        for (let p = 0; p < d.length; p += 4) {
          const lum = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
          const v = lum < thr ? 0 : 255;
          d[p] = d[p + 1] = d[p + 2] = v;
        }
      }
      ctx.putImageData(id, 0, 0);
    }
    return out;
  }

  function alignPairChars(a, b) {
    const m = a.length, n = b.length;
    const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
    for (let i = 0; i <= m; i++) dp[i][0] = i;
    for (let j = 0; j <= n; j++) dp[0][j] = j;
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        const c = a[i - 1] === b[j - 1] ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + c);
      }
    }
    const pairs = [];
    let i = m, j = n;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
        pairs.push([a[i - 1], b[j - 1]]); i--; j--;
      } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
        pairs.push([a[i - 1], '']); i--;
      } else {
        pairs.push(['', b[j - 1]]); j--;
      }
    }
    return pairs.reverse();
  }

  function fuseVariantsROVER(candidates) {
    const valid = (candidates || []).filter(c => c && normText(c.text).length > 0);
    if (!valid.length) return { text: '', conf: 0, voted: false };
    if (valid.length === 1) return { text: normText(valid[0].text), conf: valid[0].conf, voted: false };
    const sorted = valid.slice().sort((a, b) => (b.conf || 0) - (a.conf || 0));
    const backbone = Array.from(normText(sorted[0].text));
    const weights = sorted.map(c => Math.max(0.2, Math.min(1.5, (c.conf || 0.5) + 0.25)));
    const slotVotes = backbone.map(ch => { const mp = new Map(); mp.set(ch, weights[0]); return mp; });
    for (let k = 1; k < sorted.length; k++) {
      const seq = Array.from(normText(sorted[k].text));
      const aligned = alignPairChars(backbone, seq);
      let bIdx = 0;
      for (let ai = 0; ai < aligned.length; ai++) {
        const bc = aligned[ai][0], sc = aligned[ai][1];
        if (bc !== '' && bIdx < slotVotes.length) {
          slotVotes[bIdx].set(sc, (slotVotes[bIdx].get(sc) || 0) + weights[k]);
          bIdx++;
        }
      }
    }
    let out = '';
    for (let s = 0; s < slotVotes.length; s++) {
      let bestCh = '', bestW = -1;
      for (const [ch, w] of slotVotes[s].entries()) {
        if (w > bestW) { bestW = w; bestCh = ch; }
      }
      out += bestCh;
    }
    const fused = normText(out);
    const avgConf = sorted.reduce((acc, c) => acc + (c.conf || 0), 0) / sorted.length;
    return { text: fused || normText(sorted[0].text), conf: Math.min(0.99, avgConf + (sorted.length > 2 ? 0.04 : 0.02)), voted: fused !== normText(sorted[0].text) };
  }

  function prepareRecInputRotated(srcCv, box, meta, variant) {
    const H = meta.image_height || 32, minW = meta.image_min_width || 32, maxW = meta.image_max_width || 512;
    let patchCv = null;
    if (box.angle && Math.abs(box.angle) >= 1.8) {
      patchCv = doc.createElement('canvas');
      patchCv.width = Math.max(8, box.w); patchCv.height = Math.max(8, box.h);
      const pctx = patchCv.getContext('2d');
      pctx.fillStyle = '#ffffff'; pctx.fillRect(0, 0, patchCv.width, patchCv.height);
      pctx.translate(patchCv.width / 2, patchCv.height / 2);
      pctx.rotate((-box.angle * Math.PI) / 180);
      pctx.drawImage(srcCv, box.x, box.y, box.w, box.h, -patchCv.width / 2, -patchCv.height / 2, patchCv.width, patchCv.height);
    }
    const baseSrc = patchCv || srcCv;
    const varCv = variant ? applyBoxVariant(patchCv || (() => {
      const c = doc.createElement('canvas'); c.width = Math.max(1, box.w); c.height = Math.max(1, box.h);
      c.getContext('2d').drawImage(srcCv, box.x, box.y, box.w, box.h, 0, 0, c.width, c.height);
      return c;
    })(), variant) : null;

    let nw = Math.ceil(Math.floor((H * box.w) / Math.max(1, box.h)) / 10) * 10;
    nw = Math.min(maxW, Math.max(minW, nw));
    const cropCv = doc.createElement('canvas'); cropCv.width = nw; cropCv.height = H;
    try {
      const ctx = cropCv.getContext('2d'); ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, nw, H);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      if (varCv) {
        ctx.drawImage(varCv, 0, 0, varCv.width, varCv.height, 0, 1, nw, H - 2);
      } else if (patchCv) {
        ctx.drawImage(patchCv, 0, 0, patchCv.width, patchCv.height, 0, 1, nw, H - 2);
      } else {
        const padY = Math.min(2, box.y), padBottom = Math.min(2, Math.max(0, baseSrc.height - (box.y + box.h)));
        ctx.drawImage(baseSrc, box.x, box.y - padY, box.w, box.h + padY + padBottom, 0, 1, nw, H - 2);
      }
      const data = ctx.getImageData(0, 0, nw, H).data;
      const n = nw * H, arr = new Float32Array(3 * n);
      for (let i = 0, p = 0; i < n; i++, p += 4) {
        arr[i] = data[p] / 255.0; arr[n + i] = data[p + 1] / 255.0; arr[2 * n + i] = data[p + 2] / 255.0;
      }
      return { arr, nw, H };
    } finally {
      freeCanvas(cropCv);
      if (varCv && varCv !== patchCv) freeCanvas(varCv);
      if (patchCv) freeCanvas(patchCv);
    }
  }

  function splitWideBox(box, meta) {
    const H = meta.image_height || 32, maxW = meta.image_max_width || 512;
    const projW = Math.ceil(Math.floor((H * box.w) / Math.max(1, box.h)) / 10) * 10;
    if (projW <= maxW) return [box];
    const maxBoxW = Math.max(box.h * 4, Math.floor((maxW / H) * box.h));
    const overlap = Math.max(Math.round(box.h * 1.4), Math.round(maxBoxW * 0.14));
    const step = Math.max(16, maxBoxW - overlap), chunks = [], endX = box.x + box.w;
    let curX = box.x;
    while (curX < endX) {
      const cw = Math.min(maxBoxW, endX - curX);
      chunks.push({ x: curX, y: box.y, w: cw, h: box.h, score: box.score, angle: box.angle });
      if (curX + cw >= endX) break;
      curX += step;
    }
    return chunks;
  }

  function foldStitchTok(s) {
    return stripViDau(String(s || '').toLowerCase()).replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
  }

  function stitchTokFuzzyEq(a, b) {
    if (a === b) return true;
    return a.length >= 2 && b.length >= 2 && isOneEdit(a, b);
  }

  function stitchTexts(chunks) {
    if (!chunks.length) return '';
    let acc = chunks[0].trim();
    for (let i = 1; i < chunks.length; i++) {
      const nxt = chunks[i].trim(); if (!nxt) continue;
      const aw = acc.split(/\s+/), nw = nxt.split(/\s+/);
      const awFold = aw.map(foldStitchTok);
      const nwFold = nw.map(foldStitchTok);
      let ow = 0, skipNxt = 0, dropTail = 0;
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
            let allMatch = true, fuzzyCount = 0;
            for (let j = 0; j < k; j++) {
              if (aSlice[j] === nSlice[j]) continue;
              if (fuzzyCount === 0 && k >= 2 && stitchTokFuzzyEq(aSlice[j], nSlice[j])) fuzzyCount++;
              else { allMatch = false; break; }
            }
            if (allMatch) {
              dropTail = dTail; skipNxt = sNxt; ow = k; break outer;
            }
          }
        }
      }
      if (ow === 0 && aw.length >= 1 && nw.length >= 1) {
        let matchedPrefix = false;
        for (let dTail = 0; dTail <= Math.min(1, aw.length - 1) && !matchedPrefix; dTail++) {
          const aTok = awFold[aw.length - 1 - dTail];
          if (aTok.length < 3) continue;
          for (let sNxt = 0; sNxt <= Math.min(2, nw.length - 1); sNxt++) {
            const nTok = nwFold[sNxt];
            if (nTok.length > aTok.length && (nTok.startsWith(aTok) || nTok.endsWith(aTok))) {
              acc = aw.slice(0, aw.length - 1 - dTail).concat(nw.slice(sNxt)).join(' ');
              matchedPrefix = true; break;
            }
            if (aTok.length > nTok.length && nTok.length >= 3 && aTok.startsWith(nTok)) {
              acc = aw.slice(0, aw.length - dTail).concat(nw.slice(sNxt + 1)).join(' ');
              matchedPrefix = true; break;
            }
          }
        }
        if (matchedPrefix) continue;
      }
      if (ow > 0) {
        const keptHead = dropTail > 0 ? aw.slice(0, aw.length - dropTail) : aw;
        acc = keptHead.concat(nw.slice(skipNxt + ow)).join(' ');
      } else {
        const tail = acc.slice(-14).toLowerCase(); let oc = 0;
        for (let k = Math.min(tail.length, nxt.length); k >= 3; k--) if (tail.endsWith(nxt.slice(0, k).toLowerCase())) { oc = k; break; }
        acc = oc > 0 ? acc + nxt.slice(oc) : acc + ' ' + nxt;
      }
    }
    return acc.replace(/\s+/g, ' ').trim();
  }

  function disposeTensorSafe(t) {
    if (t && typeof t.dispose === 'function') try { t.dispose(); } catch (e) {}
  }

  async function readChunkVietOcr(ort, encSess, decSess, meta, srcCv, box, signal, beamOpt, variantOpt, lenPenOpt) {
    const beam = beamOpt == null ? 5 : Math.max(1, Math.min(8, Math.round(Number(beamOpt) || 5)));
    const lenPen = Number(lenPenOpt) || 0.72;
    const { arr, nw, H } = prepareRecInputRotated(srcCv, box, meta, variantOpt);
    const imgTensor = new ort.Tensor('float32', arr, [1, 3, H, nw]);
    let encOut = null;
    try { encOut = await encSess.run({ image: imgTensor }); }
    finally { disposeTensorSafe(imgTensor); }

    const encKeys = encSess.outputNames || Object.keys(encOut);
    const initHidden = encOut.hidden || encOut[encKeys[0]];
    const eo = encOut.encoder_outputs || encOut[encKeys[1]];
    const maxSeq = meta.max_seq_length || 128, sos = meta.sos != null ? meta.sos : 1, eos = meta.eos != null ? meta.eos : 2, offset = meta.offset != null ? meta.offset : 4, vocab = meta.vocab || '';

    // Exact beam === 1 greedy path matching v2.1 identically
    if (beam === 1) {
      let curTok = sos, hidden = initHidden;
      const chars = [], probs = [];
      let score = 0;
      try {
        for (let step = 0; step < maxSeq; step++) {
          checkAbort(signal);
          const tgt = new ort.Tensor('int64', typeof BigInt64Array !== 'undefined' ? BigInt64Array.from([BigInt(curTok)]) : [curTok], [1]);
          let decOut;
          try { decOut = await decSess.run({ tgt, hidden, encoder_outputs: eo }); }
          finally { disposeTensorSafe(tgt); }
          const decKeys = decSess.outputNames || Object.keys(decOut);
          const lp = decOut.log_probs || decOut[decKeys[0]], newHidden = decOut.new_hidden || decOut[decKeys[1]];
          const prevHidden = hidden; hidden = newHidden;
          if (prevHidden && prevHidden !== newHidden) disposeTensorSafe(prevHidden);
          const lpData = lp.data; let bestId = 0, bestVal = -Infinity;
          for (let j = 0; j < lpData.length; j++) if (lpData[j] > bestVal) { bestVal = lpData[j]; bestId = j; }
          disposeTensorSafe(lp);
          if (bestId === eos) break;
          const vIdx = bestId - offset;
          if (vIdx >= 0 && vIdx < vocab.length) {
            chars.push(vocab[vIdx]);
            probs.push(bestVal <= 0 ? Math.exp(bestVal) : 1 / (1 + Math.exp(-bestVal)));
          }
          score += bestVal;
          curTok = bestId;
        }
      } finally {
        disposeTensorSafe(hidden);
        disposeTensorSafe(eo);
      }
      const txt = chars.join('');
      const conf = probs.length ? probs.reduce((a, b) => a + b, 0) / probs.length : 0;
      return { text: txt, conf, charConf: probs, alts: txt ? [{ text: txt, score: Number(score.toFixed(4)) }] : [] };
    }

    // Beam search (beam = 3 or 5) with per-branch tensor refcounting/disposal
    let active = [{ tok: sos, hidden: initHidden, ref: 1, chars: [], charConf: [], score: 0 }];
    const finished = [];
    const releaseHyp = h => {
      if (!h || !h.hidden) return;
      if (h.refCountObj) {
        h.refCountObj.count--;
        if (h.refCountObj.count <= 0) disposeTensorSafe(h.hidden);
      } else if (h.hidden !== initHidden) {
        disposeTensorSafe(h.hidden);
      }
    };

    try {
      for (let step = 0; step < maxSeq; step++) {
        checkAbort(signal);
        if (!active.length) break;
        const cands = [];
        for (let ai = 0; ai < active.length; ai++) {
          const hyp = active[ai];
          const tgt = new ort.Tensor('int64', typeof BigInt64Array !== 'undefined' ? BigInt64Array.from([BigInt(hyp.tok)]) : [hyp.tok], [1]);
          let decOut;
          try { decOut = await decSess.run({ tgt, hidden: hyp.hidden, encoder_outputs: eo }); }
          finally { disposeTensorSafe(tgt); }
          const decKeys = decSess.outputNames || Object.keys(decOut);
          const lp = decOut.log_probs || decOut[decKeys[0]], newHidden = decOut.new_hidden || decOut[decKeys[1]];
          const lpData = lp.data;
          const topIds = [];
          for (let j = 0; j < lpData.length; j++) {
            if (j === sos) continue;
            if (topIds.length < beam) {
              topIds.push(j); topIds.sort((a, b) => lpData[b] - lpData[a]);
            } else if (lpData[j] > lpData[topIds[topIds.length - 1]]) {
              topIds[topIds.length - 1] = j; topIds.sort((a, b) => lpData[b] - lpData[a]);
            }
          }
          const bestStepVal = topIds.length ? lpData[topIds[0]] : -Infinity;
          const sharedBox = { count: 0 };
          let spawnedActive = 0;
          for (let k = 0; k < topIds.length; k++) {
            const id = topIds[k], val = lpData[id], nextScore = hyp.score + val;
            if (k > 0 && val < bestStepVal - 4.0) continue;
            if (id === eos) {
              finished.push({ chars: hyp.chars.slice(), charConf: hyp.charConf.slice(), score: nextScore });
            } else {
              const vIdx = id - offset, nChars = hyp.chars.slice(), nConf = hyp.charConf.slice();
              if (vIdx >= 0 && vIdx < vocab.length) {
                nChars.push(vocab[vIdx]);
                nConf.push(val <= 0 ? Math.exp(val) : 1 / (1 + Math.exp(-val)));
              }
              sharedBox.count++;
              spawnedActive++;
              cands.push({ tok: id, hidden: newHidden, refCountObj: sharedBox, chars: nChars, charConf: nConf, score: nextScore });
            }
          }
          if (!spawnedActive && newHidden && newHidden !== hyp.hidden) disposeTensorSafe(newHidden);
          disposeTensorSafe(lp);
          releaseHyp(hyp);
        }
        cands.sort((a, b) => (b.score / Math.pow(Math.max(1, b.chars.length), lenPen)) - (a.score / Math.pow(Math.max(1, a.chars.length), lenPen)));
        active = cands.slice(0, beam);
        for (let di = beam; di < cands.length; di++) releaseHyp(cands[di]);
        if (finished.length >= beam * 2 && (!active.length || active[0].score < finished[0].score)) break;
      }
    } finally {
      for (let i = 0; i < active.length; i++) releaseHyp(active[i]);
      disposeTensorSafe(initHidden);
      disposeTensorSafe(eo);
    }

    const all = finished.concat(active).filter(h => h.chars.length > 0);
    all.sort((a, b) => (b.score / Math.pow(Math.max(1, b.chars.length), lenPen)) - (a.score / Math.pow(Math.max(1, a.chars.length), lenPen)));
    const alts = [], seen = new Set();
    for (let i = 0; i < all.length; i++) {
      const t = all[i].chars.join('');
      if (!seen.has(t)) {
        seen.add(t);
        alts.push({ text: t, score: Number(all[i].score.toFixed(4)) });
        if (alts.length >= 3) break;
      }
    }
    const best = all[0];
    if (!best) return { text: '', conf: 0, charConf: [], alts: [] };
    const conf = best.charConf.length ? best.charConf.reduce((a, b) => a + b, 0) / best.charConf.length : 0;
    return { text: best.chars.join(''), conf, charConf: best.charConf, alts };
  }

  function cropLineThumbDataUrl(srcCv, box) {
    try {
      const mw = 360, sc = Math.min(1, mw / Math.max(1, box.w));
      const cv = doc.createElement('canvas');
      cv.width = Math.max(1, Math.round(box.w * sc));
      cv.height = Math.max(1, Math.round(box.h * sc));
      const ctx = cv.getContext('2d');
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.drawImage(srcCv, box.x, box.y, box.w, box.h, 0, 0, cv.width, cv.height);
      const url = cv.toDataURL('image/png');
      freeCanvas(cv);
      return url;
    } catch (e) { return null; }
  }

  async function readLineVietOcr(ort, encSess, decSess, meta, srcCv, box, signal, opts, startTime) {
    opts = opts || {};
    const prof = resolveProfile(opts);
    const beam = opts.beam != null ? Number(opts.beam) : prof.beam;
    const chunks = splitWideBox(box, meta);
    const decodeOnce = async variant => {
      if (chunks.length === 1) return await readChunkVietOcr(ort, encSess, decSess, meta, srcCv, chunks[0], signal, beam, variant, prof.lengthPenalty);
      const texts = [], allCharConf = [], firstAlts = [];
      let confSum = 0;
      for (let i = 0; i < chunks.length; i++) {
        const r = await readChunkVietOcr(ort, encSess, decSess, meta, srcCv, chunks[i], signal, beam, variant, prof.lengthPenalty);
        if (r.text) texts.push(r.text);
        if (r.charConf) for (let c = 0; c < r.charConf.length; c++) allCharConf.push(r.charConf[c]);
        if (i === 0 && r.alts) firstAlts.push(...r.alts);
        confSum += r.conf;
      }
      const txt = stitchTexts(texts);
      return {
        text: txt,
        conf: confSum / chunks.length,
        charConf: allCharConf,
        alts: firstAlts.length ? [{ text: txt, score: 0 }].concat(firstAlts.slice(1)) : [{ text: txt, score: 0 }]
      };
    };

    let best = await decodeOnce(null);
    const budgetOk = opts.budgetMs == null || (Date.now() - startTime) < Number(opts.budgetMs);
    if (opts.adaptive !== false && beam > 1 && best.conf > 0 && best.conf < 0.76 && budgetOk) {
      const variants = best.conf < 0.65 ? prof.variants : prof.variants.slice(0, 2);
      const candidates = [best];
      for (const v of variants) {
        checkAbort(signal);
        if (opts.budgetMs != null && (Date.now() - startTime) >= Number(opts.budgetMs)) break;
        const altRes = await decodeOnce(v);
        if (altRes.text) candidates.push(altRes);
      }
      const voteBuckets = new Map();
      for (const c of candidates) {
        const key = normText(c.text);
        const cur = voteBuckets.get(key) || { count: 0, maxConf: 0, sumConf: 0, rep: c };
        cur.count++;
        cur.sumConf += c.conf;
        if (c.conf > cur.maxConf) { cur.maxConf = c.conf; cur.rep = c; }
        voteBuckets.set(key, cur);
      }
      let winner = candidates[0], winScore = -1;
      for (const b of voteBuckets.values()) {
        const score = (b.sumConf / b.count) * (1 + 0.22 * (b.count - 1)) + b.maxConf * 0.15;
        if (score > winScore) { winScore = score; winner = b.rep; }
      }
      if (prof.roverVote && candidates.length >= 3) {
        const rover = fuseVariantsROVER(candidates);
        if (rover.text && rover.voted) {
          winner = Object.assign({}, winner, {
            text: rover.text,
            conf: Math.max(winner.conf, rover.conf),
            alts: [{ text: rover.text, score: Number(rover.conf.toFixed(4)) }].concat((winner.alts || []).filter(a => a.text !== rover.text)).slice(0, 3)
          });
        }
      }
      best = winner;
    }

    const cropUrl = srcCv && opts.includeCrop !== false ? cropLineThumbDataUrl(srcCv, box) : null;
    return {
      text: best.text, box, conf: best.conf,
      charConf: best.charConf || [], alts: best.alts || [],
      cropUrl
    };
  }

  function prepareFastStripCanvas(srcCv, minTargetH) {
    if (!srcCv || !srcCv.width || !srcCv.height) return { canvas: srcCv, created: false, isStrip: false, scale: 1, pad: 0, trimB: 0, tooSmall: true };
    if (srcCv.width < 2 || srcCv.height < 2) return { canvas: srcCv, created: false, isStrip: false, scale: 1, pad: 0, trimB: 0, tooSmall: true };
    const isStrip = srcCv.width / Math.max(1, srcCv.height) >= 3.6;
    if (!isStrip && srcCv.height >= 160 && srcCv.width >= 320) return { canvas: srcCv, created: false, isStrip: false, scale: 1, pad: 0, trimB: 0, tooSmall: false };
    const scale = Math.min(2.5, Math.max(1, (minTargetH || 52) / Math.max(12, srcCv.height)));
    const pad = 16;
    const dw = Math.max(24, Math.round(srcCv.width * scale));
    const dh = Math.max(18, Math.round(srcCv.height * scale));
    if ((dw + pad * 2) * (dh + pad * 2) > MAX_CANVAS_PX) return { canvas: srcCv, created: false, isStrip, scale: 1, pad: 0, trimB: 0, tooSmall: false };
    const out = doc.createElement('canvas');
    out.width = dw + pad * 2; out.height = dh + pad * 2;
    const ctx = out.getContext('2d');
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, out.width, out.height);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    // Trim 4px outer bounding-box frame on narrow strip previews (like hw_0_vung_dong)
    const trimB = isStrip && srcCv.height >= 40 ? 4 : 0;
    const sw = Math.max(2, srcCv.width - trimB * 2);
    const sh = Math.max(2, srcCv.height - trimB * 2);
    const actualDw = Math.max(Math.round(sw * scale), Math.min(dw, 24));
    ctx.drawImage(srcCv, trimB, trimB, sw, sh, pad, pad, actualDw, dh);
    return { canvas: out, created: true, isStrip, scale, pad, trimB, tooSmall: false };
  }

  const FAST_WORKERS = new Map();

  async function acquireFastWorker(Tesseract, lang, onProg, signal) {
    const isRealLib = typeof Tesseract.createScheduler === 'function';
    const existing = isRealLib ? FAST_WORKERS.get(lang) : null;
    if (existing && existing.lib === Tesseract && existing.worker) {
      return { worker: existing.worker, pooled: true, entry: existing };
    }
    onProg(10, 'Đang tải dữ liệu ngôn ngữ (' + lang + ')…');
    const worker = await Tesseract.createWorker(lang, 1, {
      logger: m => {
        if (signal && signal.aborted) return;
        if (m && typeof m.progress === 'number' && /load|init/i.test(String(m.status || ''))) {
          onProg(10 + Math.round(m.progress * 20), 'Đang tải dữ liệu ngôn ngữ…');
        }
      }
    });
    if (isRealLib) {
      const entry = { lib: Tesseract, worker, lastPsm: '' };
      FAST_WORKERS.set(lang, entry);
      return { worker, pooled: true, entry };
    }
    return { worker, pooled: false, entry: { lib: Tesseract, worker, lastPsm: '' } };
  }

  async function ensureWorkerParams(entry, worker, psmVal) {
    if (typeof worker.setParameters !== 'function') return;
    if (entry && entry.lastPsm === psmVal) return;
    await worker.setParameters({ tessedit_pageseg_mode: psmVal, preserve_interword_spaces: '1', user_defined_dpi: '300' });
    if (entry) entry.lastPsm = psmVal;
  }

  async function dropFastWorker(lang, worker) {
    const existing = FAST_WORKERS.get(lang);
    if (existing && existing.worker === worker) FAST_WORKERS.delete(lang);
    if (worker && typeof worker.terminate === 'function') {
      try { await worker.terminate(); } catch (e) {}
    }
  }

  function scoreFastCandidate(txt, conf) {
    if (!txt) return -999;
    const words = txt.split(/\s+/).filter(Boolean);
    let cleanWords = 0, singleJunk = 0;
    for (const w of words) {
      const c = w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
      if (c.length >= 2 && /^[A-Za-zÀ-ỹ0-9]+$/.test(c)) cleanWords++;
      else if (c.length === 1 && !/[0-9aAàÀơƠởỞưƯ]/.test(c)) singleJunk++;
    }
    const noiseChars = (txt.match(/[|~^_`\\\[\]{}]/g) || []).length;
    return conf + cleanWords * 3.5 - singleJunk * 4 - noiseChars * 6;
  }

  async function runFastTier(images, opts) {
    const lang = opts.lang != null ? String(opts.lang) : 'vie';
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    const onProg = opts.onProg || (() => {});
    const signal = opts.signal;
    let Tesseract = null;
    try {
      Tesseract = (win.Tesseract && typeof win.Tesseract.createWorker === 'function')
        ? win.Tesseract
        : await win.TL.lib('tesseract');
    }
    catch (e) { if (e && typeof e.code === 'string') throw e; throw mkErr('network', (e && e.message) || 'tesseract'); }
    if (!Tesseract || typeof Tesseract.createWorker !== 'function') throw mkErr('network', 'Không khởi tạo được Tesseract');

    let worker = null, pooled = false, poolEntry = null;
    try {
      const acquired = await acquireFastWorker(Tesseract, lang, onProg, signal);
      worker = acquired.worker;
      pooled = acquired.pooled;
      poolEntry = acquired.entry;
      checkAbort(signal);
      const allLines = [], pageTexts = [], notes = [];
      for (let i = 0; i < images.length; i++) {
        checkAbort(signal);
        onProg(30 + Math.round((i / images.length) * 65), 'Đang đọc ảnh ' + (i + 1) + '/' + images.length + '…');
        let preRes = null, workCv = null;
        try {
          if (typeof preFn === 'function') {
            preRes = await preFn(images[i], Object.assign({ mode: 'fast', binarize: false }, opts.pre || {}));
            workCv = preRes.canvas;
          } else workCv = images[i];
          checkAbort(signal);
          let bestRes = null;
          const prof = resolveProfile(opts);
          const stripPrep = prepareFastStripCanvas(workCv, prof.fastUpscaleMinH);
          const fastCv = stripPrep.canvas;
          if (stripPrep.tooSmall) { pageTexts.push(''); continue; }
          try {
            const psmList = opts.psm ? [String(opts.psm)] : (stripPrep.isStrip ? ['7', '6'] : ['3', '6']);
            for (let p = 0; p < psmList.length; p++) {
              checkAbort(signal);
              await ensureWorkerParams(poolEntry, worker, psmList[p]);
              const r = await worker.recognize(fastCv, undefined, { blocks: true });
              const txt = String((r && r.data && r.data.text) || '').trim();
              const conf = (r && r.data && typeof r.data.confidence === 'number') ? r.data.confidence : (txt ? 60 : 0);
              const qScore = scoreFastCandidate(txt, conf);
              if (!bestRes || (qScore > bestRes.qScore && txt) || (!bestRes.text && txt)) bestRes = { raw: r, text: txt, conf, qScore };
              if (p === 0 && conf >= 58 && txt) break;
            }
            const isCellMode = String(opts.psm || '') === '7';
            const retryThr = isCellMode ? 42 : (prof.id === 'ultra' ? 66 : 58);
            if ((!bestRes || !bestRes.text || bestRes.conf < retryThr) && fastCv && fastCv.width >= 32 && fastCv.height >= 24 && !opts.skipContrastRetry) {
              const fastVariants = isCellMode ? ['contrast'] : (prof.id === 'ultra' ? ['clahe', 'sharpen', 'contrast'] : (prof.id === 'high' ? ['clahe', 'contrast'] : ['contrast']));
              for (const fv of fastVariants) {
                checkAbort(signal);
                const vCv = applyBoxVariant(fastCv, fv);
                try {
                  await ensureWorkerParams(poolEntry, worker, opts.psm ? String(opts.psm) : (stripPrep.isStrip ? '7' : '6'));
                  const rc = await worker.recognize(vCv, undefined, { blocks: true });
                  const cTxt = String((rc && rc.data && rc.data.text) || '').trim();
                  const cConf = (rc && rc.data && typeof rc.data.confidence === 'number') ? rc.data.confidence : (cTxt ? 55 : 0);
                  const cScore = scoreFastCandidate(cTxt, cConf);
                  if (cTxt && (!bestRes || !bestRes.text || cScore > bestRes.qScore + 2)) bestRes = { raw: rc, text: cTxt, conf: cConf, qScore: cScore };
                  if (bestRes && bestRes.conf >= 75) break;
                } catch (eCon) {} finally { if (vCv !== fastCv) freeCanvas(vCv); }
              }
            }
          } finally { if (stripPrep.created) freeCanvas(stripPrep.canvas); }
          pageTexts.push((bestRes && bestRes.text) || '');
          const extractTessLines = raw => {
            const d = raw && raw.data;
            if (!d) return [];
            if (Array.isArray(d.lines) && d.lines.length) return d.lines;
            const collected = [];
            if (Array.isArray(d.blocks)) {
              for (let bi = 0; bi < d.blocks.length; bi++) {
                const blk = d.blocks[bi];
                if (Array.isArray(blk && blk.paragraphs)) {
                  for (let pi = 0; pi < blk.paragraphs.length; pi++) {
                    const pr = blk.paragraphs[pi];
                    if (Array.isArray(pr && pr.lines)) collected.push.apply(collected, pr.lines);
                  }
                } else if (Array.isArray(blk && blk.lines)) {
                  collected.push.apply(collected, blk.lines);
                }
              }
            }
            return collected;
          };
          const rawLines = extractTessLines(bestRes && bestRes.raw);
          if (rawLines.length) {
            for (let k = 0; k < rawLines.length; k++) {
              const ln = rawLines[k], lt = String((ln && ln.text) || '').trim(); if (!lt) continue;
              const bb = ln.bbox || {};
              const rx0 = bb.x0 || 0, ry0 = bb.y0 || 0, rx1 = bb.x1 || 0, ry1 = bb.y1 || 0;
              let box;
              if (stripPrep.created && (rx1 > rx0 || ry1 > ry0)) {
                const sc = stripPrep.scale || 1, pad = stripPrep.pad || 0, trimB = stripPrep.trimB || 0;
                const x0 = Math.max(0, Math.round((rx0 - pad) / sc + trimB));
                const y0 = Math.max(0, Math.round((ry0 - pad) / sc + trimB));
                const x1 = Math.min(workCv.width, Math.round((rx1 - pad) / sc + trimB));
                const y1 = Math.min(workCv.height, Math.round((ry1 - pad) / sc + trimB));
                box = { x: x0, y: y0, w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0) };
              } else {
                box = { x: rx0, y: ry0, w: rx1 - rx0, h: ry1 - ry0 };
              }
              const lc = Math.max(0, Math.min(1, Number(ln.confidence != null ? ln.confidence : bestRes.conf) / 100));
              allLines.push({
                text: lt, box, conf: lc,
                charConf: Array.from(lt).map(() => lc),
                alts: [{ text: lt, score: 0 }],
                cropUrl: box.w > 0 && box.h > 0 ? cropLineThumbDataUrl(workCv, box) : null
              });
            }
          } else if (bestRes && bestRes.text) {
            const parts = bestRes.text.split(/\n+/).map(s => s.trim()).filter(Boolean);
            const totalW = Math.max(1, (workCv && workCv.width) || 320);
            const totalH = Math.max(1, (workCv && workCv.height) || 64);
            const sliceH = Math.max(12, Math.round(totalH / Math.max(1, parts.length)));
            parts.forEach((lt, idx) => {
              const cVal = (bestRes.conf || 0) / 100;
              const synBox = parts.length === 1
                ? { x: 0, y: 0, w: totalW, h: totalH }
                : { x: 0, y: Math.min(totalH - 1, Math.round((idx / parts.length) * totalH)), w: totalW, h: sliceH };
              allLines.push({
                text: lt, box: synBox, conf: cVal,
                charConf: Array.from(lt).map(() => cVal),
                alts: [{ text: lt, score: 0 }],
                cropUrl: workCv ? cropLineThumbDataUrl(workCv, synBox) : null
              });
            });
          }
        } finally { if (preRes && preRes.canvas) freeCanvas(preRes.canvas); }
        await yieldTick();
      }
      return { text: pageTexts.filter(Boolean).join('\n\n').trim(), pageTexts, lines: allLines, notes };
    } catch (e) {
      if (worker) await dropFastWorker(lang, worker);
      if (e && typeof e.code === 'string') throw e;
      if (isOomErr(e)) throw mkErr('too-large-for-device');
      throw mkErr('network', (e && e.message) || 'Lỗi Tesseract');
    } finally {
      if (!pooled && worker) {
        if (typeof worker.terminate === 'function') try { await worker.terminate(); } catch (e) {}
      }
    }
  }

  async function runStandardTier(images, opts) {
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    const onProg = opts.onProg || (() => {});
    const signal = opts.signal;
    const tStart = Date.now();
    const { ort, det, enc, dec, meta } = await ensureStandardModels(opts.modelBase, onProg, signal);
    const allLines = [], pageTexts = [], notes = [];
    for (let i = 0; i < images.length; i++) {
      checkAbort(signal);
      let preRes = null, workCv = null;
      try {
        if (typeof preFn === 'function') { preRes = await preFn(images[i], Object.assign({ mode: 'standard', binarize: false }, opts.pre || {})); workCv = preRes.canvas; }
        else workCv = images[i];
        checkAbort(signal);
        const prof = resolveProfile(opts);
        const detIn = prepareDetInput(workCv, prof.detMaxSide), detTensor = new ort.Tensor('float32', detIn.arr, [1, 3, detIn.ph, detIn.pw]);
        let detOut;
        try { detOut = await det.run({ x: detTensor }); }
        finally { disposeTensorSafe(detTensor); }
        const probTensor = detOut[(det.outputNames && det.outputNames[0]) || Object.keys(detOut)[0]];
        let boxes = extractDbBoxes(probTensor.data, detIn.pw, detIn.ph, detIn.rw, detIn.rh, detIn.scaleX, detIn.scaleY, workCv.width, workCv.height, notes, opts.detThr, workCv, prof.detBoxExpand);
        disposeTensorSafe(probTensor);
        if (!boxes.length) boxes = [{ x: 0, y: 0, w: workCv.width, h: workCv.height, score: 1 }];
        const pageLines = [];
        for (let b = 0; b < boxes.length; b++) {
          checkAbort(signal);
          onProg(52 + Math.round(((i + (b + 1) / boxes.length) / images.length) * 46), 'Đang đọc dòng ' + (b + 1) + '/' + boxes.length + '…');
          const rec = await readLineVietOcr(ort, enc, dec, meta, workCv, boxes[b], signal, opts, tStart);
          if (rec.text) { allLines.push(rec); pageLines.push(rec.text); }
          await yieldTick();
        }
        pageTexts.push(pageLines.join('\n'));
      } finally { if (preRes && preRes.canvas) freeCanvas(preRes.canvas); }
    }
    return { text: pageTexts.filter(Boolean).join('\n\n').trim(), pageTexts, lines: allLines, notes };
  }

  async function canvasToJpegBlob(cv) {
    return await new Promise((ok, no) => {
      if (cv.toBlob) cv.toBlob(b => (b ? ok(b) : no(new Error('toBlob-null'))), 'image/jpeg', 0.86);
      else {
        try {
          const b64 = cv.toDataURL('image/jpeg', 0.86).split(',')[1] || '', bin = atob(b64), u8 = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
          ok(new Blob([u8], { type: 'image/jpeg' }));
        } catch (e) { no(e); }
      }
    });
  }

  async function runAiTier(images, opts) {
    if (typeof opts.askVision !== 'function') throw mkErr('invalid', 'Chưa nối AI nhìn ảnh');
    if (typeof opts.confirm !== 'function') throw mkErr('invalid', 'Cần xác nhận trước khi gửi ảnh ra ngoài cho AI');
    if (!(await opts.confirm(images.length + ' ảnh'))) throw mkErr('invalid', 'Đã hủy gửi ảnh ra ngoài cho AI.');
    checkAbort(opts.signal);
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre, onProg = opts.onProg || (() => {}), blobs = [];
    for (let i = 0; i < images.length; i++) {
      checkAbort(opts.signal);
      onProg(10 + Math.round((i / images.length) * 30), 'Đang chuẩn bị ảnh gửi AI (' + (i + 1) + '/' + images.length + ')…');
      let preCv = null, scaledCv = null;
      try {
        if (typeof preFn === 'function') { const r = await preFn(images[i], Object.assign({ mode: 'ai', binarize: false, grayscale: false, illumination: false, sharpen: false }, opts.pre || {})); preCv = r.canvas; }
        else preCv = images[i];
        const long = Math.max(preCv.width, preCv.height);
        if (long > 1600) {
          const sc = 1600 / long, dw = Math.max(1, Math.round(preCv.width * sc)), dh = Math.max(1, Math.round(preCv.height * sc));
          scaledCv = doc.createElement('canvas'); scaledCv.width = dw; scaledCv.height = dh;
          const ctx = scaledCv.getContext('2d'); ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, dw, dh); ctx.drawImage(preCv, 0, 0, dw, dh);
          blobs.push(await canvasToJpegBlob(scaledCv));
        } else blobs.push(await canvasToJpegBlob(preCv));
      } finally { if (scaledCv) freeCanvas(scaledCv); if (preCv && preCv !== images[i]) freeCanvas(preCv); }
    }
    const texts = [], lines = [], totalBatches = Math.ceil(blobs.length / 2);
    let aiCalls = 0;
    for (let b = 0; b < blobs.length; b += 2) {
      checkAbort(opts.signal);
      const batchIdx = Math.floor(b / 2) + 1;
      onProg(40 + Math.round((batchIdx / Math.max(1, totalBatches)) * 55), 'Đang gửi AI đọc chữ viết tay (' + batchIdx + '/' + totalBatches + ')…');
      aiCalls++;
      const ans = String((await opts.askVision(blobs.slice(b, b + 2), opts.prompt || VISION_PROMPT)) || '').trim();
      if (ans) { texts.push(ans); ans.split(/\n+/).forEach(l => { if (l.trim()) lines.push({ text: l.trim(), box: null, conf: 0.9, charConf: [], alts: [] }); }); }
    }
    return { text: texts.join('\n\n').trim(), pageTexts: texts, lines, aiCalls, notes: ['Đã dùng AI nhìn ảnh (ảnh được gửi ra ngoài sau khi xác nhận).'] };
  }

  async function canvasToDistilledDataUrl(cv) {
    const long = Math.max(cv.width, cv.height);
    const mime = (cv.height > 64 || cv.width > 220) ? 'image/jpeg' : 'image/png';
    if (long <= 2000) return { dataUrl: cv.toDataURL(mime, 0.92), scale: 1 };
    const sc = 2000 / long;
    const dw = Math.max(1, Math.round(cv.width * sc));
    const dh = Math.max(1, Math.round(cv.height * sc));
    const tmp = doc.createElement('canvas');
    tmp.width = dw; tmp.height = dh;
    try {
      const ctx = tmp.getContext('2d');
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, dw, dh);
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(cv, 0, 0, dw, dh);
      return { dataUrl: tmp.toDataURL(mime, 0.92), scale: sc };
    } finally { freeCanvas(tmp); }
  }

  async function runDistilledTier(images, opts) {
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    const onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {};
    const signal = opts.signal;
    const prof = resolveProfile(opts);
    const beam = opts.beam != null ? Math.min(4, Math.max(1, Number(opts.beam) || 4)) : Math.min(4, prof.beam);
    const allLines = [], pageTexts = [], notes = [];
    for (let i = 0; i < images.length; i++) {
      checkAbort(signal);
      onProg(15 + Math.round((i / images.length) * 75), 'Đang chạy mô hình chưng cất ONNX + LM (' + (i + 1) + '/' + images.length + ')…');
      let preRes = null, workCv = null;
      try {
        if (typeof preFn === 'function') {
          preRes = await preFn(images[i], Object.assign({ mode: 'standard', binarize: false, grayscale: false, illumination: false }, opts.pre || {}));
          workCv = preRes.canvas;
        } else workCv = images[i];
        checkAbort(signal);
        const enc = await canvasToDistilledDataUrl(workCv);
        const imageBase64 = enc.dataUrl;
        const sc = enc.scale || 1;
        let resp;
        try {
          resp = await fetch('/api/local-ocr', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              imageBase64,
              model: opts.localModel || 'auto',
              beam,
              maxSide: prof.detMaxSide
            }),
            signal
          });
        } catch (netErr) {
          if (signal && signal.aborted) { const ab = mkErr('invalid', 'Đã hủy xử lý.'); ab.aborted = true; throw ab; }
          throw mkErr('network', 'Không kết nối được /api/local-ocr');
        }
        if (!resp || !resp.ok) {
          const errJson = await resp.json().catch(() => ({}));
          throw mkErr('network', (errJson && errJson.error) || ('Lỗi /api/local-ocr (' + (resp && resp.status) + ')'));
        }
        const data = await resp.json();
        pageTexts.push((data && data.text) || '');
        if (data && data.modelUsed && i === 0) notes.push('Mô hình chưng cất: ' + data.modelUsed);
        if (data && Array.isArray(data.lines)) {
          for (let li = 0; li < data.lines.length; li++) {
            const dl = data.lines[li];
            let box = dl.box ? Object.assign({}, dl.box) : null;
            if (box && sc !== 1) {
              box = {
                x: Math.round(box.x / sc),
                y: Math.round(box.y / sc),
                w: Math.max(1, Math.round(box.w / sc)),
                h: Math.max(1, Math.round(box.h / sc))
              };
            }
            const cropUrl = box && workCv ? cropLineThumbDataUrl(workCv, box) : null;
            allLines.push(Object.assign({}, dl, { box, pageIndex: i, cropUrl }));
          }
        }
      } finally { if (preRes && preRes.canvas) freeCanvas(preRes.canvas); }
      await yieldTick();
    }
    return { text: pageTexts.filter(Boolean).join('\n\n').trim(), pageTexts, lines: allLines, notes };
  }

  const VI_DIA_CHAR_RE = /[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/i;
  function normConf01(c) {
    const n = Number(c);
    if (!isFinite(n)) return 0.7;
    return n > 1 ? Math.max(0, Math.min(1, n / 100)) : Math.max(0, Math.min(1, n));
  }
  function stripTokPunct(tok) {
    const m = /^([("'“‘\[{<]*)(.+?)([.,;:!?)"'”’\]}>…]*)$/.exec(String(tok || ''));
    return m ? { lead: m[1], core: m[2], trail: m[3] } : null;
  }
  function countPhraseHitsWithLM(text) {
    const words = normText(text).toLowerCase().split(/\s+/).map(w => w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, ''));
    const seenBg = new Set(), seenTg = new Set();
    let hits = 0;
    for (let i = 0; i < words.length; i++) {
      if (!words[i]) continue;
      if (i + 1 < words.length && words[i + 1]) {
        const bg = words[i] + ' ' + words[i + 1];
        if (!seenBg.has(bg) && VI_BIGRAMS.has(bg)) { seenBg.add(bg); hits += 1; }
      }
      if (i + 2 < words.length && words[i + 1] && words[i + 2]) {
        const tg = words[i] + ' ' + words[i + 1] + ' ' + words[i + 2];
        if (!seenTg.has(tg) && VI_TRIGRAMS.has(tg)) { seenTg.add(tg); hits += 1.5; }
      }
    }
    return hits;
  }
  function scoreOcrLineWithLM(lineStr, conf, dict, enLex) {
    const norm = normText(lineStr);
    if (!norm) return -999;
    const toks = norm.split(/\s+/);
    const seenCores = new Set();
    let viDia = 0, viPlain = 0, enW = 0, sciNum = 0, oov = 0, junk = 0, chemErr = 0;
    for (let i = 0; i < toks.length; i++) {
      const tok = toks[i];
      if (tok === '[?]') { junk += 2; continue; }
      const info = stripTokPunct(tok);
      if (!info || !info.core) { if (/[|~^_`\\{}\[\]]/.test(tok)) junk++; continue; }
      const core = info.core, low = core.toLowerCase();
      if (/[|~^_`\\]/.test(core)) { junk++; continue; }
      const cf = tryChemMathFix(core);
      if (cf && cf !== core) chemErr++;
      if (/^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(core) || isProtectedScientificToken(core) || (/[A-Za-z]/.test(core) && /\d/.test(core))) {
        if (!seenCores.has(low)) { seenCores.add(low); sciNum++; }
        continue;
      }
      if (core.length === 1) {
        if (!/[0-9aAiIyYoOàáảãạơớờởỡợưứừửữựÀÁẢÃẠ]/i.test(core)) junk++;
        else if (!seenCores.has(low)) { seenCores.add(low); viPlain += 0.3; }
        continue;
      }
      if (!/^[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+$/.test(core)) { junk += 0.8; continue; }
      const isDup = seenCores.has(low);
      seenCores.add(low);
      if (VI_DIA_CHAR_RE.test(core)) {
        if (!dict || dict.has(low)) { if (!isDup) viDia++; }
        else oov++;
      } else if (isEnglishWord(core, enLex)) {
        if (!isDup) enW++;
      } else if (dict && dict.has(low)) {
        if (!isDup) viPlain++;
      } else oov++;
    }
    const stutters = countLineStutters(norm);
    const phraseHits = countPhraseHitsWithLM(norm);
    const c01 = normConf01(conf);
    return viDia * 2.2 + viPlain * 0.9 + enW * 1.6 + sciNum * 1.6 + phraseHits * 2.6 + (c01 - 0.55) * 4.2 - oov * 2.2 - chemErr * 1.8 - junk * 2.5 - stutters * 3.8;
  }
  function countLineStutters(normLine) {
    const words = normText(normLine).toLowerCase().split(/\s+/).map(w => w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '')).filter(Boolean);
    if (words.length < 2) return 0;
    let stutters = 0;
    for (let i = 1; i < words.length; i++) {
      if (words[i].length >= 2 && words[i] === words[i - 1] && !/^\d+$/.test(words[i])) stutters += 1;
    }
    const seenBg = new Map();
    for (let i = 0; i + 1 < words.length; i++) {
      const bg = words[i] + ' ' + words[i + 1];
      const prevIdx = seenBg.get(bg);
      if (prevIdx != null && i - prevIdx <= 4 && !/^\d/.test(words[i])) stutters += 1.2;
      seenBg.set(bg, i);
    }
    if (words.length <= 12) {
      const seenIdx = new Map();
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        if (w.length < 3 || /^\d+$/.test(w)) continue;
        const p = seenIdx.get(w);
        if (p != null && i - p >= 2 && i - p <= 4) stutters += 0.85;
        seenIdx.set(w, i);
      }
    }
    return stutters;
  }
  const MATH_OP_RE = /(?:\/\/|<=|>=|!=|[<>≤≥≠±=×÷∈∉⊂⊃∪∩∠⊥∥°πΔ])/;
  function hasCleanMathOrGeomSyntax(tok) {
    if (MATH_OP_RE.test(tok)) return true;
    if (/^[A-Z](?:\.[A-Z'0-9]{2,8}|[A-Z'0-9]{1,7})$/.test(tok)) return true;
    return false;
  }
  function looksCorruptedMathCollapse(tok, altTok) {
    if (/^[A-Z]{2}[IL|\/\\][A-Z]{2}$/.test(tok) && MATH_OP_RE.test(altTok)) return true;
    if (/^[A-Z]{4,8}$/.test(tok) && /[<>≤≥≠=]|\/\//.test(altTok)) return true;
    return false;
  }
  function pickAlignedTokPair(tokA, tokB, prevW, nextWA, nextWB, confA, confB, dict, enLex) {
    if (tokA === tokB) return tokA;
    const pa = stripTokPunct(tokA), pb = stripTokPunct(tokB);
    if (!pa || !pb) {
      if (MATH_OP_RE.test(tokA) && !MATH_OP_RE.test(tokB)) return tokA;
      if (MATH_OP_RE.test(tokB) && !MATH_OP_RE.test(tokA)) return tokB;
      return confA >= confB ? tokA : tokB;
    }
    const coreA = tryChemMathFix(pa.core) || pa.core;
    const coreB = tryChemMathFix(pb.core) || pb.core;
    const lowA = coreA.toLowerCase(), lowB = coreB.toLowerCase();
    const outA = pa.lead + coreA + pa.trail, outB = pb.lead + coreB + pb.trail;
    if (looksCorruptedMathCollapse(coreB, tokA) || (hasCleanMathOrGeomSyntax(tokA) && !hasCleanMathOrGeomSyntax(tokB) && (!dict || !dict.has(lowB)))) return outA;
    if (looksCorruptedMathCollapse(coreA, tokB) || (hasCleanMathOrGeomSyntax(tokB) && !hasCleanMathOrGeomSyntax(tokA) && (!dict || !dict.has(lowA)))) return outB;
    const sciA = isProtectedScientificToken(coreA) || /^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(coreA) || (/[A-Za-z]/.test(coreA) && /\d/.test(coreA));
    const sciB = isProtectedScientificToken(coreB) || /^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(coreB) || (/[A-Za-z]/.test(coreB) && /\d/.test(coreB));
    if (sciA && !sciB) return outA;
    if (sciB && !sciA) return outB;
    const enA = /^[A-Za-z]+$/.test(coreA) && isEnglishWord(coreA, enLex);
    const enB = /^[A-Za-z]+$/.test(coreB) && isEnglishWord(coreB, enLex);
    if (enA && !enB) return outA;
    if (enB && !enA) return outB;
    const baseSame = stripViDau(lowA) === stripViDau(lowB);
    const viDiaA = VI_DIA_CHAR_RE.test(coreA) && (!dict || dict.has(lowA));
    const viDiaB = VI_DIA_CHAR_RE.test(coreB) && (!dict || dict.has(lowB));
    if (baseSame) {
      if (viDiaB && !viDiaA && !enA) return outB;
      if (viDiaA && !viDiaB && !enB) return outA;
    }
    let sA = (confA - 0.5) * 1.2, sB = (confB - 0.5) * 1.2;
    if ((dict && dict.has(lowA)) || enA || sciA) sA += 1.5; else sA -= 1.2;
    if ((dict && dict.has(lowB)) || enB || sciB) sB += 1.5; else sB -= 1.2;
    if (viDiaA) sA += 0.35;
    if (viDiaB) sB += 0.35;
    if (prevW && VI_BIGRAMS.has(prevW + ' ' + lowA)) sA += 1.8;
    if (prevW && VI_BIGRAMS.has(prevW + ' ' + lowB)) sB += 1.8;
    if (nextWA && VI_BIGRAMS.has(lowA + ' ' + nextWA)) sA += 1.4;
    if (nextWB && VI_BIGRAMS.has(lowB + ' ' + nextWB)) sB += 1.4;
    return sB > sA + 0.05 ? outB : outA;
  }
  function hasBoxRect(b) { return Boolean(b && b.w > 0 && b.h > 0); }
  function linesMatchGeomOrLex(a, b) {
    if (hasBoxRect(a.box) && hasBoxRect(b.box)) {
      const ba = a.box, bb = b.box;
      const yOv = Math.min(ba.y + ba.h, bb.y + bb.h) - Math.max(ba.y, bb.y);
      const minH = Math.max(1, Math.min(ba.h, bb.h));
      const cyDiff = Math.abs((ba.y + ba.h / 2) - (bb.y + bb.h / 2));
      if (yOv < minH * 0.25 && cyDiff > Math.max(10, minH * 0.72)) return false;
      const xOv = Math.min(ba.x + ba.w, bb.x + bb.w) - Math.max(ba.x, bb.x);
      return xOv > -4;
    }
    const wa = new Set(normText(stripViDau(String(a.text || '').toLowerCase())).split(/\s+/).filter(Boolean));
    const wb = new Set(normText(stripViDau(String(b.text || '').toLowerCase())).split(/\s+/).filter(Boolean));
    if (!wa.size || !wb.size) return false;
    let common = 0;
    for (const w of wa) if (wb.has(w)) common++;
    if (common / Math.max(wa.size, wb.size) >= 0.4) return true;
    return Math.min(wa.size, wb.size) >= 2 && (common / Math.min(wa.size, wb.size)) >= 0.65;
  }
  function overlapsExistingLine(cand, emitted) {
    if (!hasBoxRect(cand && cand.box)) return false;
    const cb = cand.box;
    for (let i = 0; i < emitted.length; i++) {
      const eb = emitted[i] && emitted[i].box;
      if (!hasBoxRect(eb)) continue;
      const yOv = Math.min(cb.y + cb.h, eb.y + eb.h) - Math.max(cb.y, eb.y);
      const xOv = Math.min(cb.x + cb.w, eb.x + eb.w) - Math.max(cb.x, eb.x);
      if (yOv <= 0 || xOv <= 0) continue;
      const minH = Math.max(1, Math.min(cb.h, eb.h));
      const minW = Math.max(1, Math.min(cb.w, eb.w));
      if (yOv >= minH * 0.45 && xOv >= minW * 0.45) return true;
    }
    return false;
  }
  function mergeEngineGroupLines(group, defaultVia) {
    const sortedRaw = group.slice().sort((a, b) => ((a.box && a.box.x) || 0) - ((b.box && b.box.x) || 0));
    const sorted = [];
    for (let i = 0; i < sortedRaw.length; i++) {
      const cand = sortedRaw[i];
      const candNorm = stripViDau(normText(cand.text).toLowerCase());
      let subsumed = false;
      for (let k = 0; k < sorted.length; k++) {
        const kept = sorted[k];
        if (!hasBoxRect(cand.box) || !hasBoxRect(kept.box)) continue;
        const yOv = Math.min(cand.box.y + cand.box.h, kept.box.y + kept.box.h) - Math.max(cand.box.y, kept.box.y);
        const xOv = Math.min(cand.box.x + cand.box.w, kept.box.x + kept.box.w) - Math.max(cand.box.x, kept.box.x);
        const minH = Math.min(cand.box.h, kept.box.h);
        const geomSub = yOv >= minH * 0.45 && xOv >= Math.min(cand.box.w, kept.box.w) * 0.35;
        const keptNorm = stripViDau(normText(kept.text).toLowerCase());
        const lexSub = yOv >= minH * 0.35 && xOv >= -12 && Math.min(candNorm.length, keptNorm.length) >= 4 && (candNorm.includes(keptNorm) || keptNorm.includes(candNorm));
        if (geomSub || lexSub) {
          const candSc = normText(cand.text).length * (normConf01(cand.conf) + 0.1);
          const keptSc = normText(kept.text).length * (normConf01(kept.conf) + 0.1);
          if (candSc > keptSc && (cand.box.w >= kept.box.w * 0.80 || candNorm.length > keptNorm.length + 2)) sorted[k] = cand;
          subsumed = true;
          break;
        }
      }
      if (!subsumed) sorted.push(cand);
    }
    const text = stitchTexts(sorted.map(x => normText(x.text)).filter(Boolean));
    const conf = sorted.reduce((s, x) => s + normConf01(x.conf), 0) / Math.max(1, sorted.length);
    let uBox = null;
    for (let i = 0; i < sorted.length; i++) {
      const b = sorted[i].box;
      if (!hasBoxRect(b)) continue;
      if (!uBox) uBox = { x: b.x, y: b.y, w: b.w, h: b.h };
      else {
        const x0 = Math.min(uBox.x, b.x), y0 = Math.min(uBox.y, b.y);
        const x1 = Math.max(uBox.x + uBox.w, b.x + b.w), y1 = Math.max(uBox.y + uBox.h, b.y + b.h);
        uBox = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
      }
    }
    const alts = [];
    for (let i = 0; i < sorted.length; i++) if (Array.isArray(sorted[i].alts)) alts.push.apply(alts, sorted[i].alts);
    return {
      text, conf, box: uBox, alts: alts.slice(0, 6),
      via: (sorted[0] && sorted[0].via) || defaultVia,
      cropUrl: (sorted[0] && sorted[0].cropUrl) || null,
      lang: sorted[0] && sorted[0].lang,
      pageIndex: sorted[0] && sorted[0].pageIndex
    };
  }
  function fuseAlignedPair(candA, candB, dict, enLex) {
    const txtA = normText(candA.text), txtB = normText(candB.text);
    const confA = normConf01(candA.conf), confB = normConf01(candB.conf);
    if (!txtA && !txtB) return { text: '', conf: 0, via: 'empty', fusedByTokens: false };
    if (!txtA) return { text: txtB, conf: confB, via: candB.via || 'distilled', fusedByTokens: false };
    if (!txtB) return { text: txtA, conf: confA, via: candA.via || 'v3', fusedByTokens: false };
    const scoreA = scoreOcrLineWithLM(txtA, confA, dict, enLex);
    const scoreB = scoreOcrLineWithLM(txtB, confB, dict, enLex);
    const wordsA = txtA.split(/\s+/), wordsB = txtB.split(/\s+/);
    const stutA = countLineStutters(txtA), stutB = countLineStutters(txtB);
    const exA = wordsA.length >= 3 && wordsB.length >= 3 ? Math.max(0, wordsA.length - wordsB.length - 1) : 0;
    const exB = wordsA.length >= 3 && wordsB.length >= 3 ? Math.max(0, wordsB.length - wordsA.length - 1) : 0;
    const yrsA = txtA.match(/\b19[6-9]\d\b/g) || [], yrsB = txtB.match(/\b19[6-9]\d\b/g) || [];
    const phYrA = yrsA.filter(y => !txtB.includes(y)).length, phYrB = yrsB.filter(y => !txtA.includes(y)).length;
    const adjA = scoreA - exA * 1.9 - phYrA * 6.5 - (stutA > 0 ? 4.5 * stutA : 0);
    const adjB = scoreB - exB * 1.9 - phYrB * 6.5 - (stutB > 0 ? 4.5 * stutB : 0);
    if (candB.via === 'vudang449-fp16-distilled' && adjA < adjB - 2.5) {
      return { text: txtB, conf: confB, via: candB.via, fusedByTokens: false };
    }
    let bestText = adjB > adjA ? txtB : txtA;
    let bestConf = adjB > adjA ? confB : confA;
    let bestVia = adjB > adjA ? (candB.via || 'distilled') : (candA.via || 'v3');
    let bestScore = Math.max(adjA, adjB), fusedByTokens = false;
    const baseSim = cer(stripViDau(txtA.toLowerCase()), stripViDau(txtB.toLowerCase()));
    if (wordsA.length === wordsB.length && wordsA.length >= 2 && baseSim <= 0.42) {
      const merged = [];
      for (let i = 0; i < wordsA.length; i++) {
        const pInfo = i > 0 ? stripTokPunct(merged[i - 1]) : null;
        const prevW = pInfo && !/[.,;:!?]$/.test(pInfo.trail) ? pInfo.core.toLowerCase() : '';
        const nA = i + 1 < wordsA.length ? stripTokPunct(wordsA[i + 1]) : null;
        const nB = i + 1 < wordsB.length ? stripTokPunct(wordsB[i + 1]) : null;
        merged.push(pickAlignedTokPair(wordsA[i], wordsB[i], prevW, nA ? nA.core.toLowerCase() : '', nB ? nB.core.toLowerCase() : '', confA, confB, dict, enLex));
      }
      const mergedStr = normText(merged.join(' '));
      const mergedScore = scoreOcrLineWithLM(mergedStr, Math.max(confA, confB), dict, enLex);
      if (mergedStr && mergedScore >= bestScore - 0.05) {
        bestText = mergedStr;
        bestConf = Math.min(0.99, Math.max(confA, confB) + (mergedStr !== txtA && mergedStr !== txtB ? 0.03 : 0));
        bestVia = 'combined-token';
        bestScore = mergedScore;
        fusedByTokens = true;
      }
    }
    return { text: bestText, conf: bestConf, via: bestVia, fusedByTokens };
  }
  async function fuseEngineOutputs(v3Lines, distLines, opts) {
    opts = opts || {};
    const [dict] = await Promise.all([loadSyllables(opts), loadDistilledLM(opts)]);
    const enLex = opts.enDict instanceof Set ? opts.enDict : EN_LEX;
    const cleanV3 = (v3Lines || []).filter(l => normText(l && l.text).length > 0);
    const cleanDist = (distLines || []).filter(l => normText(l && l.text).length > 0);
    if (!cleanV3.length && !cleanDist.length) return { text: '', lines: [], stats: { matched: 0, fromV3Only: 0, fromDistOnly: 0, fusedTokens: 0 } };

    const usedV3 = new Uint8Array(cleanV3.length), usedDist = new Uint8Array(cleanDist.length), out = [];
    let matched = 0, fromV3Only = 0, fromDistOnly = 0, fusedTokens = 0;

    for (let i = 0; i < cleanV3.length; i++) {
      if (usedV3[i]) continue;
      const gV3 = [i], gDist = [];
      usedV3[i] = 1;
      let expanded = true;
      while (expanded) {
        expanded = false;
        for (let a = 0; a < gV3.length; a++) {
          for (let dj = 0; dj < cleanDist.length; dj++) {
            if (!usedDist[dj] && linesMatchGeomOrLex(cleanV3[gV3[a]], cleanDist[dj])) {
              usedDist[dj] = 1; gDist.push(dj); expanded = true;
            }
          }
        }
        for (let b = 0; b < gDist.length; b++) {
          for (let vi = 0; vi < cleanV3.length; vi++) {
            if (!usedV3[vi] && linesMatchGeomOrLex(cleanV3[vi], cleanDist[gDist[b]])) {
              usedV3[vi] = 1; gV3.push(vi); expanded = true;
            }
          }
        }
      }
      if (gDist.length > 0) {
        const mV3 = mergeEngineGroupLines(gV3.map(idx => cleanV3[idx]), 'v3');
        const mDist = mergeEngineGroupLines(gDist.map(idx => cleanDist[idx]), 'distilled');
        const fused = fuseAlignedPair(mV3, mDist, dict, enLex);
        matched++;
        if (fused.fusedByTokens) fusedTokens++;
        if (fused.text) {
          out.push({
            text: fused.text, conf: fused.conf, box: mDist.box || mV3.box,
            alts: (mDist.alts || []).concat(mV3.alts || []).slice(0, 4),
            via: fused.via, cropUrl: mDist.cropUrl || mV3.cropUrl || null,
            lang: mV3.lang || mDist.lang, pageIndex: mV3.pageIndex != null ? mV3.pageIndex : mDist.pageIndex
          });
        }
      } else {
        const c = cleanV3[i], t = normText(c.text);
        if (!overlapsExistingLine(c, out) && t.length >= 2 && (scoreOcrLineWithLM(t, c.conf, dict, enLex) >= -0.6 || (normConf01(c.conf) >= 0.78 && /[A-Za-zÀ-ỹ0-9]{2,}/.test(t)))) {
          fromV3Only++;
          out.push(Object.assign({}, c, { text: t, conf: normConf01(c.conf), via: c.via || 'v3-only' }));
        }
      }
    }
    for (let dj = 0; dj < cleanDist.length; dj++) {
      if (usedDist[dj]) continue;
      const c = cleanDist[dj], t = normText(c.text);
      if (!overlapsExistingLine(c, out) && t.length >= 2 && (scoreOcrLineWithLM(t, c.conf, dict, enLex) >= -0.6 || (normConf01(c.conf) >= 0.78 && /[A-Za-zÀ-ỹ0-9]{2,}/.test(t)))) {
        fromDistOnly++;
        out.push(Object.assign({}, c, { text: t, conf: normConf01(c.conf), via: c.via || 'distilled-only' }));
      }
    }
    out.sort((a, b) => {
      const pa = a.pageIndex != null ? a.pageIndex : 0, pb = b.pageIndex != null ? b.pageIndex : 0;
      if (pa !== pb) return pa - pb;
      if (hasBoxRect(a.box) && hasBoxRect(b.box)) {
        const minH = Math.max(1, Math.min(a.box.h, b.box.h));
        const cyA = a.box.y + a.box.h / 2, cyB = b.box.y + b.box.h / 2;
        if (Math.abs(cyA - cyB) > minH * 0.55) return cyA - cyB;
        return a.box.x - b.box.x;
      }
      return 0;
    });

    const rawJoined = out.map(l => l.text).filter(Boolean).join('\n').trim();
    if (!rawJoined) return { text: '', lines: out, stats: { matched, fromV3Only, fromDistOnly, fusedTokens } };
    try {
      const fx = await fixV3(rawJoined, { lines: out, autoApply: true, syllables: dict, enDict: enLex, distilled: opts.distilled, distilledUrl: opts.distilledUrl });
      const fixedLines = String(fx.text || rawJoined).split('\n');
      if (fixedLines.length === out.length) {
        for (let k = 0; k < out.length; k++) out[k].text = fixedLines[k];
      }
      return { text: fx.text || rawJoined, lines: out, stats: { matched, fromV3Only, fromDistOnly, fusedTokens } };
    } catch (_e) {
      return { text: rawJoined, lines: out, stats: { matched, fromV3Only, fromDistOnly, fusedTokens } };
    }
  }

  async function runCombinedTier(images, opts) {
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    const onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {};
    const signal = opts.signal;
    const v3BaseTier = opts.v3Tier === 'standard' ? 'standard' : 'fast';
    const noPre = { trim: false, deskew: false, autoRotate: false, invertDarkBg: false, removeLines: false, binarize: false, grayscale: false, illumination: false };
    const allLines = [], pageTexts = [], notes = [];
    let totalMatched = 0, totalFusedTokens = 0, distFallbackCount = 0;

    for (let i = 0; i < images.length; i++) {
      checkAbort(signal);
      onProg(10 + Math.round((i / images.length) * 80), 'Đang chạy hợp nhất Dobai v3 + Chưng cất ONNX (' + (i + 1) + '/' + images.length + ')…');
      let preRes = null, workCv = null;
      try {
        if (typeof preFn === 'function') {
          preRes = await preFn(images[i], Object.assign({ mode: 'standard', binarize: false, grayscale: false, illumination: false }, opts.pre || {}));
          workCv = preRes.canvas;
        } else workCv = images[i];
        checkAbort(signal);

        const v3Task = (v3BaseTier === 'standard'
          ? runStandardTier([workCv], Object.assign({}, opts, { pre: noPre, onProg: () => {} }))
          : runFastTier([workCv], Object.assign({}, opts, { pre: noPre, onProg: () => {} }))
        ).then(r => ({ ok: true, res: r })).catch(e => { if (e && e.aborted) throw e; return { ok: false, err: e }; });

        const distTask = runDistilledTier([workCv], Object.assign({}, opts, { pre: noPre, onProg: () => {} }))
          .then(r => ({ ok: true, res: r })).catch(e => { if (e && e.aborted) throw e; return { ok: false, err: e }; });

        const [v3Out, distOut] = await Promise.all([v3Task, distTask]);
        checkAbort(signal);

        if (!v3Out.ok && !distOut.ok) {
          throw v3Out.err || distOut.err || mkErr('network', 'Cả hai động cơ v3 và Chưng cất đều lỗi.');
        }

        const v3Lines = (v3Out.ok && v3Out.res && v3Out.res.lines) ? v3Out.res.lines : [];
        const distLines = (distOut.ok && distOut.res && distOut.res.lines) ? distOut.res.lines : [];
        if (!distOut.ok) distFallbackCount++;

        const fused = await fuseEngineOutputs(v3Lines, distLines, opts);
        totalMatched += fused.stats.matched;
        totalFusedTokens += fused.stats.fusedTokens;

        const pageTxt = fused.text || ((distOut.ok && distOut.res && distOut.res.text) || (v3Out.ok && v3Out.res && v3Out.res.text) || '');
        pageTexts.push(pageTxt);
        fused.lines.forEach(ln => allLines.push(Object.assign({}, ln, { pageIndex: i })));
        if (i === 0 && distOut.ok && distOut.res && Array.isArray(distOut.res.notes)) {
          notes.push.apply(notes, distOut.res.notes);
        }
      } finally { if (preRes && preRes.canvas) freeCanvas(preRes.canvas); }
      await yieldTick();
    }

    if (distFallbackCount > 0) {
      notes.push('Không kết nối được /api/local-ocr — Hợp nhất tự dự phòng dùng Dobai v3 (' + v3BaseTier + ').');
    } else {
      notes.unshift('Hợp nhất Dobai v3 (' + v3BaseTier + ') + Chưng cất ONNX + LM (khớp ' + totalMatched + ' dòng, trộn ' + totalFusedTokens + ' dòng theo từ).');
    }
    return { text: pageTexts.filter(Boolean).join('\n\n').trim(), pageTexts, lines: allLines, notes };
  }

  async function runV3(source, opts) {
    opts = opts || {}; const t0 = Date.now();
    const list = Array.isArray(opts.pages) && opts.pages.length ? opts.pages : (Array.isArray(source) ? source : (source != null ? [source] : []));
    if (!list.length) throw mkErr('empty', 'Chưa có ảnh nào để OCR.');
    checkAbort(opts.signal);
    const ocr2 = win.LIBX && win.LIBX.ocr2;
    if (opts.mode === 'super' && ocr2 && typeof ocr2._runSuper === 'function') {
      return await ocr2._runSuper(list, opts);
    }
    let tier = opts.tier;
    if (tier == null || tier === '') tier = (await hasModelCache(opts.modelBase)) ? 'standard' : 'fast';
    if (tier === 'hybrid' && ocr2 && typeof ocr2._runHybrid === 'function') {
      return await ocr2._runHybrid(list, opts);
    }
    if (tier !== 'fast' && tier !== 'standard' && tier !== 'distilled' && tier !== 'combined' && tier !== 'ai') throw mkErr('invalid', 'Mức OCR không hợp lệ: ' + tier);
    const onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {};
    let res;
    if (tier === 'combined') {
      res = await runCombinedTier(list, Object.assign({}, opts, { onProg }));
    } else if (tier === 'distilled') {
      try {
        res = await runDistilledTier(list, Object.assign({}, opts, { onProg }));
      } catch (e) {
        if (e && e.aborted) throw e;
        onProg(20, 'Máy chủ ONNX chưa sẵn sàng — chuyển dự phòng sang Tesseract…');
        res = await runFastTier(list, Object.assign({}, opts, { onProg }));
        res.notes = (res.notes || []).concat(['Không gọi được /api/local-ocr (' + ((e && e.message) || e) + ') — đã dùng tầng Nhanh.']);
        return { text: res.text, pageTexts: res.pageTexts || [], lines: res.lines, notes: res.notes, tier: 'fast', fallbackFrom: 'distilled', elapsedMs: Date.now() - t0 };
      }
    } else if (tier === 'standard') {
      try { res = await runStandardTier(list, Object.assign({}, opts, { onProg })); }
      catch (e) {
        if (e && e.aborted) throw e;
        if (isOomErr(e)) {
          await releaseSessions();
          onProg(15, 'Thiếu bộ nhớ cho mức Chuẩn — chuyển sang mức Nhanh…');
          res = await runFastTier(list, Object.assign({}, opts, { onProg }));
          res.notes = (res.notes || []).concat(['Thiết bị thiếu bộ nhớ cho mức Chuẩn — đã tự chuyển sang mức Nhanh.']);
          return { text: res.text, pageTexts: res.pageTexts || [], lines: res.lines, notes: res.notes, tier: 'fast', fallbackFrom: 'standard', elapsedMs: Date.now() - t0 };
        }
        throw e;
      }
    } else if (tier === 'ai') res = await runAiTier(list, Object.assign({}, opts, { onProg }));
    else res = await runFastTier(list, Object.assign({}, opts, { onProg }));
    return { text: res.text, pageTexts: res.pageTexts || [], lines: res.lines || [], notes: res.notes || [], tier, aiCalls: res.aiCalls || 0, elapsedMs: Date.now() - t0 };
  }

  /* ================= 1C. HẬU XỬ LÝ NGỮ CẢNH (ocr-post v3) ================= */
  let DICT_CACHE = null, DICT_PROM = null;
  const IDX_CACHE = new WeakMap();
  const EN_LEX = new Set([
    'the','be','to','of','and','a','in','that','have','i','it','for','not','on','with','he','as','you','do','at',
    'this','but','his','by','from','they','we','say','her','she','or','an','will','my','one','all','would','there',
    'their','what','so','up','out','if','about','who','get','which','go','me','when','make','can','like','time','no',
    'just','him','know','take','people','into','year','your','good','some','could','them','see','other','than','then',
    'now','look','only','come','its','over','think','also','back','after','use','two','how','our','work','first','well',
    'way','even','new','want','because','any','these','give','day','most','us','hello','teacher','student','school',
    'class','book','read','write','learn','english','lesson','test','exam','question','answer','unit','page','table',
    'figure','math','physics','chemistry','acid','base','salt','water','solution','molecule','atom','electron','proton',
    'sin','cos','tan','cot','log','lim','max','min','cat','hat','hot','pen','are','is','was','were','been','has','had',
    'does','did','should','may','might','must','shall','word','words','sentence','paragraph','text','image','file',
    'model','true','false','check','choose','correct','complete','following','below','above','between','under','each',
    'every','both','more','many','much','such','same','different','important','example','number','line','point',
    'triangle','angle','circle','square','area','volume','function','graph','equation','radian','cosine','sine',
    'tangent','cotangent','amplitude','wavelength','velocity','acceleration','momentum','harmonic','oscillation',
    'equilibrium','concentration','electrolyte','titration','reaction','catalyst','pyramid','pentagon','tetrahedron',
    'decoder','encoder','attention','softmax','linear','embedding','positional','feature','map','skip','connection',
    'feedforward','layer','token','sequence','weight','gradient','matrix','vector','scalar','theorem','lemma','proof',
    'derive','calculate','determine','explain','compare','contrast','describe','identify','select','analyze','evaluate',
    'sentence','grammar','vocabulary','synonym','antonym','reading','listening','speaking','writing','pronunciation',
    'because','although','however','therefore','moreover','furthermore','meanwhile','otherwise','unless','until','since',
    'during','without','within','against','among','through','around','across','behind','beside','toward','whether',
    'repurchases','doubled','constituency','featured','selling','cost','land','blog','news','tech','penalty','madrid'
  ]);
  const SCI_PROTECT_RE = /^(?:[IVXLCDM]{1,6}|sin|cos|tan|cot|sec|csc|log|ln|lim|exp|mod|rad|deg|mol|atm|ppm|ppb|kPa|MPa|Hz|kHz|MHz|GHz|cm|mm|km|dm|kg|mg|pH|pOH|DNA|RNA|ATP|HCl|NaOH|KOH|NH3|HNO3|H2SO4|H3PO4|BaSO4|CaCO3|NaCl|CO2|H2O|SO2|NO2|N2|O2|H2|Cl2|KMnO4|Fe2O3|Al2O3)$/i;
  const VI_BIGRAMS = new Set([
    'thành công','thành phố','chương trình','phương pháp','phương trình','truyền thống','chuyển động','nguyên tử',
    'nguyên lý','tuyệt đối','thường xuyên','đường thẳng','trường học','tưởng tượng','những người','chính phủ',
    'chính xác','hoành độ','tiếng việt','tiếng anh','viết tay','công thức','bảng biểu','hình học','hóa học',
    'vật lí','sinh học','người dùng','học sinh','giáo viên','bài tập','kiểm tra','cẩn thận','phế liệu',
    'dao động','điều hòa','cân bằng','nồng độ','điện li','dung dịch','vận tốc','gia tốc','biên độ',
    'tần số','chu kì','pha ban','ban đầu','thế năng','động năng','cơ năng','công suất','cường độ',
    'hiệu điện','điện trở','nam châm','từ trường','ánh sáng','bước sóng','giao thoa','phản ứng',
    'chất xúc','tốc độ','nhiệt độ','áp suất','thể tích','khối lượng','số mol','nguyên tố','phân tử',
    'liên kết','hóa trị','axit mạnh','bazơ mạnh','o xi','phần trăm','trung bình','tương ứng','xác định',
    'chứng minh','biểu thức','bất đẳng','đẳng thức','hàm số','đồ thị','đạo hàm','nguyên hàm','tích phân',
    'tam giác','tứ giác','hình chóp','thiết diện','ngũ giác','lục giác','vuông góc','song song','giao điểm',
    'trung điểm','trọng tâm','lượng giác','bán kính','đường tròn','độ dài','cung tròn','góc lượng',
    'thế nhưng','bỏ công','đi tìm','không buồn','trở lại','lau sạch','từng vết','vết bẩn','lưu giữ',
    'của các','trong đó','ngoài ra','tuy nhiên','vì vậy','do đó','cho nên','mặc dù','sau khi','trước khi',
    'đối với','về việc','một số','tất cả','hiện nay','nhiều loại','giai đoạn','hoạt động','vùng núi',
    'việt nam','hà nội','thanh xuân','hiện thực','đa chiều','ngữ văn','chiến tranh','văn bản','nghệ thuật'
  ]);

  let DISTILLED_CACHE = null, DISTILLED_PROM = null;
  const VI_TRIGRAMS = new Set();
  const DISTILLED_CONF_MAP = new Map();
  [
    ['h','l',0.34],['l','h',0.34],['m','n',0.36],['n','m',0.36],['i','l',0.38],['l','i',0.38],
    ['t','l',0.42],['l','t',0.42],['v','y',0.42],['y','v',0.42],['u','n',0.40],['n','u',0.40],
    ['d','đ',0.30],['đ','d',0.30],['o','q',0.45],['q','o',0.45],['g','q',0.42],['q','g',0.42],
    ['ư','ơ',0.32],['ơ','ư',0.32],['ă','â',0.30],['â','ă',0.30]
  ].forEach(([f, t, c]) => {
    const a = DISTILLED_CONF_MAP.get(f) || []; a.push({ to: t, cost: c }); DISTILLED_CONF_MAP.set(f, a);
  });

  async function loadDistilledLM(opts) {
    if (opts && opts.distilled === false) return null;
    if (DISTILLED_CACHE) return DISTILLED_CACHE;
    if (DISTILLED_PROM) return DISTILLED_PROM;
    const url = (opts && opts.distilledUrl) || DEF_DISTILLED_URL;
    DISTILLED_PROM = fetch(url)
      .then(r => { if (!r || !r.ok) throw new Error('distilled-404'); return r.json(); })
      .then(j => {
        if (j && j.bigrams) {
          const list = Array.isArray(j.bigrams) ? j.bigrams : String(j.bigrams).split(/\r?\n/);
          for (let i = 0; i < list.length; i++) { const w = list[i].normalize('NFC').trim().toLowerCase(); if (w) VI_BIGRAMS.add(w); }
        }
        if (j && j.trigrams) {
          const list = Array.isArray(j.trigrams) ? j.trigrams : String(j.trigrams).split(/\r?\n/);
          for (let i = 0; i < list.length; i++) { const w = list[i].normalize('NFC').trim().toLowerCase(); if (w) VI_TRIGRAMS.add(w); }
        }
        if (j && Array.isArray(j.enLex)) {
          for (let i = 0; i < j.enLex.length; i++) { const w = String(j.enLex[i] || '').trim().toLowerCase(); if (w) EN_LEX.add(w); }
        }
        if (j && Array.isArray(j.confusionPairs)) {
          DISTILLED_CONF_MAP.clear();
          for (let i = 0; i < j.confusionPairs.length; i++) {
            const p = j.confusionPairs[i]; if (!Array.isArray(p) || p.length < 3) continue;
            const a = DISTILLED_CONF_MAP.get(p[0]) || []; a.push({ to: p[1], cost: Number(p[2]) || 0.35 }); DISTILLED_CONF_MAP.set(p[0], a);
          }
        }
        DISTILLED_CACHE = { loaded: true, bigramCount: VI_BIGRAMS.size, trigramCount: VI_TRIGRAMS.size };
        return DISTILLED_CACHE;
      })
      .catch(() => { DISTILLED_PROM = null; return null; });
    return DISTILLED_PROM;
  }

  function buildIndex(dict) {
    const cached = IDX_CACHE.get(dict); if (cached) return cached;
    const byLen = new Map();
    for (const w of dict) {
      const l = w.length; let arr = byLen.get(l);
      if (!arr) { arr = []; byLen.set(l, arr); }
      arr.push(w);
    }
    const idx = { byLen }; IDX_CACHE.set(dict, idx); return idx;
  }

  async function loadSyllables(opts) {
    const rawSy = (opts && opts.syllables) || (win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.cfg && win.LIBX.ocr2.cfg.syllables);
    if (rawSy) {
      if (rawSy instanceof Set) return rawSy;
      const arr = Array.isArray(rawSy) ? rawSy : String(rawSy).split(/[\r\n]+/);
      const s = new Set();
      for (let i = 0; i < arr.length; i++) { const w = String(arr[i] || '').normalize('NFC').trim().toLowerCase(); if (w) s.add(w); }
      return s;
    }
    if (DICT_CACHE) return DICT_CACHE;
    if (DICT_PROM) return DICT_PROM;
    const url = (opts && opts.dictUrl) || DEF_DICT_URL;
    DICT_PROM = fetch(url)
      .then(r => { if (!r || !r.ok) throw new Error('dict-404'); return r.text(); })
      .then(txt => {
        const s = new Set(), lines = txt.split(/[\r\n]+/);
        for (let i = 0; i < lines.length; i++) { const w = lines[i].normalize('NFC').trim().toLowerCase(); if (w) s.add(w); }
        DICT_CACHE = s; return s;
      })
      .catch(() => { DICT_PROM = null; return null; });
    return DICT_PROM;
  }

  const PERSONAL_KEY = 'ocr3_personal_dict';
  async function getPersonalDict() {
    const raw = await metaGet(PERSONAL_KEY, {});
    return raw && typeof raw === 'object' ? raw : {};
  }
  async function learnEdit(fromWord, toWord) {
    const f = normText(fromWord).toLowerCase(), t = normText(toWord);
    if (!f || !t || f === t.toLowerCase()) return await getPersonalDict();
    const d = await getPersonalDict();
    d[f] = t;
    await metaSet(PERSONAL_KEY, d);
    return d;
  }

  function isOneEdit(a, b) {
    const la = a.length, lb = b.length; if (Math.abs(la - lb) > 1) return false;
    if (la === lb) { let diff = 0; for (let i = 0; i < la; i++) if (a[i] !== b[i] && ++diff > 1) return false; return diff === 1; }
    const sh = la < lb ? a : b, lg = la < lb ? b : a; let i = 0, j = 0, skipped = false;
    while (i < sh.length && j < lg.length) { if (sh[i] === lg[j]) { i++; j++; continue; } if (skipped) return false; skipped = true; j++; }
    return true;
  }
  function isWithinOneViEdit(lowNfc, candNfc) {
    if (lowNfc === candNfc) return false;
    if (isOneEdit(lowNfc, candNfc)) return true;
    return isOneEdit(lowNfc.normalize('NFD'), candNfc.normalize('NFD'));
  }
  const VIS_PAIRS = [['d','đ'],['u','ư'],['o','ơ'],['o','ô'],['a','ă'],['a','â'],['e','ê'],['n','u'],['n','h'],['n','r'],['m','n'],['q','g'],['t','l'],['r','t'],['c','e'],['đ','d'],['ư','u'],['ơ','o'],['ô','o'],['ă','a'],['â','a'],['ê','e'],['u','n'],['h','n'],['r','n'],['n','m'],['g','q'],['l','t'],['t','r'],['e','c']];
  const VIS_DIGRAPHS = [[/rn/g,'m'],[/uh/g,'nh'],[/mg/g,'ng'],[/nq/g,'ng'],[/cl/g,'d'],[/ii/g,'u'],[/tl/g,'th'],[/cb/g,'ch']];
  const VI_COMB_RE = /^[\u0300\u0301\u0303\u0309\u0323\u0302\u0306\u031B]$/;
  function visualCost(src, cand) {
    const sn = src.normalize('NFD'), cn = cand.normalize('NFD');
    if (sn.length === cn.length) {
      let di = -1, d = 0; for (let i = 0; i < sn.length; i++) if (sn[i] !== cn[i]) { di = i; d++; }
      if (d === 1 && di >= 0) {
        const a = sn[di], b = cn[di];
        if (VI_COMB_RE.test(a) && VI_COMB_RE.test(b)) return 0.25;
        if (VIS_PAIRS.some(p => p[0] === a && p[1] === b)) return 0.45;
        return 0.9;
      }
    }
    if (Math.abs(sn.length - cn.length) === 1 && isOneEdit(sn, cn)) {
      const lg = sn.length > cn.length ? sn : cn, sh = sn.length > cn.length ? cn : sn; let ex = '';
      for (let i = 0, j = 0; i < lg.length; i++) { if (j < sh.length && lg[i] === sh[j]) j++; else { ex = lg[i]; break; } }
      if (VI_COMB_RE.test(ex)) return 0.55;
    }
    if (src.length === cand.length + 1 && src.startsWith(cand) && /[qilj]/.test(src[src.length - 1])) return 0.4;
    return 1.0;
  }
  function applyCasing(orig, fixed) {
    if (orig === orig.toUpperCase() && orig !== orig.toLowerCase()) return fixed.toUpperCase();
    if (orig[0] === orig[0].toUpperCase() && orig.slice(1) === orig.slice(1).toLowerCase()) return fixed[0].toUpperCase() + fixed.slice(1);
    return fixed;
  }
  function tryDigitFix(core) {
    if (!/\d/.test(core)) return null;
    if (/^[0-9OIl]+$/.test(core) && /[OIl]/.test(core)) return core.replace(/O/g, '0').replace(/[Il]/g, '1');
    if (/^[0-9OIl/.-]+$/.test(core) && /[OIl]/.test(core)) {
      const segs = core.split(/([/.-])/); let changed = false;
      const mapped = segs.map(seg => {
        if (/^[/.-]$/.test(seg) || !seg) return seg;
        if (!/^[0-9OIl]+$/.test(seg)) return null;
        if (/[OIl]/.test(seg)) { if (!/\d/.test(seg)) return null; changed = true; return seg.replace(/O/g, '0').replace(/[Il]/g, '1'); }
        return seg;
      });
      if (changed && mapped.every(x => x !== null)) return mapped.join('');
    }
    return null;
  }
  const CHEM_FIX_MAP = {
    h2s04: 'H2SO4', h2504: 'H2SO4', na2s04: 'Na2SO4', na2ss04: 'Na2SO4', na2504: 'Na2SO4',
    '2h20': '2H2O', h20: 'H2O', c02: 'CO2', s02: 'SO2', s03: 'SO3', n02: 'NO2',
    cac03: 'CaCO3', kmn04: 'KMnO4', fe203: 'Fe2O3', al203: 'Al2O3', h3p04: 'H3PO4',
    hn03: 'HNO3', bas04: 'BaSO4', cus04: 'CuSO4', na0h: 'NaOH', k0h: 'KOH', ca0h2: 'Ca(OH)2'
  };
  function tryChemMathFix(core) {
    if (!core || core.length < 3 || core.length > 16) return null;
    if (!/[A-Za-z]/.test(core) || !/\d/.test(core)) return null;
    const low = core.toLowerCase();
    if (CHEM_FIX_MAP[low]) return CHEM_FIX_MAP[low];
    const m = /^(\d{1,2})([a-z0-9]+)$/i.exec(low);
    if (m && CHEM_FIX_MAP[m[2]]) return m[1] + CHEM_FIX_MAP[m[2]];
    return null;
  }
  function isProtectedScientificToken(core) {
    if (SCI_PROTECT_RE.test(core)) return true;
    if (/^[A-ZĐ]{2,8}$/.test(core)) return true;
    return false;
  }
  function isEnglishWord(core, enLex) {
    if (isProtectedScientificToken(core)) return true;
    const low = core.toLowerCase();
    if (enLex.has(low)) return true;
    if (/^[A-Za-z]+$/.test(core)) {
      if (/(tion|sion|ment|ness|ing|ght|tch|phy|sh|th|wh|ph|qu)$/i.test(core)) return true;
      if (low.length > 4 && (low.endsWith('ed') || low.endsWith('es') || low.endsWith('ly') || low.endsWith('er'))) {
        const stem1 = low.replace(/(ed|es|ly|er)$/, '');
        const stem2 = low.replace(/(ed|er|es|s)$/, '');
        if (enLex.has(stem1) || enLex.has(stem2)) return true;
      }
      if (low.endsWith('s') && low.length > 3 && enLex.has(low.slice(0, -1))) return true;
    }
    return false;
  }
  function findNeighborCandidate(low, dict, prevWord, nextWord, altTokens) {
    const idx = buildIndex(dict), len = low.length, cands = [];
    for (let l = Math.max(1, len - 1); l <= len + 1; l++) {
      const bucket = idx.byLen.get(l); if (!bucket) continue;
      for (let i = 0; i < bucket.length; i++) {
        const w = bucket[i];
        if (isWithinOneViEdit(low, w)) {
          let cost = visualCost(low, w);
          if (altTokens && altTokens.has(w)) cost -= 0.3; // Decoder n-best bonus!
          if (prevWord && VI_BIGRAMS.has(prevWord + ' ' + w)) cost -= 0.25;
          if (nextWord && VI_BIGRAMS.has(w + ' ' + nextWord)) cost -= 0.25;
          cands.push({ word: w, cost, visual: cost < 0.7 });
        }
      }
    }
    for (let i = 0; i < VIS_DIGRAPHS.length; i++) {
      const pair = VIS_DIGRAPHS[i];
      if (pair[0].test(low)) {
        const alt = low.replace(pair[0], pair[1]);
        if (dict.has(alt) && !cands.some(c => c.word === alt)) {
          let cost = 0.35;
          if (altTokens && altTokens.has(alt)) cost -= 0.2;
          if (prevWord && VI_BIGRAMS.has(prevWord + ' ' + alt)) cost -= 0.2;
          if (nextWord && VI_BIGRAMS.has(alt + ' ' + nextWord)) cost -= 0.2;
          cands.push({ word: alt, cost, visual: true });
        }
      }
    }
    if (!cands.length) return null;
    if (cands.length === 1) return { word: cands[0].word, reason: cands[0].visual ? 'dict-visual' : 'dict-1' };
    cands.sort((a, b) => a.cost - b.cost);
    if (cands[0].visual && cands[1].cost - cands[0].cost >= 0.3) return { word: cands[0].word, reason: 'dict-visual' };
    if (altTokens && altTokens.has(cands[0].word)) return { word: cands[0].word, reason: 'nbest-dict' };
    return null;
  }

  function alignLineMeta(lines, lineInfos) {
    const out = new Array(lines.length).fill(null);
    if (!Array.isArray(lineInfos) || !lineInfos.length) return out;
    let infoIdx = 0;
    for (let li = 0; li < lines.length; li++) {
      const raw = lines[li].trim();
      if (!raw || /^---\s*Trang\s+\d+\s*---$/.test(raw)) continue;
      out[li] = lineInfos[infoIdx] || null;
      infoIdx++;
    }
    return out;
  }

  const VI_SHAPES_NFD = ['\u0302', '\u0306', '\u031B'];
  const VI_TONES_NFD = ['\u0300', '\u0301', '\u0303', '\u0309', '\u0323'];

  function genDistilledConfusionNeighbors(lowNfc, dict) {
    const out = new Map();
    const add = (raw, cost) => {
      const nrm = raw.normalize('NFC').toLowerCase();
      if (nrm === lowNfc || !dict || !dict.has(nrm)) return;
      const prev = out.get(nrm);
      if (prev == null || cost < prev) out.set(nrm, cost);
    };
    const chars = Array.from(lowNfc);
    for (let i = 0; i < chars.length; i++) {
      const reps = DISTILLED_CONF_MAP.get(chars[i]);
      if (!reps) continue;
      for (const r of reps) {
        const copy = chars.slice(); copy[i] = r.to; add(copy.join(''), r.cost);
      }
    }
    const nfd = Array.from(lowNfc.normalize('NFD'));
    for (let i = 0; i < nfd.length; i++) {
      const ch = nfd[i], reps = DISTILLED_CONF_MAP.get(ch);
      if (reps) {
        for (const r of reps) { const cp = nfd.slice(); cp[i] = r.to; add(cp.join(''), r.cost); }
      }
      if (ch === 'o' || ch === 'u' || ch === 'a' || ch === 'e') {
        const opp = ch === 'o' ? 'u' : (ch === 'u' ? 'o' : null);
        if (opp) { const cp = nfd.slice(); cp[i] = opp; add(cp.join(''), 0.34); }
        for (const sh of VI_SHAPES_NFD) { const cp = nfd.slice(); cp.splice(i + 1, 0, sh); add(cp.join(''), 0.34); }
      }
      if (VI_SHAPES_NFD.indexOf(ch) >= 0) {
        const rm = nfd.slice(); rm.splice(i, 1); add(rm.join(''), 0.34);
        for (const sh of VI_SHAPES_NFD) { if (sh !== ch) { const sw = nfd.slice(); sw[i] = sh; add(sw.join(''), 0.28); } }
      }
      if (VI_TONES_NFD.indexOf(ch) >= 0) {
        const rm = nfd.slice(); rm.splice(i, 1); add(rm.join(''), 0.32);
        for (const tn of VI_TONES_NFD) { if (tn !== ch) { const sw = nfd.slice(); sw[i] = tn; add(sw.join(''), 0.28); } }
      }
    }
    return Array.from(out.entries()).map(([word, cost]) => ({ word, cost })).sort((a, b) => a.cost - b.cost);
  }

  async function fixV3(text, opts) {
    opts = opts || {};
    let src = String(text == null ? '' : text).normalize('NFC');
    if (!src) return { text: src, changes: [] };
    if (opts.cleanPunctuation) src = src.replace(/[ \t]+([.,;:!?])/g, '$1');
    const [dict] = await Promise.all([loadSyllables(opts), loadDistilledLM(opts)]);
    const autoApply = !!opts.autoApply;
    const personal = opts.personalDict || await getPersonalDict();
    const enLex = opts.enDict instanceof Set ? opts.enDict : EN_LEX;
    const lines = src.split('\n'), metas = alignLineMeta(lines, opts.lines), changes = [], outLines = [];

    for (let li = 0; li < lines.length; li++) {
      const lineStr = lines[li], lMeta = metas[li];
      let conf = lMeta && lMeta.conf != null ? Number(lMeta.conf) : null;
      if (conf != null && conf > 1) conf = conf / 100;
      const highConf = conf != null && conf >= 0.85;
      const veryHighConf = conf != null && conf >= 0.94;
      // Skip Vietnamese fixing for lines explicitly marked non-Vietnamese
      const lineLang = lMeta && lMeta.lang ? lMeta.lang : null;
      if (lineLang && lineLang !== 'vi' && lineLang !== 'vie' && lineLang !== 'mixed') {
        outLines.push(lineStr); continue;
      }

      const altTokenSet = new Set();
      if (lMeta && Array.isArray(lMeta.alts)) {
        for (const a of lMeta.alts) {
          if (a && a.text) String(a.text).toLowerCase().split(/\s+/).forEach(w => altTokenSet.add(w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '')));
        }
      }

      const parts = lineStr.split(/(\s+)/), outParts = []; let charPos = 0;
      const parsedMeta = parts.map(p => {
        if (!p || /^\s+$/.test(p)) return null;
        return /^([("'“‘\[{<]*)(.+?)([.,;:!?)"'”’\]}>…]*)$/.exec(p);
      });

      for (let pi = 0; pi < parts.length; pi++) {
        const tok = parts[pi];
        if (!tok || /^\s+$/.test(tok)) { outParts.push(tok); charPos += tok.length; continue; }
        if (/^(https?:\/\/|www\.)/i.test(tok) || /@/.test(tok) || /^[a-z0-9.-]+\.(com|vn|org|net|edu|io)\b/i.test(tok)) {
          outParts.push(tok); charPos += tok.length; continue;
        }
        const m = parsedMeta[pi];
        if (!m) { outParts.push(tok); charPos += tok.length; continue; }
        const lead = m[1], core = m[2], trail = m[3]; let suggestion = null, reason = '';

        let tokWeak = false;
        if (lMeta && Array.isArray(lMeta.charConf) && lMeta.charConf.length >= charPos + lead.length + core.length) {
          let mn = 1;
          for (let ci = charPos + lead.length; ci < charPos + lead.length + core.length; ci++) {
            if (lMeta.charConf[ci] < mn) mn = lMeta.charConf[ci];
          }
          if (mn < 0.72) tokWeak = true;
        }

        const low = core.toLowerCase();
        const prevM = pi >= 2 ? parsedMeta[pi - 2] : null;
        const prevW = prevM && !/[.,;:!?]$/.test(prevM[3]) ? prevM[2].toLowerCase() : '';
        const nextM = !/[.,;:!?]/.test(trail) && pi + 2 < parsedMeta.length ? parsedMeta[pi + 2] : null;
        const nextW = nextM ? nextM[2].toLowerCase() : '';

        const chemFixed = tryChemMathFix(core);
        if (chemFixed && chemFixed !== core) {
          suggestion = chemFixed; reason = 'chem-fix';
        } else if (!highConf && personal[low] && personal[low].toLowerCase() !== low) {
          suggestion = applyCasing(core, personal[low]); reason = 'personal-dict';
        } else {
          const digFixed = (!highConf || tokWeak) ? tryDigitFix(core) : null;
          if (digFixed && digFixed !== core) { suggestion = digFixed; reason = 'digit'; }
          else if (dict && (!veryHighConf || tokWeak) && core.length >= 2 && !/[^A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/.test(core)) {
            if (!dict.has(low) && !highConf && !/^[A-Za-z]+$/.test(core) && !isEnglishWord(core, enLex)) {
              const cand = findNeighborCandidate(low, dict, prevW, nextW, altTokenSet);
              if (cand) { suggestion = applyCasing(core, cand.word); reason = cand.reason; }
            } else if (dict.has(low) && !/^[A-Za-z]+$/.test(core) && !isEnglishWord(core, enLex)) {
              // Contextual bigram confusion repair (e.g. "vớt trở lại" -> "vứt trở lại", "phế hiệu" -> "phế liệu")
              const currBg = (prevW && VI_BIGRAMS.has(prevW + ' ' + low) ? 1 : 0) + (nextW && VI_BIGRAMS.has(low + ' ' + nextW) ? 1 : 0);
              if (currBg === 0 && (!veryHighConf || tokWeak)) {
                const cands = genDistilledConfusionNeighbors(low, dict);
                let bestW = null, bestGain = 0.45, bestR = 'distilled-bigram';
                for (let ci = 0; ci < cands.length; ci++) {
                  const c = cands[ci];
                  const inAlts = altTokenSet.has(c.word) ? 1 : 0;
                  if (c.cost > 0.45 && !inAlts) continue;
                  const candBg = (prevW && VI_BIGRAMS.has(prevW + ' ' + c.word) ? 1 : 0) + (nextW && VI_BIGRAMS.has(c.word + ' ' + nextW) ? 1 : 0);
                  if (candBg <= currBg) continue;
                  const score = candBg * 1.0 + inAlts * 0.45 - c.cost;
                  if (score > bestGain) { bestGain = score; bestW = c.word; bestR = inAlts ? 'nbest-bigram' : 'distilled-bigram'; }
                }
                if (bestW) { suggestion = applyCasing(core, bestW); reason = bestR; }
              }
            }
          }
        }
        if (suggestion && suggestion !== core) {
          const chgIdx = changes.length;
          changes.push({ id: chgIdx, from: core, to: suggestion, line: li, index: charPos + lead.length, lead, trail, partIdx: pi, reason, applied: autoApply });
          if (autoApply && parsedMeta[pi]) parsedMeta[pi] = [tok, lead, suggestion, trail];
          outParts.push(autoApply ? (lead + suggestion + trail) : tok);
        } else outParts.push(tok);
        charPos += tok.length;
      }
      outLines.push(outParts.join(''));
    }
    const res = { text: outLines.join('\n'), changes };
    if (!dict) res.note = 'Chưa tải được từ điển âm tiết (/ocr/am_tiet_vi.txt) — bỏ qua sửa từ Việt.';
    return res;
  }

  function applyChanges(rawText, changes, enabledIds) {
    if (!changes || !changes.length) return String(rawText == null ? '' : rawText);
    const lines = String(rawText == null ? '' : rawText).normalize('NFC').split('\n'), byLine = new Map();
    for (let i = 0; i < changes.length; i++) {
      if (enabledIds && !enabledIds.has(i)) continue;
      const c = changes[i]; if (!byLine.has(c.line)) byLine.set(c.line, []); byLine.get(c.line).push(c);
    }
    for (const [li, list] of byLine.entries()) {
      const parts = lines[li].split(/(\s+)/);
      list.forEach(c => { if (parts[c.partIdx] != null) parts[c.partIdx] = c.lead + c.to + c.trail; });
      lines[li] = parts.join('');
    }
    return lines.join('\n');
  }

  /* ================= 1D. CSS & UI SOÁT NHANH (ocr-ui v3) ================= */
  function injectV3Css() {
    if ($('o3-css')) return;
    const st = doc.createElement('style');
    st.id = 'o3-css';
    st.textContent = [
      '.o3-rev{margin-top:8px;padding:10px;border:1px solid #D5DDE8;border-radius:12px;background:#fff;display:flex;flex-direction:column;gap:8px}',
      '.o3-rhd{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}',
      '.o3-line{padding:8px 10px;border:1px solid #E2E8F0;border-radius:10px;background:#F8FAFC;display:flex;flex-direction:column;gap:6px;cursor:pointer}',
      '.o3-line.low{background:#FFF6DF;border-color:#F2D89B}',
      '.o3-line.sel{border-color:#243B8F;background:#EEF2FA}',
      '.o3-line-top{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:13px;line-height:1.4;overflow-wrap:anywhere}',
      '.o3-conf{font:600 12px/1 monospace;color:#475569;flex:none}',
      '.o3-ed{padding:8px;border:1px solid #CBD5E1;border-radius:10px;background:#fff;display:flex;flex-direction:column;gap:8px}',
      '.o3-ed img{max-width:100%;max-height:84px;object-fit:contain;border:1px solid #E2E8F0;border-radius:6px;background:#fff}',
      '.o3-ed input[type="text"]{width:100%;min-height:40px;padding:6px 10px;border:1.5px solid #CBD5E1;border-radius:8px;font:14px/1.3 inherit}',
      '.o3-alts{display:flex;flex-wrap:wrap;gap:6px}',
      '.o3-alt{min-height:40px;padding:0 10px;border:1px solid #CBD5E1;border-radius:8px;background:#F8FAFC;font:12.5px/1.2 inherit;cursor:pointer}',
      '.o3-btn{min-height:40px;padding:0 12px;border:1.5px solid #D5DDE8;border-radius:10px;background:#fff;color:#17233B;font:600 13px/1.2 inherit;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:6px}',
      '.o3-btn.pri{border-color:#243B8F;background:#243B8F;color:#fff}',
      '@media(prefers-reduced-motion:reduce){*{transition:none!important}}'
    ].join('\n');
    doc.head.appendChild(st);
  }

  const UI3_STATE = {
    onlyLow: false,
    selIdx: -1,
    lines: [],
    lastImageFile: null
  };

  function renderQuickReview(container) {
    if (!container) return;
    let rev = container.querySelector('[data-o3-rev]');
    if (!rev) {
      rev = doc.createElement('div');
      rev.className = 'o3-rev';
      rev.setAttribute('data-o3-rev', '1');
      container.appendChild(rev);
    }
    if (!UI3_STATE.lines.length) {
      rev.hidden = true; rev.innerHTML = ''; return;
    }
    rev.hidden = false;
    const lowCount = UI3_STATE.lines.filter(l => (l.conf == null ? 1 : l.conf) < 0.75).length;
    let h = '<div class="o3-rhd"><b style="font-size:13px">Soát nhanh theo dòng (' + UI3_STATE.lines.length + ' dòng · ' + lowCount + ' nghi ngờ)</b>';
    h += '<button type="button" class="o3-btn" data-o3-onlylow="1">' + (UI3_STATE.onlyLow ? 'Hiện tất cả dòng' : 'Chỉ soát dòng nghi ngờ') + '</button></div>';

    UI3_STATE.lines.forEach((ln, idx) => {
      const c = ln.conf == null ? 1 : ln.conf;
      const isLow = c < 0.75;
      if (UI3_STATE.onlyLow && !isLow) return;
      const isSel = UI3_STATE.selIdx === idx;
      h += '<div class="o3-line' + (isLow ? ' low' : '') + (isSel ? ' sel' : '') + '" data-o3-pickline="' + idx + '">';
      h += '<div class="o3-line-top"><span>' + E(ln.text) + '</span><span class="o3-conf">' + Math.round(c * 100) + '%</span></div>';
      if (isSel) {
        h += '<div class="o3-ed">';
        if (ln.cropUrl) h += '<img src="' + ln.cropUrl + '" alt="Dòng ' + (idx + 1) + '">';
        if (Array.isArray(ln.alts) && ln.alts.length > 1) {
          h += '<div class="o3-alts">' + ln.alts.map((a, ai) => '<button type="button" class="o3-alt" data-o3-pickalt="' + idx + ':' + ai + '">' + E(a.text) + '</button>').join('') + '</div>';
        }
        h += '<input type="text" value="' + E(ln.text) + '" data-o3-linein="' + idx + '">';
        h += '<div class="o2-row">';
        h += '<button type="button" class="o3-btn pri" data-o3-saveline="' + idx + '">Lưu & nhớ từ điển</button>';
        h += '<button type="button" class="o3-btn" data-o3-ailine="' + idx + '">AI đọc lại dòng này</button>';
        h += '<button type="button" class="o3-btn" data-o3-addbench="' + idx + '">+ Thêm vào bộ đo</button>';
        h += '</div></div>';
      }
      h += '</div>';
    });
    rev.innerHTML = h;
  }

  doc.addEventListener('click', async e => {
    const rev = e.target.closest && e.target.closest('[data-o3-rev]');
    if (!rev) return;
    if (e.target.closest('[data-o3-onlylow]')) {
      UI3_STATE.onlyLow = !UI3_STATE.onlyLow; renderQuickReview(rev.parentElement); return;
    }
    const altBtn = e.target.closest('[data-o3-pickalt]');
    if (altBtn) {
      const [li, ai] = altBtn.dataset.o3Pickalt.split(':').map(Number);
      const ln = UI3_STATE.lines[li];
      if (ln && ln.alts && ln.alts[ai]) {
        const old = ln.text; ln.text = ln.alts[ai].text;
        await learnWordsFromDiff(old, ln.text);
        renderQuickReview(rev.parentElement);
      }
      return;
    }
    const saveBtn = e.target.closest('[data-o3-saveline]');
    if (saveBtn) {
      const li = +saveBtn.dataset.o3Saveline;
      const inp = rev.querySelector('[data-o3-linein="' + li + '"]');
      if (inp && UI3_STATE.lines[li]) {
        const old = UI3_STATE.lines[li].text;
        UI3_STATE.lines[li].text = inp.value;
        UI3_STATE.lines[li].conf = 1;
        await learnWordsFromDiff(old, inp.value);
        say('Đã lưu sửa tay vào từ điển cá nhân.');
        renderQuickReview(rev.parentElement);
      }
      return;
    }
    const aiBtn = e.target.closest('[data-o3-ailine]');
    if (aiBtn) {
      const li = +aiBtn.dataset.o3Ailine;
      const ln = UI3_STATE.lines[li];
      const ocr2 = win.LIBX && win.LIBX.ocr2;
      if (ln && ln.cropUrl && ocr2 && ocr2.cfg && typeof ocr2.cfg.askVision === 'function') {
        try {
          const resp = await fetch(ln.cropUrl);
          const blob = await resp.blob();
          const ans = await ocr2.cfg.askVision([blob], 'Đọc chính xác 1 dòng chữ trong ảnh (máy đọc tạm là "' + ln.text + '"). Chỉ trả đúng dòng chữ đó.');
          if (ans && ans.trim()) {
            await learnWordsFromDiff(ln.text, ans.trim());
            ln.text = ans.trim(); ln.conf = 0.96;
            renderQuickReview(rev.parentElement);
          }
        } catch (err) { say('Lỗi AI đọc lại dòng: ' + ((err && err.message) || err)); }
      } else { say('Chưa nối AI nhìn ảnh cho dòng này.'); }
      return;
    }
    const benchBtn = e.target.closest('[data-o3-addbench]');
    if (benchBtn) {
      const li = +benchBtn.dataset.o3Addbench;
      const ln = UI3_STATE.lines[li];
      if (ln) {
        await addSample({ file: 'line-' + (li + 1) + '.png', dataUrl: ln.cropUrl, text: ln.text });
        say('Đã thêm dòng vào bộ mẫu đo CER/WER.');
      }
      return;
    }
    const pick = e.target.closest('[data-o3-pickline]');
    if (pick && !e.target.closest('.o3-ed')) {
      const li = +pick.dataset.o3Pickline;
      UI3_STATE.selIdx = UI3_STATE.selIdx === li ? -1 : li;
      renderQuickReview(rev.parentElement);
    }
  });

  async function learnWordsFromDiff(oldStr, newStr) {
    const a = normText(oldStr).split(' '), b = normText(newStr).split(' ');
    if (a.length === b.length) {
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) await learnEdit(a[i], b[i]);
    }
  }

  function attach(libx) {
    injectV3Css();
    libx.ocr2 = libx.ocr2 || {};
    libx.ocr2.cer = cer;
    libx.ocr2.wer = wer;
    libx.ocr2.dauErr = dauErr;
    libx.ocr2.bench = {
      cer, wer, dauErr, run: runBench,
      addSample, getSamples, removeSample, clearSamples
    };
    libx.ocr2.run = runV3;
    libx.ocr2.hasModelCache = hasModelCache;
    libx.ocr2.installModels = installModels;
    libx.ocr2.clearModelCache = clearModelCache;
    libx.ocr2.releaseSessions = releaseSessions;
    libx.ocr2._SHA256 = Object.assign({}, SHA256);
    libx.ocr2._extractDbBoxes = extractDbBoxes;
    libx.ocr2._readChunkBeam = readChunkVietOcr;
    libx.ocr2.MODEL_PROFILES = MODEL_PROFILES;
    libx.ocr2.fuseVariantsROVER = fuseVariantsROVER;
    libx.ocr2.fuseEngines = fuseEngineOutputs;
    libx.ocr2.fix = fixV3;
    libx.ocr2.applyChanges = applyChanges;
    libx.ocr2.learnEdit = learnEdit;
    libx.ocr2.getPersonalDict = getPersonalDict;
    libx.ocr2._setReviewLines = function (lines) {
      UI3_STATE.lines = Array.isArray(lines) ? lines.slice() : [];
      UI3_STATE.selIdx = -1;
      const card = doc.querySelector('[data-o2-card]');
      if (card) renderQuickReview(card);
    };
  }

  if (win.LIBX) attach(win.LIBX);
  else {
    const t0 = Date.now();
    const iv = setInterval(() => {
      if (win.LIBX) { clearInterval(iv); attach(win.LIBX); }
      else if (Date.now() - t0 >= 3000) { clearInterval(iv); say('ocr3-lo1: thiếu LIBX'); }
    }, 100);
  }
})();
