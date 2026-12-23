/* ===== DOBAl OCR v3 — LÔ 2: ocr-layout + ocr-table + ocr-math + ocr-figure + ocr-route (Siêu OCR) + ocr-ui overlay/tabs ===== */
(function () {
  'use strict';
  const win = window, doc = document;
  const $ = id => doc.getElementById(id);
  const MAX_CANVAS_PX = 12000000;
  const say = m => { try { if (typeof toast === 'function') toast(m); } catch (e) {} };
  const E = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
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

  async function toCanvas(src) {
    if (typeof HTMLCanvasElement !== 'undefined' && src instanceof HTMLCanvasElement) {
      const c = doc.createElement('canvas'); c.width = src.width; c.height = src.height;
      c.getContext('2d').drawImage(src, 0, 0); return c;
    }
    const pre = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    if (typeof pre === 'function') {
      const r = await pre(src, { grayscale: false, inkEnhance: false, illumination: false, sharpen: false, denoise: false, deskew: false, autoRotate: false, trim: false, resize: false, binarize: false });
      return r.canvas;
    }
    throw mkErr('unsupported', 'Không chuyển được đầu vào sang Canvas');
  }

  function cropRegionCanvas(srcCv, box) {
    const x = Math.max(0, Math.floor(box.x)), y = Math.max(0, Math.floor(box.y));
    const w = Math.max(1, Math.min(srcCv.width - x, Math.ceil(box.w)));
    const h = Math.max(1, Math.min(srcCv.height - y, Math.ceil(box.h)));
    if (w * h > MAX_CANVAS_PX) throw mkErr('too-large-for-device');
    const cv = doc.createElement('canvas'); cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d'); ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, h);
    ctx.drawImage(srcCv, x, y, w, h, 0, 0, w, h);
    return cv;
  }

  function getBinaryMap(cv, maxSide) {
    const w = cv.width, h = cv.height, sc = Math.min(1, maxSide / Math.max(w, h));
    const sw = Math.max(16, Math.round(w * sc)), sh = Math.max(16, Math.round(h * sc));
    const sm = doc.createElement('canvas'); sm.width = sw; sm.height = sh;
    try {
      const ctx = sm.getContext('2d'); ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, sw, sh);
      ctx.drawImage(cv, 0, 0, sw, sh);
      const d = ctx.getImageData(0, 0, sw, sh).data;
      const lum = new Uint8Array(sw * sh);
      let sum = 0;
      for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
        const l = Math.round(0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]);
        lum[i] = l; sum += l;
      }
      const mean = sum / Math.max(1, lum.length);
      const darkBg = mean < 105;
      const bin = new Uint8Array(sw * sh);
      // 8x8 local block illumination statistics to overcome camera corner shadows and faint pencil strokes
      const G = 8, cw = Math.max(2, Math.ceil(sw / G)), ch = Math.max(2, Math.ceil(sh / G));
      const bMean = new Float32Array(G * G), bRange = new Float32Array(G * G);
      for (let gy = 0; gy < G; gy++) {
        const y0 = gy * ch, y1 = Math.min(sh, y0 + ch);
        for (let gx = 0; gx < G; gx++) {
          const x0 = gx * cw, x1 = Math.min(sw, x0 + cw);
          let bs = 0, bc = 0, mn = 255, mx = 0;
          for (let y = y0; y < y1; y++) {
            const off = y * sw;
            for (let x = x0; x < x1; x++) {
              const v = lum[off + x];
              bs += v; bc++;
              if (v < mn) mn = v;
              if (v > mx) mx = v;
            }
          }
          bMean[gy * G + gx] = bc ? bs / bc : mean;
          bRange[gy * G + gx] = bc ? mx - mn : 0;
        }
      }
      const gThr = darkBg ? Math.min(220, mean + 42) : Math.max(78, Math.min(212, mean * 0.87));
      for (let y = 0; y < sh; y++) {
        const gy = Math.min(G - 1, (y / ch) | 0), off = y * sw;
        for (let x = 0; x < sw; x++) {
          const bi = gy * G + Math.min(G - 1, (x / cw) | 0);
          const l = lum[off + x];
          let thr = gThr;
          if (!darkBg && bRange[bi] >= 28) {
            thr = Math.max(68, Math.min(214, bMean[bi] - Math.max(18, bRange[bi] * 0.16), bMean[bi] * 0.90));
          } else if (darkBg && bRange[bi] >= 26) {
            thr = Math.min(225, Math.max(bMean[bi] + 34, gThr * 0.92));
          }
          bin[off + x] = darkBg ? (l > thr ? 1 : 0) : (l < thr ? 1 : 0);
        }
      }
      return { bin, sw, sh, scX: w / sw, scY: h / sh };
    } finally { freeCanvas(sm); }
  }

  function isThickSolidHoriz(bin, w, h, x0, x1, y) {
    const span = x1 - x0 + 1;
    let thickCols = 0;
    const probes = 5;
    for (let p = 0; p < probes; p++) {
      const px = Math.min(w - 1, Math.max(0, Math.round(x0 + (span - 1) * (p + 0.5) / probes)));
      let vRun = 0;
      for (let dy = -6; dy <= 6; dy++) {
        const yy = y + dy;
        if (yy >= 0 && yy < h && bin[yy * w + px]) vRun++;
      }
      if (vRun >= 9) thickCols++;
    }
    return thickCols >= 3;
  }

  function isThickSolidVert(bin, w, h, y0, y1, x) {
    const span = y1 - y0 + 1;
    let thickRows = 0;
    const probes = 5;
    for (let p = 0; p < probes; p++) {
      const py = Math.min(h - 1, Math.max(0, Math.round(y0 + (span - 1) * (p + 0.5) / probes)));
      let hRun = 0;
      for (let dx = -6; dx <= 6; dx++) {
        const xx = x + dx;
        if (xx >= 0 && xx < w && bin[py * w + xx]) hRun++;
      }
      if (hRun >= 9) thickRows++;
    }
    return thickRows >= 3;
  }

  function findLineRuns(bin, w, h, minHorizLen, minVertLen) {
    const hLines = [], vLines = [];
    for (let y = 0; y < h; y++) {
      let runStart = -1, lastOn = -1, gap = 0, onCnt = 0;
      for (let x = 0; x <= w; x++) {
        const on = x < w && (bin[y * w + x] || (y > 0 && bin[(y - 1) * w + x]) || (y + 1 < h && bin[(y + 1) * w + x]));
        if (on) {
          if (runStart < 0) { runStart = x; onCnt = 0; }
          lastOn = x; gap = 0; onCnt++;
        } else if (runStart >= 0) {
          gap++;
          if (x === w || gap > 3) {
            const span = lastOn - runStart + 1;
            if (span >= minHorizLen && onCnt / span >= 0.65 && !isThickSolidHoriz(bin, w, h, runStart, lastOn, y)) {
              hLines.push({ x0: runStart, x1: lastOn, y });
            }
            runStart = -1; lastOn = -1; gap = 0; onCnt = 0;
          }
        }
      }
    }
    for (let x = 0; x < w; x++) {
      let runStart = -1, lastOn = -1, gap = 0, onCnt = 0;
      for (let y = 0; y <= h; y++) {
        const on = y < h && (bin[y * w + x] || (x > 0 && bin[y * w + x - 1]) || (x + 1 < w && bin[y * w + x + 1]));
        if (on) {
          if (runStart < 0) { runStart = y; onCnt = 0; }
          lastOn = y; gap = 0; onCnt++;
        } else if (runStart >= 0) {
          gap++;
          if (y === h || gap > 3) {
            const span = lastOn - runStart + 1;
            if (span >= minVertLen && onCnt / span >= 0.65 && !isThickSolidVert(bin, w, h, runStart, lastOn, x)) {
              vLines.push({ y0: runStart, y1: lastOn, x });
            }
            runStart = -1; lastOn = -1; gap = 0; onCnt = 0;
          }
        }
      }
    }
    return { hLines, vLines };
  }

  /* ================= 2A. PHÂN TÍCH BỐ CỤC (ocr-layout) ================= */
  function mergeGridLines(lines, isHoriz) {
    const out = [];
    const key = isHoriz ? 'y' : 'x';
    const sorted = lines.slice().sort((a, b) => a[key] - b[key]);
    for (const ln of sorted) {
      let merged = false;
      for (const cur of out) {
        if (Math.abs(cur[key] - ln[key]) <= 5) {
          if (isHoriz) {
            const overlap = Math.min(cur.x1, ln.x1) - Math.max(cur.x0, ln.x0);
            if (overlap >= -12) {
              cur.x0 = Math.min(cur.x0, ln.x0);
              cur.x1 = Math.max(cur.x1, ln.x1);
              cur.y = Math.round((cur.y * cur.cnt + ln.y) / (cur.cnt + 1));
              cur.cnt++;
              merged = true;
              break;
            }
          } else {
            const overlap = Math.min(cur.y1, ln.y1) - Math.max(cur.y0, ln.y0);
            if (overlap >= -12) {
              cur.y0 = Math.min(cur.y0, ln.y0);
              cur.y1 = Math.max(cur.y1, ln.y1);
              cur.x = Math.round((cur.x * cur.cnt + ln.x) / (cur.cnt + 1));
              cur.cnt++;
              merged = true;
              break;
            }
          }
        }
      }
      if (!merged) out.push(Object.assign({ cnt: 1 }, ln));
    }
    return out;
  }

  function clusterTableBoxes(hLinesRaw, vLinesRaw, sw, sh, bin) {
    const boxes = [];
    const hLines = mergeGridLines(hLinesRaw, true);
    const vLines = mergeGridLines(vLinesRaw, false);
    if (hLines.length < 2 || vLines.length < 2) return boxes;
    const intersections = [];
    for (const hl of hLines) {
      for (const vl of vLines) {
        if (vl.x >= hl.x0 - 6 && vl.x <= hl.x1 + 6 && hl.y >= vl.y0 - 6 && hl.y <= vl.y1 + 6) {
          intersections.push({ hl, vl, ix: vl.x, iy: hl.y });
        }
      }
    }
    if (intersections.length < 4) return boxes;
    // Group overlapping grid intersections
    const cands = [];
    for (const it of intersections) {
      const b = {
        x0: Math.min(it.hl.x0, it.vl.x), y0: Math.min(it.vl.y0, it.hl.y),
        x1: Math.max(it.hl.x1, it.vl.x), y1: Math.max(it.vl.y1, it.hl.y)
      };
      let merged = false;
      for (const c of cands) {
        if (b.x0 <= c.x1 + 14 && b.x1 >= c.x0 - 14 && b.y0 <= c.y1 + 14 && b.y1 >= c.y0 - 14) {
          c.x0 = Math.min(c.x0, b.x0); c.y0 = Math.min(c.y0, b.y0);
          c.x1 = Math.max(c.x1, b.x1); c.y1 = Math.max(c.y1, b.y1);
          c.xs.push(it.ix); c.ys.push(it.iy);
          const vLen = it.vl.y1 - it.vl.y0 + 1;
          c.vSpans.push({ x: it.ix, len: vLen });
          c.maxVLen = Math.max(c.maxVLen || 0, vLen);
          c.maxHLen = Math.max(c.maxHLen || 0, it.hl.x1 - it.hl.x0 + 1);
          c.hits++; merged = true; break;
        }
      }
      if (!merged) {
        const vLen = it.vl.y1 - it.vl.y0 + 1;
        cands.push(Object.assign({ hits: 1, xs: [it.ix], ys: [it.iy], vSpans: [{ x: it.ix, len: vLen }], maxVLen: vLen, maxHLen: it.hl.x1 - it.hl.x0 + 1 }, b));
      }
    }
    const edgeCovHoriz = (y, x0, x1) => {
      if (!bin || x1 <= x0) return 1;
      let on = 0, tot = 0;
      const yA = Math.max(0, y - 2), yB = Math.min(sh - 1, y + 2);
      for (let x = Math.max(0, x0); x <= Math.min(sw - 1, x1); x++) {
        tot++;
        let hit = false;
        for (let yy = yA; yy <= yB; yy++) if (bin[yy * sw + x]) { hit = true; break; }
        if (hit) on++;
      }
      return tot ? on / tot : 0;
    };
    const edgeCovVert = (x, y0, y1) => {
      if (!bin || y1 <= y0) return 1;
      let on = 0, tot = 0;
      const xA = Math.max(0, x - 2), xB = Math.min(sw - 1, x + 2);
      for (let y = Math.max(0, y0); y <= Math.min(sh - 1, y1); y++) {
        tot++;
        let hit = false;
        for (let xx = xA; xx <= xB; xx++) if (bin[y * sw + xx]) { hit = true; break; }
        if (hit) on++;
      }
      return tot ? on / tot : 0;
    };
    for (const c of cands) {
      const bw = c.x1 - c.x0 + 1, bh = c.y1 - c.y0 + 1;
      const xClusters = clusterPositions(c.xs, 12);
      const yClusters = clusterPositions(c.ys, 10);
      const distinctX = xClusters.length;
      const distinctY = yClusters.length;
      const longXs = clusterPositions(c.vSpans.filter(v => v.len >= Math.max(12, bh * 0.32)).map(v => v.x), 12).length;
      const effX = (bh > sh * 0.28 || (distinctY === 2 && bh < sh * 0.06 && bw > sw * 0.72)) ? longXs : distinctX;
      const hasContinuousHeaderSpan = (c.maxHLen || 0) >= bw * 0.52;
      const hasFullVertSpan = (c.maxVLen || 0) >= bh * 0.45;
      const multiColGrid = hasContinuousHeaderSpan && hasFullVertSpan && effX >= 3 && distinctY >= 2 && c.hits >= (bh <= sh * 0.25 ? 4 : 6) && bh >= 16;
      const compactBoxGrid = hasContinuousHeaderSpan && hasFullVertSpan && effX === 2 && distinctY >= 4 && c.hits >= 8 && bw < sw * 0.48 && bh >= 24 && bh <= sh * 0.28;
      const isOuterCardFrame = bh > sh * 0.45 && longXs <= 3 && distinctY <= 4;
      if (!((multiColGrid || compactBoxGrid) && !isOuterCardFrame && bw >= sw * 0.16 && bh <= sh * 0.92)) continue;

      if (bin) {
        // Reject coordinate axes (Ox/Oy), sine-wave plots, unit circles, and nested empty geometry fractals
        const topCov = edgeCovHoriz(c.y0, c.x0, c.x1);
        const botCov = edgeCovHoriz(c.y1, c.x0, c.x1);
        const leftCov = edgeCovVert(c.x0, c.y0, c.y1);
        const rightCov = edgeCovVert(c.x1, c.y0, c.y1);
        const fullH = hLines.filter(h => h.y >= c.y0 - 4 && h.y <= c.y1 + 4 && h.x0 <= c.x0 + bw * 0.12 && h.x1 >= c.x1 - bw * 0.12 && (h.x1 - h.x0) >= bw * 0.78).length;
        const fullV = vLines.filter(v => v.x >= c.x0 - 4 && v.x <= c.x1 + 4 && v.y0 <= c.y0 + bh * 0.12 && v.y1 >= c.y1 - bh * 0.12 && (v.y1 - v.y0) >= bh * 0.72).length;
        const closedWalls = topCov >= 0.55 && botCov >= 0.55 && leftCov >= 0.45 && rightCov >= 0.45;
        const openStyleTable = topCov >= 0.60 && botCov >= 0.60 && fullH >= 3 && fullV >= 3;
        if (!closedWalls && !openStyleTable) continue;

        // Check for diagonal-heavy geometric fractal / inscribed shape when grid has <= 3x3 lines & near-square aspect
        const aspect = bw / Math.max(1, bh);
        if (aspect >= 0.55 && aspect <= 1.75 && fullH <= 3 && fullV <= 3 && distinctY <= 3 && effX <= 3) {
          let diagHits = 0, hvHits = 0;
          const xS = Math.max(1, c.x0 + 4), xE = Math.min(sw - 2, c.x1 - 4);
          const yS = Math.max(1, c.y0 + 4), yE = Math.min(sh - 2, c.y1 - 4);
          const step = Math.max(1, Math.floor(Math.min(bw, bh) / 60));
          for (let y = yS; y < yE; y += step) {
            for (let x = xS; x < xE; x += step) {
              if (!bin[y * sw + x]) continue;
              const hv = (bin[y * sw + x + 1] ? 1 : 0) + (bin[(y + 1) * sw + x] ? 1 : 0);
              const dg = ((bin[(y + 1) * sw + x + 1] && !bin[y * sw + x + 1]) ? 1 : 0) + ((bin[(y + 1) * sw + x - 1] && !bin[y * sw + x - 1]) ? 1 : 0);
              hvHits += hv; diagHits += dg;
            }
          }
          if (diagHits > hvHits * 0.30 && diagHits >= 12) continue;
        }
        // Reject empty geometric figures (e.g., nested fractal squares Hinh 5.2): require at least 2 populated cells across >= 2 rows
        const xBounds = clusterPositions(vLines.filter(v => v.x >= c.x0 - 4 && v.x <= c.x1 + 4 && v.y0 <= c.y1 && v.y1 >= c.y0).map(v => v.x), 8);
        const yBounds = clusterPositions(hLines.filter(h => h.y >= c.y0 - 4 && h.y <= c.y1 + 4 && h.x0 <= c.x1 && h.x1 >= c.x0).map(h => h.y), 8);
        if (xBounds.length >= 2 && yBounds.length >= 2) {
          let popCells = 0, popRows = 0;
          for (let r = 0; r < yBounds.length - 1; r++) {
            const ry0 = yBounds[r] + 4, ry1 = yBounds[r + 1] - 4;
            if (ry1 - ry0 < 6) continue;
            let rowHit = false;
            for (let cl = 0; cl < xBounds.length - 1; cl++) {
              const cx0 = xBounds[cl] + 4, cx1 = xBounds[cl + 1] - 4;
              if (cx1 - cx0 < 6) continue;
              let on = 0, tot = 0, trans = 0, actRows = 0;
              const sx = Math.max(1, Math.floor((cx1 - cx0) / 14)), sy = Math.max(1, Math.floor((ry1 - ry0) / 12));
              for (let y = ry0; y < ry1; y += sy) {
                let rowOn = 0, prevPx = 0, rowRuns = 0;
                for (let x = cx0; x < cx1; x += sx) {
                  tot++;
                  const px = bin[y * sw + x] ? 1 : 0;
                  if (px) { on++; rowOn++; if (!prevPx) rowRuns++; }
                  prevPx = px;
                }
                if (rowOn > 0) { actRows++; trans += rowRuns; }
              }
              const ratio = tot ? on / tot : 0;
              const avgCellRuns = actRows ? trans / actRows : 0;
              const hasRealGlyphContent = ratio >= 0.014 && ratio <= 0.36 && actRows >= 3 && (avgCellRuns >= 1.35 || (on >= 6 && ratio <= 0.25));
              if (hasRealGlyphContent) { popCells++; rowHit = true; }
            }
            if (rowHit) popRows++;
          }
          if (popRows < 2 && popCells < 3) continue;
        }
      }
      boxes.push({ x: c.x0, y: c.y0, w: bw, h: bh, conf: Math.min(0.96, 0.72 + c.hits * 0.02), reason: 'ruled-grid(' + (distinctY - 1) + 'x' + (effX - 1) + ')' });
    }
    return boxes;
  }

  function detectOpenHorizontalTables(hLinesRaw, vLinesRaw, sw, sh, bin, existingTables) {
    const out = [];
    const allH = mergeGridLines(hLinesRaw, true).filter(h => (h.x1 - h.x0 + 1) >= sw * 0.34).sort((a, b) => a.y - b.y);
    if (allH.length < 2) return out;

    const vLines = mergeGridLines(vLinesRaw, false);
    const touchesTallVert = h => vLines.some(v =>
      (v.y1 - v.y0 + 1) >= Math.max(20, sh * 0.04) &&
      v.x >= h.x0 - 8 && v.x <= h.x1 + 8 &&
      h.y >= v.y0 - 8 && h.y <= v.y1 + 8
    );

    const validateOpenGroup = grp => {
      if (!grp || grp.length < 2 || grp.length > 10) return null;
      const x0 = Math.max(0, Math.min(...grp.map(r => r.x0)));
      const x1 = Math.min(sw - 1, Math.max(...grp.map(r => r.x1)));
      const y0 = Math.max(0, grp[0].y);
      const y1 = Math.min(sh - 1, grp[grp.length - 1].y);
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (bw < sw * 0.34 || bh < 24 || bh > sh * 0.90) return null;
      const candBox = { x: x0, y: y0, w: bw, h: bh };
      if (existingTables.some(t => boxesOverlapPadding(t, candBox, 8))) return null;
      if (out.some(t => boxesOverlapPadding(t, candBox, 8))) return null;

      // Reject boxes spanned by vertical borders or Y-axes
      const vertHits = vLines.filter(v =>
        v.x >= x0 - 6 && v.x <= x1 + 6 &&
        v.y0 <= y1 && v.y1 >= y0 &&
        (v.y1 - v.y0) >= Math.max(20, bh * 0.48)
      );
      if (vertHits.length >= 1) return null;

      const rProj = new Float32Array(sh);
      for (let y = y0; y <= y1; y++) {
        let s = 0;
        const off = y * sw;
        for (let x = x0; x <= x1; x++) s += bin[off + x];
        rProj[y] = s / Math.max(1, bw);
      }
      let rowBands = 0, inRow = false, rLen = 0, bodyRows = 0;
      const colInk = new Int32Array(sw);
      for (let y = y0 + 2; y <= y1 - 2; y++) {
        const v = rProj[y];
        const isText = v > 0.008 && v < 0.42;
        if (isText) {
          bodyRows++;
          const off = y * sw;
          for (let x = x0; x <= x1; x++) if (bin[off + x]) colInk[x]++;
        }
        if (isText && !inRow) { inRow = true; rLen = 1; }
        else if (isText && inRow) { rLen++; }
        else if (!isText && inRow) { inRow = false; if (rLen >= 3) rowBands++; }
      }
      if (inRow && rLen >= 3) rowBands++;
      if (rowBands < 2 || bodyRows < 5) return null;

      // Verify at least 1 crisp persistent vertical whitespace gutter across body rows
      const minGutW = Math.max(12, Math.round(bw * 0.032));
      let gutCnt = 0, inGut = false, gS = 0;
      for (let x = x0 + 6; x <= x1 - 6; x++) {
        const dens = colInk[x] / bodyRows;
        if (dens <= 0.018 && !inGut) { inGut = true; gS = x; }
        else if ((dens > 0.018 || x === x1 - 6) && inGut) {
          inGut = false;
          if (x - gS >= minGutW) gutCnt++;
        }
      }
      if (gutCnt < 1) return null;
      return {
        x: x0, y: y0, w: bw, h: bh,
        ruleCount: grp.length,
        conf: Math.min(0.92, 0.76 + gutCnt * 0.04 + (grp.length >= 3 ? 0.02 : 0)),
        reason: 'open-rule-table(' + rowBands + 'x' + (gutCnt + 1) + ')'
      };
    };

    const freeH = allH.filter(h => !touchesTallVert(h));
    const pools = freeH.length >= 2 ? [freeH, allH] : [allH];
    for (const hLines of pools) {
      if (hLines.length < 2) continue;
      for (let i = 0; i < hLines.length; i++) {
        const grp = [hLines[i]];
        for (let j = i + 1; j < hLines.length && grp.length < 10; j++) {
          const prev = grp[grp.length - 1], cur = hLines[j];
          const ov = Math.min(prev.x1, cur.x1) - Math.max(prev.x0, cur.x0);
          const minW = Math.min(prev.x1 - prev.x0, cur.x1 - cur.x0);
          if (ov >= minW * 0.68 && cur.y - prev.y >= 10 && cur.y - grp[0].y <= sh * 0.88) {
            grp.push(cur);
          }
        }
        // Test longest valid contiguous prefix (handles e.g. 3-rule table above an unrelated divider/chart line)
        for (let len = grp.length; len >= 2; len--) {
          const res = validateOpenGroup(grp.slice(0, len));
          if (res) {
            out.push({ x: res.x, y: res.y, w: res.w, h: res.h, conf: res.conf, reason: res.reason });
            break;
          }
        }
      }
      if (out.length) break;
    }
    return out;
  }

  function insideAnyBox(x, y, boxes, pad) {
    const p = pad || 0;
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      if (x >= b.x - p && x <= b.x + b.w + p && y >= b.y - p && y <= b.y + b.h + p) return true;
    }
    return false;
  }

  // Strip thin horizontal ruled notebook lines on a cloned CCL binary map without breaking crossing vertical ink strokes
  function prepareCclBinaryAndDetectRules(bin, sw, sh, hLines, tableBoxes) {
    const out = new Uint8Array(bin);
    const nonTableH = hLines.filter(hl => {
      const mx = (hl.x0 + hl.x1) * 0.5;
      return (hl.x1 - hl.x0 + 1) >= sw * 0.46 && !insideAnyBox(mx, hl.y, tableBoxes);
    });
    const mergedY = clusterPositions(nonTableH.map(h => h.y), 4);
    let periodicCnt = 0;
    for (let i = 1; i < mergedY.length; i++) {
      const dy = mergedY[i] - mergedY[i - 1];
      if (dy >= 9 && dy <= sh * 0.11) periodicCnt++;
    }
    const isRuledPaper = mergedY.length >= 6 && periodicCnt >= 5;
    if (!isRuledPaper) return { cclBin: out, isRuledPaper: false };

    // Strip slightly curved/tilted horizontal ruled segments across vertical strips (preserving crossing vertical ink strokes)
    const strips = 8, stripW = Math.max(24, Math.ceil(sw / strips));
    for (let s = 0; s < strips; s++) {
      const sx0 = s * stripW, sx1 = Math.min(sw, sx0 + stripW), curW = sx1 - sx0;
      if (curW < 16) continue;
      for (let y = 2; y < sh - 2; y++) {
        if (insideAnyBox(sx0 + curW * 0.5, y, tableBoxes)) continue;
        let on = 0, thinOn = 0;
        const off = y * sw;
        for (let x = sx0; x < sx1; x++) {
          const v = bin[off + x] || bin[(y - 1) * sw + x] || bin[(y + 1) * sw + x];
          if (v) {
            on++;
            const abv = bin[(y - 2) * sw + x] || (y >= 3 && bin[(y - 3) * sw + x]);
            const blw = bin[(y + 2) * sw + x] || (y + 3 < sh && bin[(y + 3) * sw + x]);
            if (!(abv && blw)) thinOn++;
          }
        }
        if (on / curW >= 0.42 && thinOn / Math.max(1, on) >= 0.35 && !isThickSolidHoriz(bin, sw, sh, sx0, sx1 - 1, y)) {
          for (let x = sx0; x < sx1; x++) {
            const abv = (y >= 2 && bin[(y - 2) * sw + x]) && (y >= 3 && bin[(y - 3) * sw + x]);
            const blw = (y + 2 < sh && bin[(y + 2) * sw + x]) && (y + 3 < sh && bin[(y + 3) * sw + x]);
            if (!(abv && blw)) {
              out[off + x] = 0;
              if (bin[(y - 1) * sw + x] && !(y >= 3 && bin[(y - 3) * sw + x] && bin[(y + 1) * sw + x])) out[(y - 1) * sw + x] = 0;
              if (bin[(y + 1) * sw + x] && !(y + 3 < sh && bin[(y + 3) * sw + x] && bin[(y - 1) * sw + x])) out[(y + 1) * sw + x] = 0;
            }
          }
        }
      }
    }
    return { cclBin: out, isRuledPaper: true };
  }

  function cclRegionCandidates(bin, sw, sh, occupiedBoxes) {
    const vis = new Uint8Array(sw * sh);
    for (const ob of occupiedBoxes) {
      for (let y = Math.max(0, ob.y); y < Math.min(sh, ob.y + ob.h); y++) {
        for (let x = Math.max(0, ob.x); x < Math.min(sw, ob.x + ob.w); x++) vis[y * sw + x] = 1;
      }
    }
    const stk = [], comps = [];
    for (let i = 0; i < bin.length; i++) {
      if (!bin[i] || vis[i]) continue;
      vis[i] = 1; stk.push(i);
      let area = 0, minX = sw, maxX = -1, minY = sh, maxY = -1;
      while (stk.length) {
        const cur = stk.pop(), cy = (cur / sw) | 0, cx = cur - cy * sw;
        area++; if (cx < minX) minX = cx; if (cx > maxX) maxX = cx; if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
        if (cx > 0 && bin[cur - 1] && !vis[cur - 1]) { vis[cur - 1] = 1; stk.push(cur - 1); }
        if (cx + 1 < sw && bin[cur + 1] && !vis[cur + 1]) { vis[cur + 1] = 1; stk.push(cur + 1); }
        if (cy > 0 && bin[cur - sw] && !vis[cur - sw]) { vis[cur - sw] = 1; stk.push(cur - sw); }
        if (cy + 1 < sh && bin[cur + sw] && !vis[cur + sw]) { vis[cur + sw] = 1; stk.push(cur + sw); }
      }
      if (area < 7) continue;
      const bw = maxX - minX + 1, bh = maxY - minY + 1;
      comps.push({ x: minX, y: minY, w: bw, h: bh, area, fill: area / Math.max(1, bw * bh) });
    }
    return comps;
  }

  function computeBaselineJitter(pool, medH) {
    if (pool.length < 6) return 0;
    const sorted = pool.slice().sort((a, b) => (a.y + a.h / 2) - (b.y + b.h / 2));
    const rows = [];
    for (let i = 0; i < sorted.length; i++) {
      const c = sorted[i], cy = c.y + c.h / 2;
      if (!rows.length || Math.abs(cy - rows[rows.length - 1].cy) > Math.max(6, medH * 0.85)) {
        rows.push({ cy, cys: [cy] });
      } else {
        const r = rows[rows.length - 1];
        r.cys.push(cy);
        r.cy = (r.cy * (r.cys.length - 1) + cy) / r.cys.length;
      }
    }
    let jitSum = 0, jitCnt = 0;
    for (const r of rows) {
      if (r.cys.length < 4) continue;
      const sC = r.cys.slice().sort((a, b) => a - b);
      const medCy = sC[sC.length >> 1];
      let mad = 0;
      for (const v of sC) mad += Math.abs(v - medCy);
      jitSum += (mad / sC.length) / Math.max(1, medH);
      jitCnt++;
    }
    return jitCnt ? jitSum / jitCnt : 0;
  }

  function computeRunsPerRowAvg(bin, sw, sh, box) {
    const x0 = Math.max(0, box.x), y0 = Math.max(0, box.y);
    const x1 = Math.min(sw, box.x + box.w), y1 = Math.min(sh, box.y + box.h);
    let totalRuns = 0, activeRows = 0;
    const stepY = Math.max(1, Math.floor((y1 - y0) / 36));
    for (let y = y0; y < y1; y += stepY) {
      const off = y * sw;
      let runs = 0, prev = 0;
      for (let x = x0; x < x1; x++) {
        const cur = bin[off + x];
        if (cur && !prev) runs++;
        prev = cur;
      }
      if (runs > 0) { totalRuns += runs; activeRows++; }
    }
    return activeRows ? totalRuns / activeRows : 0;
  }

  function detectWaveCurveInBand(bin, sw, sh, box, runsPerRowAvg) {
    if (box.w < Math.max(48, sw * 0.10) || box.h < Math.max(16, sh * 0.045) || box.h > sh * 0.28) return false;
    if (box.w / Math.max(1, box.h) < 1.35 || runsPerRowAvg > 3.7) return false;
    const x0 = Math.max(0, box.x), y0 = Math.max(0, box.y);
    const x1 = Math.min(sw, box.x + box.w), y1 = Math.min(sh, box.y + box.h);
    const cols = Math.min(32, Math.max(12, Math.floor(box.w / 4)));
    const colW = (x1 - x0) / cols;
    const yMed = [];
    let inkCols = 0;
    for (let k = 0; k < cols; k++) {
      const cx0 = Math.floor(x0 + k * colW), cx1 = Math.min(x1, Math.ceil(x0 + (k + 1) * colW));
      let sy = 0, sc = 0;
      for (let x = cx0; x < cx1; x++) {
        for (let y = y0; y < y1; y++) {
          if (bin[y * sw + x]) { sy += y; sc++; }
        }
      }
      if (sc > 0) { yMed.push(sy / sc); inkCols++; }
    }
    if (inkCols < Math.floor(cols * 0.65) || yMed.length < 10) return false;
    let dirChanges = 0, prevDir = 0;
    const minAmp = Math.max(4, box.h * 0.14);
    let lastExt = yMed[0];
    for (let i = 1; i < yMed.length; i++) {
      const dy = yMed[i] - lastExt;
      if (Math.abs(dy) >= minAmp) {
        const d = dy > 0 ? 1 : -1;
        if (prevDir && d !== prevDir) dirChanges++;
        prevDir = d;
        lastExt = yMed[i];
      }
    }
    return dirChanges >= 1 && (Math.max(...yMed) - Math.min(...yMed)) >= box.h * 0.26;
  }

  function boxHasAxisPair(box, hLines, vLines) {
    const hHit = hLines.some(h => h.y >= box.y - 6 && h.y <= box.y + box.h + 6 && h.x1 >= box.x && h.x0 <= box.x + box.w && (h.x1 - h.x0) >= Math.max(28, box.w * 0.35));
    const vHit = vLines.some(v => v.x >= box.x - 6 && v.x <= box.x + box.w + 6 && v.y1 >= box.y && v.y0 <= box.y + box.h && (v.y1 - v.y0) >= Math.max(24, box.h * 0.35));
    return hHit && vHit;
  }

  // Detect hollow rectangular & rounded callout boxes enclosing horizontal text/formulas and erase only their outer rim in cclBin
  function stripTextCalloutFrames(cclBin, sw, sh, hLinesRaw, vLinesRaw, tableBoxes, rawCompsOpt) {
    const callouts = [];
    const covH = (y, x0, x1) => {
      let on = 0, tot = 0;
      const yA = Math.max(0, y - 2), yB = Math.min(sh - 1, y + 2);
      for (let x = Math.max(0, x0); x <= Math.min(sw - 1, x1); x++) {
        tot++;
        for (let yy = yA; yy <= yB; yy++) if (cclBin[yy * sw + x]) { on++; break; }
      }
      return tot ? on / tot : 0;
    };
    const covV = (x, y0, y1) => {
      let on = 0, tot = 0;
      const xA = Math.max(0, x - 2), xB = Math.min(sw - 1, x + 2);
      for (let y = Math.max(0, y0); y <= Math.min(sh - 1, y1); y++) {
        tot++;
        for (let xx = xA; xx <= xB; xx++) if (cclBin[y * sw + xx]) { on++; break; }
      }
      return tot ? on / tot : 0;
    };

    const tryStripBox = (x0, y0, x1, y1) => {
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (bw < sw * 0.16 || bh < Math.max(20, sh * 0.026) || bh > sh * 0.65) return false;
      if (insideAnyBox(x0 + bw * 0.5, y0 + bh * 0.5, tableBoxes)) return false;
      if (callouts.some(c => Math.abs(c.x - x0) <= 12 && Math.abs(c.y - y0) <= 12 && Math.abs(c.w - bw) <= 24)) return false;

      // Verify horizontal & vertical perimeter rim across central spans (works even with rounded corners!)
      const mx0 = x0 + Math.round(bw * 0.14), mx1 = x1 - Math.round(bw * 0.14);
      const my0 = y0 + Math.round(bh * 0.22), my1 = y1 - Math.round(bh * 0.22);
      if (mx1 <= mx0 + 10 || my1 <= my0 + 6) return false;
      const topC = Math.max(covH(y0, mx0, mx1), covH(y0 + 1, mx0, mx1));
      const botC = Math.max(covH(y1, mx0, mx1), covH(y1 - 1, mx0, mx1));
      const leftC = Math.max(covV(x0, my0, my1), covV(x0 + 1, my0, my1), covV(x0 + 2, my0, my1));
      const rightC = Math.max(covV(x1, my0, my1), covV(x1 - 1, my0, my1), covV(x1 - 2, my0, my1));
      if (topC < 0.72 || botC < 0.72 || leftC < 0.62 || rightC < 0.62) return false;

      const padI = Math.min(8, Math.max(5, Math.floor(Math.min(bw, bh) * 0.08)));
      const ix0 = Math.min(sw - 2, x0 + padI), ix1 = Math.max(ix0 + 1, x1 - padI);
      const iy0 = Math.min(sh - 2, y0 + padI), iy1 = Math.max(iy0 + 1, y1 - padI);
      const ib = { x: ix0, y: iy0, w: ix1 - ix0, h: iy1 - iy0 };
      if (ib.w < 24 || ib.h < 10) return false;

      // Check for internal full-height vertical dividers or diagonal geometry triangles/circles
      const interiorRuns = computeRunsPerRowAvg(cclBin, sw, sh, ib);
      let activeRows = 0, emptyRows = 0, diagHits = 0, hvHits = 0, maxColInk = 0;
      const colInk = new Int32Array(ib.w + 1);
      for (let y = iy0; y < iy1; y++) {
        let rOn = 0;
        const off = y * sw;
        for (let x = ix0; x < ix1; x++) {
          if (!cclBin[off + x]) continue;
          rOn++;
          colInk[x - ix0]++;
          if (x + 1 < ix1 && y + 1 < iy1) {
            const hv = (cclBin[off + x + 1] ? 1 : 0) + (cclBin[(y + 1) * sw + x] ? 1 : 0);
            const dg = ((cclBin[(y + 1) * sw + x + 1] && !cclBin[off + x + 1]) ? 1 : 0) + ((x > ix0 && cclBin[(y + 1) * sw + x - 1] && !cclBin[off + x - 1]) ? 1 : 0);
            hvHits += hv; diagHits += dg;
          }
        }
        if (rOn >= 3) activeRows++; else emptyRows++;
      }
      for (let k = 0; k < ib.w; k++) if (colInk[k] > maxColInk) maxColInk = colInk[k];
      const hasTallInternalLine = maxColInk >= ib.h * 0.72;
      const isDiagGeom = diagHits > hvHits * 0.30 && interiorRuns < 4.5;
      if (activeRows >= 5 && interiorRuns >= 2.2 && !isDiagGeom && !hasTallInternalLine) {
        callouts.push({ x: x0, y: y0, w: bw, h: bh });
        // Erase outer 4px perimeter edges + attached outer drop-shadow rim + rounded corner arcs cleanly
        const rim = 5;
        const cornerR = Math.min(22, Math.round(Math.min(bw, bh) * 0.40));
        const ex0 = Math.max(0, x0 - 2), ex1 = Math.min(sw - 1, x1 + 2);
        const ey0 = Math.max(0, y0 - 2), ey1 = Math.min(sh - 1, y1 + 2);
        for (let y = ey0; y <= Math.min(sh - 1, y0 + rim); y++) for (let x = ex0; x <= ex1; x++) cclBin[y * sw + x] = 0;
        for (let y = Math.max(0, y1 - rim); y <= ey1; y++) for (let x = ex0; x <= ex1; x++) cclBin[y * sw + x] = 0;
        for (let y = ey0; y <= ey1; y++) {
          for (let x = ex0; x <= Math.min(sw - 1, x0 + rim); x++) cclBin[y * sw + x] = 0;
          for (let x = Math.max(0, x1 - rim); x <= ex1; x++) cclBin[y * sw + x] = 0;
        }
        // Sweep thick bottom/right/left/top drop-shadows (up to +7px outward only if edge coverage matches border frame)
        for (let d = 3; d <= 8; d++) {
          if (y1 + d < sh && covH(y1 + d, mx0, mx1) >= 0.42) {
            for (let x = Math.max(0, x0 - 4); x <= Math.min(sw - 1, x1 + 8); x++) cclBin[(y1 + d) * sw + x] = 0;
          }
          if (x1 + d < sw && covV(x1 + d, my0, my1) >= 0.42) {
            for (let y = Math.max(0, y0 - 4); y <= Math.min(sh - 1, y1 + 8); y++) cclBin[y * sw + (x1 + d)] = 0;
          }
        }
        // Clear rounded-corner border pixels cleanly without touching inner text rows inside [ix0..ix1, iy0..iy1]
        for (let dy = 0; dy <= cornerR; dy++) {
          for (let dx = 0; dx <= cornerR; dx++) {
            const distFromArc = Math.abs(Math.hypot(cornerR - dx, cornerR - dy) - cornerR);
            if (distFromArc <= 4.5) {
              if (y0 + dy < iy0 + 3 || x0 + dx < ix0 + 3) cclBin[(y0 + dy) * sw + (x0 + dx)] = 0;
              if (y0 + dy < iy0 + 3 || x1 - dx > ix1 - 3) cclBin[(y0 + dy) * sw + (x1 - dx)] = 0;
              if (y1 - dy > iy1 - 3 || x0 + dx < ix0 + 3) cclBin[(y1 - dy) * sw + (x0 + dx)] = 0;
              if (y1 - dy > iy1 - 3 || x1 - dx > ix1 - 3) cclBin[(y1 - dy) * sw + (x1 - dx)] = 0;
            }
          }
        }
        return true;
      }
      return false;
    };

    // Pass A: Direct connected-component scan catches BOTH sharp & rounded-corner callouts regardless of vLine height
    if (Array.isArray(rawCompsOpt)) {
      for (const c of rawCompsOpt) {
        if (c.w >= sw * 0.16 && c.h >= Math.max(20, sh * 0.026) && c.h <= sh * 0.65 && c.fill < 0.36) {
          tryStripBox(c.x, c.y, c.x + c.w - 1, c.y + c.h - 1);
        }
      }
    }

    // Pass B: Pair residual horizontal rule lines in case top/bottom edges split around tiny notch/shadow
    const hLines = mergeGridLines(hLinesRaw, true).filter(h => !insideAnyBox((h.x0 + h.x1) * 0.5, h.y, tableBoxes));
    for (let i = 0; i < hLines.length; i++) {
      const top = hLines[i];
      if (top.x1 - top.x0 + 1 < sw * 0.16) continue;
      for (let j = i + 1; j < hLines.length; j++) {
        const bot = hLines[j];
        const bh = bot.y - top.y + 1;
        if (bh < Math.max(24, sh * 0.03) || bh > sh * 0.65) continue;
        const x0 = Math.max(0, Math.min(top.x0, bot.x0));
        const x1 = Math.min(sw - 1, Math.max(top.x1, bot.x1));
        if (tryStripBox(x0, top.y, x1, bot.y)) break;
      }
    }
    return callouts;
  }

  function classifyBandOrComp(bin, sw, sh, band, boxComps, ctxMeta) {
    const bw = Math.max(1, band.w), bh = Math.max(1, band.h);
    const meta = ctxMeta || {};
    const medCharH = meta.medCharH || 10;
    const isRuledPaper = Boolean(meta.isRuledPaper);
    const sigComps = boxComps.filter(c => c.area >= 9 && (c.w >= 3 || c.h >= 3));
    const isShortStrip = sh < 160 && sw / Math.max(1, sh) >= 3.0;
    const isWideProse = bw >= sw * 0.36 || sigComps.length > 20 || bh >= Math.max(24, medCharH * 2.2);
    const inCornerOrEdgeTag = band.x < sw * 0.14 || (band.x + bw) > sw * 0.86 || (bw < sw * 0.12 && sigComps.length <= 4);
    const isTopMargin = !isShortStrip && !isWideProse && inCornerOrEdgeTag && band.y < sh * 0.042 && bh < sh * 0.045;
    const isBotMargin = !isShortStrip && !isWideProse && inCornerOrEdgeTag && band.y + bh > sh * 0.958 && bh < sh * 0.045;
    if (isTopMargin) return { type: 'header', conf: 0.78, reason: 'top-margin' };
    if (isBotMargin) return { type: 'footer', conf: 0.78, reason: 'bottom-margin' };

    const largeComps = sigComps.filter(c => c.w > Math.max(36, sw * 0.055) && c.h > Math.max(36, sh * 0.055) && c.fill < 0.45 && !(c.w > sw * 0.9 && c.h > sh * 0.9));
    const smallComps = boxComps.filter(c => c.w < Math.max(16, medCharH * 1.4) && c.h < Math.max(16, medCharH * 1.4));
    const maxArea = sigComps.reduce((m, c) => Math.max(m, c.area), 0);
    const totalArea = sigComps.reduce((s, c) => s + c.area, 0);
    const aspect = bw / bh;
    const runsPerRowAvg = computeRunsPerRowAvg(bin, sw, sh, band);
    const hasAxisPair = Boolean(band.isAxisChart) || (Array.isArray(meta.hLines) && Array.isArray(meta.vLines) && boxHasAxisPair(band, meta.hLines, meta.vLines));
    const hasWaveCurve = Boolean(band.isWave) || detectWaveCurveInBand(bin, sw, sh, band, runsPerRowAvg);

    // Internal row ink profile inside the band for formula & figure checks
    const rowSum = new Int32Array(bh);
    const rowMaxRun = new Int32Array(bh);
    for (let y = 0; y < bh; y++) {
      let c = 0, curRun = 0, bestRun = 0;
      const off = (band.y + y) * sw;
      for (let x = band.x; x < band.x + bw; x++) {
        const px = bin[off + x];
        c += px;
        const hit = px || (y > 0 && bin[(band.y + y - 1) * sw + x]) || (y + 1 < bh && bin[(band.y + y + 1) * sw + x]);
        if (hit) {
          curRun++;
          if (curRun > bestRun) bestRun = curRun;
        } else {
          curRun = 0;
        }
      }
      rowSum[y] = c;
      rowMaxRun[y] = bestRun;
    }
    const yLo = Math.floor(bh * 0.22), yHi = Math.ceil(bh * 0.78);
    let midRuleY = -1, midRuleCount = 0;
    const minContigBar = Math.max(16, bw * 0.44);
    for (let y = yLo; y < yHi; y++) {
      if (rowSum[y] > bw * 0.42 && rowMaxRun[y] >= minContigBar) {
        midRuleCount++;
        if (midRuleY < 0 || rowMaxRun[y] > rowMaxRun[midRuleY]) midRuleY = y;
      }
    }
    const edgeBorder = bh >= 16 && (rowSum[0] > bw * 0.45 || rowSum[1] > bw * 0.45) && (rowSum[bh - 1] > bw * 0.45 || rowSum[bh - 2] > bw * 0.45);
    const hasMidFractionBar = !edgeBorder && midRuleCount >= 1 && midRuleCount <= Math.max(6, Math.round(bh * 0.24)) && bw < sw * 0.65 && aspect <= 10.5;
    let topInkSum = 0, topRows = 0, botInkSum = 0, botRows = 0;
    const splitY = midRuleY >= 0 ? midRuleY : Math.floor(bh * 0.5);
    for (let y = 0; y < splitY; y++) { if (rowSum[y] > 0) topRows++; topInkSum += rowSum[y]; }
    for (let y = Math.min(bh, splitY + 1); y < bh; y++) { if (rowSum[y] > 0) botRows++; botInkSum += rowSum[y]; }
    const topInkRatio = splitY > 0 ? topRows / splitY : 0;
    const botInkRatio = (bh - splitY - 1) > 0 ? botRows / (bh - splitY - 1) : 0;
    // Detect genuine 2D vertical bimodality (two distinct dense ink peaks separated by a central valley at 42%..58%)
    let topMax = 0, midMin = Infinity, botMax = 0;
    for (let y = 0; y < Math.floor(bh * 0.36); y++) if (rowSum[y] > topMax) topMax = rowSum[y];
    for (let y = Math.floor(bh * 0.42); y < Math.ceil(bh * 0.58); y++) if (rowSum[y] < midMin) midMin = rowSum[y];
    for (let y = Math.ceil(bh * 0.64); y < bh; y++) if (rowSum[y] > botMax) botMax = rowSum[y];
    const minPeak = Math.max(4, bw * 0.08);
    const hasVertBimodality = bh >= Math.max(20, medCharH * 2.05) && topMax >= minPeak && botMax >= minPeak && midMin <= Math.min(topMax, botMax) * 0.38;

    // Handwriting vs printed text metrics
    const cleanComps = sigComps.filter(c => c.h >= 5 && c.w >= 3 && c.area >= 12);
    const statComps = cleanComps.length >= 6 ? cleanComps : sigComps.filter(c => c.h >= 4 && c.w >= 2);
    const pool = statComps.length >= 4 ? statComps : (sigComps.length >= 4 ? sigComps : boxComps);
    let longConnCnt = 0, longConnRatio = 0, spread = 0, rowJitter = 0;
    if (pool.length >= 4) {
      const hs = pool.map(c => c.h).sort((a, b) => a - b);
      const medH = hs[hs.length >> 1] || 8;
      const p90 = hs[Math.min(hs.length - 1, Math.floor(hs.length * 0.9))];
      const p25 = hs[Math.floor(hs.length * 0.25)];
      spread = (p90 - p25) / Math.max(1, medH);
      longConnCnt = pool.filter(c => c.w > Math.max(13, medH * 2.15) && c.fill < 0.46 && c.h >= Math.max(5, medH * 0.55) && c.h <= Math.max(54, medH * 5)).length;
      longConnRatio = longConnCnt / Math.max(1, pool.length);
      rowJitter = computeBaselineJitter(pool, medH);
    }

    // 1) Figures / Coordinate Charts / Wave Diagrams (strictly guarded against chaining ruled notebook handwriting)
    const isFullPageBlob = bh > sh * 0.55 && sigComps.length > 45;
    const isWideStripBand = sw / Math.max(1, sh) >= 3.2 && sh < 200 && aspect >= 4.0;
    const cursiveLike = isRuledPaper && runsPerRowAvg >= 4.0 && longConnRatio >= 0.035;
    if (!isFullPageBlob && !cursiveLike && !isWideStripBand) {
      if (hasAxisPair && bh >= sh * 0.075 && bw >= sw * 0.06) {
        return { type: 'figure', conf: 0.91, reason: 'axis-chart' };
      }
      if (hasWaveCurve && runsPerRowAvg <= 3.9 && bh >= Math.max(16, sh * 0.045)) {
        return { type: 'figure', conf: 0.88, reason: 'wave-diagram' };
      }
      if (
        largeComps.length >= 1 &&
        bh >= sh * 0.08 &&
        aspect < 3.6 &&
        runsPerRowAvg <= 4.1 &&
        (sigComps.length <= 38 || (maxArea / Math.max(1, totalArea) >= 0.32 && sigComps.length <= 75))
      ) {
        return { type: 'figure', conf: 0.86, reason: 'chart-or-geometry-skeleton' };
      }
    }

    // 2) True 2D Mathematical Formulas (eliminates false positives on plain MCQ options & multi-line Vietnamese prose)
    const centered = Math.abs((band.x + bw / 2) - sw / 2) < sw * 0.24 && bw < sw * 0.70;
    const looksLikeMultiLineProse = !hasMidFractionBar && ((runsPerRowAvg >= 5.2 && bw >= sw * 0.28) || (sigComps.length >= 22 && bw >= sw * 0.34 && maxArea < medCharH * medCharH * 3.5));
    const trueStackedFraction = hasMidFractionBar && topInkRatio >= 0.14 && botInkRatio >= 0.14 && bh >= Math.max(16, medCharH * 1.65);
    const trueEquationCluster = centered && !looksLikeMultiLineProse && hasVertBimodality && bh >= Math.max(20, medCharH * 2.05) && bh <= sh * 0.20 && smallComps.length >= 3 && boxComps.length <= 48;
    if (trueStackedFraction || trueEquationCluster) {
      return { type: 'formula', conf: trueStackedFraction ? 0.84 : 0.77, reason: trueStackedFraction ? 'stacked-fraction' : 'math-2d-cluster' };
    }

    // 3) Handwriting vs Printed text (strictly guarded on non-ruled printed textbooks)
    const isDenseSmallPrinted = pool.length >= 80 && medCharH <= 9.5 && longConnRatio < 0.045 && rowJitter < 0.22;
    const hwConf = isRuledPaper ? 0.82 : 0.76;
    if (!isDenseSmallPrinted && (
      (longConnCnt >= (isRuledPaper ? 2 : 3) && (longConnRatio >= (isRuledPaper ? 0.03 : 0.045) || spread >= 0.90 || rowJitter >= 0.22)) ||
      (rowJitter >= (isRuledPaper ? 0.23 : 0.26) && spread >= 0.70) ||
      (spread >= 1.15 && longConnCnt >= 2)
    )) {
      return { type: 'handwriting', conf: hwConf, reason: rowJitter >= 0.23 ? 'baseline-jitter' : 'cursive-stroke' };
    }

    return { type: 'text', conf: 0.84, reason: 'dense-text-band' };
  }

  function resolveRegionOverlaps(regions, pageW, pageH) {
    if (!regions.length) return [];
    const pageArea = Math.max(1, pageW * pageH);
    const boxArea = b => Math.max(0, b.w) * Math.max(0, b.h);
    const interArea = (a, b) => {
      const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y);
      const x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
      return x1 > x0 && y1 > y0 ? (x1 - x0) * (y1 - y0) : 0;
    };
    const unionBox = (a, b) => {
      const x0 = Math.min(a.x, b.x), y0 = Math.min(a.y, b.y);
      return { x: x0, y: y0, w: Math.max(a.x + a.w, b.x + b.w) - x0, h: Math.max(a.y + a.h, b.y + b.h) - y0 };
    };

    let cur = regions.filter(r => r && r.box && r.box.w >= 4 && r.box.h >= 4).map(r => Object.assign({}, r, { box: Object.assign({}, r.box) }));
    // Step 1: Drop bloated container blobs wrapping >= 2 tighter sub-regions
    cur = cur.filter((outer, idx) => {
      const oa = boxArea(outer.box);
      if (oa < pageArea * 0.20 || outer.type === 'table' || outer.type === 'figure') return true;
      let wrapped = 0;
      for (let j = 0; j < cur.length; j++) {
        if (j === idx) continue;
        const inner = cur[j], ia = boxArea(inner.box);
        if (ia >= oa * 0.85) continue;
        if (interArea(outer.box, inner.box) >= ia * 0.65) wrapped++;
      }
      return wrapped < 2;
    });

    // Step 2: Resolve remaining nested & heavily overlapping pairs
    let changed = true, guard = 0;
    while (changed && guard < 16) {
      changed = false; guard++;
      cur.sort((a, b) => boxArea(b.box) - boxArea(a.box));
      for (let i = 0; i < cur.length && !changed; i++) {
        const a = cur[i], aa = boxArea(a.box);
        for (let j = i + 1; j < cur.length; j++) {
          const b = cur[j], ba = boxArea(b.box);
          const inter = interArea(a.box, b.box);
          if (inter <= 0) continue;
          const ovSmall = inter / Math.max(1, Math.min(aa, ba));
          const sameText = (a.type === 'text' || a.type === 'handwriting') && (b.type === 'text' || b.type === 'handwriting');
          if (a.type === 'table' || a.type === 'figure') {
            if (ovSmall >= 0.48 && b.type !== 'table') { cur.splice(j, 1); changed = true; break; }
          } else if (sameText && ovSmall >= 0.42) {
            const u = unionBox(a.box, b.box);
            if (boxArea(u) <= Math.max(aa, ba) * 1.48 && boxArea(u) < pageArea * 0.40) {
              a.box = u;
              a.type = a.type === 'handwriting' || b.type === 'handwriting' ? 'handwriting' : a.type;
              cur.splice(j, 1); changed = true; break;
            } else if (inter >= ba * 0.65) {
              cur.splice(j, 1); changed = true; break;
            }
          } else if ((a.type === 'formula' || b.type === 'formula') && ovSmall >= 0.48) {
            if (a.type === 'formula' && b.type === 'formula') {
              const u = unionBox(a.box, b.box);
              if (u.h <= Math.max(a.box.h, b.box.h) * 1.55 && boxArea(u) < pageArea * 0.25) {
                a.box = u;
                cur.splice(j, 1); changed = true; break;
              }
            } else if (a.type === 'formula' && ba < aa * 0.65) {
              cur.splice(j, 1); changed = true; break;
            }
          } else if (ovSmall >= 0.60 && a.type === b.type) {
            cur.splice(j, 1); changed = true; break;
          }
        }
      }
    }
    return cur;
  }

  function refineRegionTypesByPageContext(regions, isRuledPaper) {
    let textArea = 0, hwArea = 0, bodyCnt = 0;
    for (const r of regions) {
      if (r.type === 'text' || r.type === 'handwriting') {
        bodyCnt++;
        const a = r.box.w * r.box.h;
        if (r.type === 'text') textArea += a; else hwArea += a;
      }
    }
    if (bodyCnt < 3 || textArea + hwArea <= 0) return regions;
    const textShare = textArea / (textArea + hwArea);
    const hwShare = hwArea / (textArea + hwArea);
    if (!isRuledPaper && textShare >= 0.68) {
      return regions.map(r => (r.type === 'handwriting' && (r.conf || 0) < 0.88) ? Object.assign({}, r, { type: 'text', reason: 'page-printed-consensus' }) : r);
    }
    if ((isRuledPaper && hwShare >= 0.35) || hwShare >= 0.68) {
      return regions.map(r => (r.type === 'text' && r.box.y > 0 && (r.conf || 0) < 0.86 && r.reason !== 'page-printed-consensus') ? Object.assign({}, r, { type: 'handwriting', reason: 'page-handwriting-consensus' }) : r);
    }
    return regions;
  }

  function orderRegionsTwoCol(regions, origW) {
    if (regions.length < 2) return regions.map((r, i) => Object.assign({}, r, { order: i + 1 }));
    const xL = origW * 0.3, xR = origW * 0.7;
    let gutterX = -1, bestW = 0, curX = -1;
    const step = Math.max(4, Math.round(origW / 120));
    for (let x = xL; x <= xR; x += step) {
      const bodyRegs = regions.filter(r => r.type !== 'header' && r.type !== 'footer' && r.box.w < origW * 0.65);
      const crossed = bodyRegs.some(r => r.box.x < x && r.box.x + r.box.w > x);
      if (!crossed && bodyRegs.length >= 2) {
        if (curX < 0) curX = x;
        if (x - curX > bestW) { bestW = x - curX; gutterX = curX + bestW / 2; }
      } else curX = -1;
    }
    const headers = regions.filter(r => r.type === 'header').sort((a, b) => a.box.y - b.box.y);
    const footers = regions.filter(r => r.type === 'footer').sort((a, b) => a.box.y - b.box.y);
    const body = regions.filter(r => r.type !== 'header' && r.type !== 'footer');
    let sortedBody;
    if (gutterX > 0 && bestW >= origW * 0.03) {
      const left = body.filter(r => r.box.x + r.box.w / 2 < gutterX).sort((a, b) => a.box.y - b.box.y);
      const right = body.filter(r => r.box.x + r.box.w / 2 >= gutterX).sort((a, b) => a.box.y - b.box.y);
      if (left.length && right.length) sortedBody = left.concat(right);
      else sortedBody = body.sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
    } else {
      sortedBody = body.sort((a, b) => a.box.y - b.box.y || a.box.x - b.box.x);
    }
    return headers.concat(sortedBody).concat(footers).map((r, i) => Object.assign({}, r, { order: i + 1 }));
  }

  function boxesOverlapPadding(a, b, pad) {
    return a.x <= b.x + b.w + pad && a.x + a.w + pad >= b.x && a.y <= b.y + b.h + pad && a.y + a.h + pad >= b.y;
  }

  async function analyzeLayout(imageOrCanvas, opts) {
    opts = opts || {};
    const cv = await toCanvas(imageOrCanvas);
    try {
      const { bin, sw, sh, scX, scY } = getBinaryMap(cv, 840);
      const { hLines, vLines } = findLineRuns(bin, sw, sh, Math.max(40, Math.round(sw * 0.14)), Math.max(22, Math.round(sh * 0.038)));
      const tableCands = clusterTableBoxes(hLines, vLines, sw, sh, bin);
      const { cclBin, isRuledPaper } = prepareCclBinaryAndDetectRules(bin, sw, sh, hLines, tableCands);
      if (!isRuledPaper) {
        const openTables = detectOpenHorizontalTables(hLines, vLines, sw, sh, bin, tableCands);
        for (const ot of openTables) tableCands.push(ot);
      }
      const initComps = cclRegionCandidates(cclBin, sw, sh, tableCands);
      const calloutBoxes = !isRuledPaper ? stripTextCalloutFrames(cclBin, sw, sh, hLines, vLines, tableCands, initComps) : [];
      const rawComps = calloutBoxes.length ? cclRegionCandidates(cclBin, sw, sh, tableCands) : initComps;

      const regions = [];
      for (const t of tableCands) {
        regions.push({
          id: 'reg_' + (regions.length + 1), type: 'table',
          box: { x: Math.round(t.x * scX), y: Math.round(t.y * scY), w: Math.round(t.w * scX), h: Math.round(t.h * scY) },
          conf: t.conf, reason: t.reason
        });
      }

      // Filter border/spiral noise before estimating median character height
      const isPageBorder = c => (c.w > sw * 0.90 && c.h < 12) || (c.h > sh * 0.88 && c.w < 14) ||
        ((c.x < sw * 0.018 || c.x + c.w > sw * 0.982) && c.w < sw * 0.045 && c.h > sh * 0.08);
      const comps = rawComps.filter(c => !isPageBorder(c));
      const glyphHs = comps.filter(c => c.h >= 5 && c.h <= sh * 0.08 && c.w <= sw * 0.14 && c.area >= 10).map(c => c.h).sort((a, b) => a - b);
      const medCharH = glyphHs.length ? Math.max(6, Math.min(28, glyphHs[glyphHs.length >> 1])) : 10;

      const isWideStrip = sh < 200 && sw / Math.max(1, sh) >= 3.2;

      // Helper to detect circular / donut pie chart silhouettes directly in page layout
      const isCircularPieComp = c => {
        const asp = c.w / Math.max(1, c.h);
        if (asp < 0.72 || asp > 1.38 || c.w < Math.max(46, sw * 0.075) || c.h < Math.max(46, sh * 0.065)) return false;
        const cx = c.x + c.w * 0.5, cy = c.y + c.h * 0.5, rad = Math.min(c.w, c.h) * 0.45;
        let rimHits = 0;
        const samples = 24;
        for (let k = 0; k < samples; k++) {
          const ang = (k / samples) * Math.PI * 2;
          let found = false;
          for (let dr = -3; dr <= 3 && !found; dr++) {
            const px = Math.round(cx + Math.cos(ang) * (rad + dr));
            const py = Math.round(cy + Math.sin(ang) * (rad + dr));
            if (px >= 0 && px < sw && py >= 0 && py < sh && cclBin[py * sw + px]) found = true;
          }
          if (found) rimHits++;
        }
        return rimHits / samples >= 0.66;
      };

      // Extract true graphical figures (axis charts, pie charts, wave diagrams, geometry skeletons, mascots) BEFORE line banding
      const figSeeds = [], usedComp = new Uint8Array(comps.length), compactFigCands = [];
      if (!isWideStrip) {
        for (let i = 0; i < comps.length; i++) {
          const c = comps[i];
          const inCallout = calloutBoxes.some(cb => c.x >= cb.x - 12 && c.x + c.w <= cb.x + cb.w + 12 && c.y >= cb.y - 12 && c.y + c.h <= cb.y + cb.h + 12);
          const isCornerMarginTag = (c.y < sh * 0.05 || c.y + c.h > sh * 0.945) && c.h < sh * 0.048 && c.w < sw * 0.14;
          const runs = computeRunsPerRowAvg(cclBin, sw, sh, c);
          const isBoldBannerHeading = c.h <= medCharH * 1.9 && c.w >= c.h * 2.4 && runs >= 3.6;
          const isPie = !inCallout && isCircularPieComp(c);
          const isPrimaryGraphic = !inCallout && !isCornerMarginTag && !isBoldBannerHeading && (isPie || (c.w >= Math.max(30, sw * 0.038) && c.h >= Math.max(28, sh * 0.034) && c.fill < 0.65 && c.area >= 120 && runs <= 4.1 && !(c.w > sw * 0.88 && c.h > sh * 0.88)));
          const isWave = !isRuledPaper && detectWaveCurveInBand(cclBin, sw, sh, c, runs);
          const isAxis = !isRuledPaper && !inCallout && c.w >= sw * 0.06 && c.h >= sh * 0.075 && boxHasAxisPair(c, hLines, vLines);
          if (isPrimaryGraphic || isWave || isAxis) {
            usedComp[i] = 1;
            figSeeds.push({ x: c.x, y: c.y, w: c.w, h: c.h, comps: [c], isWave, isAxisChart: isAxis, isPieChart: isPie, isFigureSeed: true });
          } else if (!inCallout && !isCornerMarginTag && !isBoldBannerHeading && c.w >= Math.max(24, sw * 0.028) && c.h >= Math.max(22, sh * 0.025) && c.w < sw * 0.18 && c.h < sh * 0.10 && c.fill < 0.82 && c.area >= 95 && runs <= 4.8) {
            compactFigCands.push({ idx: i, c });
          }
        }
        // Promote compact mascot/illustration vector parts ONLY when adjacent to an existing primary graphic seed
        let addedCompact = true;
        const mascotPad = Math.max(16, Math.round(medCharH * 2.5));
        while (addedCompact && compactFigCands.length && figSeeds.length) {
          addedCompact = false;
          for (let ci = compactFigCands.length - 1; ci >= 0; ci--) {
            const { idx, c } = compactFigCands[ci];
            if (figSeeds.some(f => f.w < sw * 0.45 && f.h < sh * 0.45 && boxesOverlapPadding(f, c, mascotPad))) {
              usedComp[idx] = 1;
              figSeeds.push({ x: c.x, y: c.y, w: c.w, h: c.h, comps: [c], isWave: false, isAxisChart: false, isFigureSeed: true });
              compactFigCands.splice(ci, 1);
              addedCompact = true;
            }
          }
        }
        // Also detect axis pairs whose vertical & horizontal segments barely miss by 2-6px (strictly excluding stripped callouts)
        const nonTableHL = hLines.filter(h => !insideAnyBox((h.x0 + h.x1) * 0.5, h.y, tableCands, 8) && !insideAnyBox((h.x0 + h.x1) * 0.5, h.y, calloutBoxes, 14) && (h.x1 - h.x0) >= Math.max(36, sw * 0.065) && (h.x1 - h.x0) <= sw * 0.65);
        const nonTableVL = vLines.filter(v => !insideAnyBox(v.x, (v.y0 + v.y1) * 0.5, tableCands, 8) && !insideAnyBox(v.x, (v.y0 + v.y1) * 0.5, calloutBoxes, 14) && (v.y1 - v.y0) >= Math.max(28, sh * 0.055) && (v.y1 - v.y0) <= sh * 0.55);
        for (const hl of nonTableHL) {
          for (const vl of nonTableVL) {
            if (vl.x >= hl.x0 - 10 && vl.x <= hl.x1 + 10 && hl.y >= vl.y0 - 10 && hl.y <= vl.y1 + 10) {
              const axBox = {
                x: Math.max(0, Math.min(hl.x0, vl.x) - 6),
                y: Math.max(0, Math.min(hl.y, vl.y0) - 6),
                w: Math.max(hl.x1, vl.x + 8) - Math.min(hl.x0, vl.x) + 12,
                h: Math.max(hl.y + 8, vl.y1) - Math.min(hl.y, vl.y0) + 12,
                comps: [], isAxisChart: true, isFigureSeed: true
              };
              const hitsCallout = calloutBoxes.some(cb => boxesOverlapPadding(axBox, cb, 12));
              if (!hitsCallout && !figSeeds.some(f => boxesOverlapPadding(f, axBox, 6))) figSeeds.push(axBox);
            }
          }
        }
      }
      // Merge overlapping/adjacent figure seeds (groups multi-part mascots/illustrations cleanly)
      let figMerged = true;
      while (figMerged) {
        figMerged = false;
        for (let i = 0; i < figSeeds.length && !figMerged; i++) {
          for (let j = i + 1; j < figSeeds.length; j++) {
            const bothCompact = figSeeds[i].w < sw * 0.45 && figSeeds[j].w < sw * 0.45 && figSeeds[i].h < sh * 0.45 && figSeeds[j].h < sh * 0.45;
            const padM = bothCompact ? Math.max(16, Math.round(medCharH * 2.0)) : Math.max(6, Math.round(medCharH * 0.6));
            if (boxesOverlapPadding(figSeeds[i], figSeeds[j], padM)) {
              const nx = Math.min(figSeeds[i].x, figSeeds[j].x), ny = Math.min(figSeeds[i].y, figSeeds[j].y);
              figSeeds[i].w = Math.max(figSeeds[i].x + figSeeds[i].w, figSeeds[j].x + figSeeds[j].w) - nx;
              figSeeds[i].h = Math.max(figSeeds[i].y + figSeeds[i].h, figSeeds[j].y + figSeeds[j].h) - ny;
              figSeeds[i].x = nx; figSeeds[i].y = ny;
              figSeeds[i].comps = figSeeds[i].comps.concat(figSeeds[j].comps);
              figSeeds[i].isWave = figSeeds[i].isWave || figSeeds[j].isWave;
              figSeeds[i].isAxisChart = figSeeds[i].isAxisChart || figSeeds[j].isAxisChart;
              figSeeds[i].isPieChart = figSeeds[i].isPieChart || figSeeds[j].isPieChart;
              figSeeds.splice(j, 1); figMerged = true; break;
            }
          }
        }
      }
      // Detect pie circles even if white wedge dividers split individual slices prior to merge
      for (const fb of figSeeds) {
        if (!fb.isPieChart && isCircularPieComp(fb)) fb.isPieChart = true;
      }
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < comps.length; i++) {
          if (usedComp[i]) continue;
          const c = comps[i];
          for (const fb of figSeeds) {
            const isChartLike = Boolean(fb.isAxisChart || fb.isWave || fb.isPieChart);
            const figPad = isChartLike ? Math.max(24, Math.round(medCharH * 2.6)) : Math.max(7, Math.round(medCharH * 1.0));
            const maxLblW = isChartLike ? medCharH * 6.5 : medCharH * 3.8;
            const insideStrict = c.x >= fb.x - 4 && c.x + c.w <= fb.x + fb.w + 4 && c.y >= fb.y - 4 && c.y + c.h <= fb.y + fb.h + 4;
            const tightLabel = c.w <= maxLblW && c.h <= medCharH * 2.3 && c.x >= fb.x - figPad && c.x + c.w <= fb.x + fb.w + figPad && c.y >= fb.y - figPad && c.y + c.h <= fb.y + fb.h + figPad;
            if (insideStrict || tightLabel) {
              fb.comps.push(c); usedComp[i] = 1;
              const nx = Math.min(fb.x, c.x), ny = Math.min(fb.y, c.y);
              fb.w = Math.max(fb.x + fb.w, c.x + c.w) - nx;
              fb.h = Math.max(fb.y + fb.h, c.y + c.h) - ny;
              fb.x = nx; fb.y = ny;
              break;
            }
          }
        }
      }

      const obstacles = tableCands.concat(figSeeds);
      function crossesObstacle(a, b) {
        const x0 = Math.min(a.x, b.x), y0 = Math.min(a.y, b.y);
        const x1 = Math.max(a.x + a.w, b.x + b.w), y1 = Math.max(a.y + a.h, b.y + b.h);
        const uArea = Math.max(1, (x1 - x0) * (y1 - y0));
        for (const ob of obstacles) {
          const ix = Math.min(x1, ob.x + ob.w) - Math.max(x0, ob.x);
          const iy = Math.min(y1, ob.y + ob.h) - Math.max(y0, ob.y);
          if (ix > 4 && iy > 4 && (ix * iy) / Math.min(uArea, Math.max(1, ob.w * ob.h)) > 0.06) return true;
        }
        return false;
      }

      // Build tight single-line text bands without dropping tall bands from overlap checks
      const remComps = comps.filter((_c, idx) => !usedComp[idx]).sort((a, b) => a.y - b.y || a.x - b.x);
      const bands = [];
      const maxSingleLineH = isWideStrip ? Math.max(36, sh * 0.96) : Math.max(24, Math.round(medCharH * 2.8));
      const maxGapX = isWideStrip ? Math.max(28, sh * 1.1) : Math.min(sw * 0.055, Math.max(16, Math.round(medCharH * 2.45)));
      const isFlatFractionBarComp = c => c.h <= 4 && c.w >= Math.max(8, medCharH * 0.72) && c.w >= c.h * 3.0 && c.fill >= 0.70;

      for (const c of remComps) {
        let placed = false;
        const cIsFracBar = !isWideStrip && isFlatFractionBarComp(c);
        for (let bi = bands.length - 1; bi >= 0 && !cIsFracBar; bi--) {
          const b = bands[bi];
          if (b.comps.length === 1 && isFlatFractionBarComp(b.comps[0])) continue;
          if (c.y > b.y + b.h + Math.max(18, medCharH * 1.8)) break;
          const yOv = Math.min(b.y + b.h, c.y + c.h) - Math.max(b.y, c.y);
          const minH = Math.max(1, Math.min(b.h, c.h));
          const cyDiff = Math.abs((b.y + b.h / 2) - (c.y + c.h / 2));
          const isDiacriticAttach = c.h <= medCharH * 0.65 && c.w <= medCharH * 1.6 && c.x >= b.x - 4 && c.x + c.w <= b.x + b.w + 4 && c.y <= b.y + b.h + Math.max(5, medCharH * 0.55) && c.y + c.h >= b.y - Math.max(5, medCharH * 0.55);
          const sameRow = isDiacriticAttach || yOv >= minH * 0.24 || cyDiff <= Math.max(4, medCharH * 0.58);
          const gapX = Math.max(c.x - (b.x + b.w), b.x - (c.x + c.w));
          if (!sameRow || gapX > maxGapX) continue;
          const ny = Math.min(b.y, c.y), nh = Math.max(b.y + b.h, c.y + c.h) - ny;
          if (!isWideStrip && nh > maxSingleLineH && !isDiacriticAttach) continue;
          if (!isWideStrip && crossesObstacle(b, c)) continue;
          const nx = Math.min(b.x, c.x);
          b.w = Math.max(b.x + b.w, c.x + c.w) - nx;
          b.h = nh; b.x = nx; b.y = ny; b.comps.push(c);
          placed = true; break;
        }
        if (!placed) bands.push({ x: c.x, y: c.y, w: c.w, h: c.h, comps: [c] });
      }

      function unionBand(dst, src) {
        const nx = Math.min(dst.x, src.x), ny = Math.min(dst.y, src.y);
        dst.w = Math.max(dst.x + dst.w, src.x + src.w) - nx;
        dst.h = Math.max(dst.y + dst.h, src.y + src.h) - ny;
        dst.x = nx; dst.y = ny;
        dst.comps = dst.comps.concat(src.comps);
      }

      // Pass 1: Merge horizontal fragments on the same row without bridging wide MCQ column gutters
      let changed = true;
      while (changed) {
        changed = false;
        bands.sort((a, b) => a.y - b.y || a.x - b.x);
        for (let i = 0; i < bands.length && !changed; i++) {
          for (let j = i + 1; j < bands.length; j++) {
            const a = bands[i], b = bands[j];
            if (b.y > a.y + a.h + 8) break;
            if (!isWideStrip && (a.h > maxSingleLineH || b.h > maxSingleLineH)) continue;
            if (!isWideStrip && ((a.comps.length === 1 && isFlatFractionBarComp(a.comps[0])) || (b.comps.length === 1 && isFlatFractionBarComp(b.comps[0])))) continue;
            const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
            const minH = Math.max(1, Math.min(a.h, b.h));
            const cyDiff = Math.abs((a.y + a.h / 2) - (b.y + b.h / 2));
            if (!isWideStrip && yOv < minH * 0.32 && cyDiff > Math.max(5, medCharH * 0.55)) continue;
            const gapX = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
            if (gapX > maxGapX) continue;
            if (!isWideStrip && crossesObstacle(a, b)) continue;
            unionBand(a, b);
            bands.splice(j, 1);
            changed = true; break;
          }
        }
      }

      // Pass 1.5: Lock genuine 2D stacked fraction formulas before paragraph merging (tightly excludes bold headings like "BÀI TẬP")
      const ctxMeta = { medCharH, isRuledPaper, hLines, vLines };
      bands.sort((a, b) => a.y - b.y || a.x - b.x);
      for (let i = 0; i < bands.length; i++) {
        const bar = bands[i];
        if (bar.lockedFormula || bar.h > Math.max(6, medCharH * 0.45) || bar.comps.length > 2 || bar.w < 8 || bar.w > sw * 0.46 || bar.w < bar.h * 3.0) continue;
        // Verify horizontal bar fill ratio
        const midY = bar.y + (bar.h >> 1);
        let onBar = 0;
        for (let x = bar.x; x < bar.x + bar.w; x++) if (cclBin[midY * sw + x]) onBar++;
        if (onBar / Math.max(1, bar.w) < 0.62) continue;
        let topIdx = -1, botIdx = -1;
        for (let k = 0; k < bands.length; k++) {
          if (k === i || bands[k].lockedFormula) continue;
          const cand = bands[k];
          if (cand.w > Math.max(bar.w * 2.5, medCharH * 6.5) || cand.h > Math.max(22, medCharH * 2.2)) continue;
          const xOv = Math.min(bar.x + bar.w, cand.x + cand.w) - Math.max(bar.x, cand.x);
          if (xOv < Math.min(bar.w, cand.w) * 0.42) continue;
          const gapAbove = bar.y - (cand.y + cand.h);
          const gapBelow = cand.y - (bar.y + bar.h);
          if (gapAbove >= -3 && gapAbove <= Math.max(14, medCharH * 1.35)) topIdx = k;
          if (gapBelow >= -3 && gapBelow <= Math.max(14, medCharH * 1.35)) botIdx = k;
        }
        if (topIdx >= 0 && botIdx >= 0 && topIdx !== botIdx) {
          const drop = [topIdx, botIdx].sort((u, v) => v - u);
          unionBand(bar, bands[topIdx]);
          unionBand(bar, bands[botIdx]);
          bar.lockedFormula = true;
          for (const dIdx of drop) {
            if (dIdx < i) i--;
            bands.splice(dIdx, 1);
          }
        }
      }

      // Pass 1.6: Stitch inline equations containing stacked fractions (e.g. "cos(-11π/4) = ...") horizontally before paragraph pass
      let eqChanged = true;
      const maxInlineEqH = isWideStrip ? sh : Math.max(54, Math.round(medCharH * 5.2));
      while (eqChanged && !isWideStrip) {
        eqChanged = false;
        bands.sort((a, b) => a.x - b.x || a.y - b.y);
        for (let i = 0; i < bands.length && !eqChanged; i++) {
          const a = bands[i];
          if (!a.lockedFormula) continue;
          for (let j = 0; j < bands.length; j++) {
            if (i === j) continue;
            const b = bands[j];
            if (!b.lockedFormula && (b.h > maxInlineEqH || b.w > sw * 0.72)) continue;
            const gapX = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
            if (gapX > Math.max(20, medCharH * 2.2)) continue;
            const yOv = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
            const cyDiff = Math.abs((a.y + a.h / 2) - (b.y + b.h / 2));
            if (yOv < Math.min(a.h, b.h) * 0.16 && cyDiff > Math.max(10, medCharH * 1.45)) continue;
            const nh = Math.max(a.y + a.h, b.y + b.h) - Math.min(a.y, b.y);
            const nw = Math.max(a.x + a.w, b.x + b.w) - Math.min(a.x, b.x);
            if (nh > maxInlineEqH || nw > sw * 0.94) continue;
            if (crossesObstacle(a, b)) continue;
            unionBand(a, b);
            a.lockedFormula = true;
            bands.splice(j, 1);
            eqChanged = true; break;
          }
        }
      }

      // Pass 2: Merge closely spaced same-column prose lines into paragraphs (never swallowing columns/figures/formulas)
      changed = true;
      while (changed) {
        changed = false;
        bands.sort((a, b) => a.y - b.y || a.x - b.x);
        for (let i = 0; i < bands.length && !changed; i++) {
          const a = bands[i];
          if (a.lockedFormula || a.h > sh * 0.34) continue;
          const clsA = classifyBandOrComp(cclBin, sw, sh, a, a.comps, ctxMeta);
          if (clsA.type !== 'text' && clsA.type !== 'handwriting') continue;
          for (let j = i + 1; j < bands.length; j++) {
            const b = bands[j];
            if (b.lockedFormula) continue;
            const gapY = b.y - (a.y + a.h);
            const minH = Math.max(1, Math.min(a.h, b.h));
            if (gapY > Math.max(8, Math.min(medCharH * 0.95, minH * 0.92))) break;
            if (gapY < -Math.max(4, medCharH * 0.3)) continue;
            if (a.h + b.h + Math.max(0, gapY) > sh * 0.36) continue;
            const xOv = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
            if (xOv < Math.min(a.w, b.w) * 0.35) continue;
            const wRatio = Math.min(a.w, b.w) / Math.max(1, Math.max(a.w, b.w));
            if (wRatio < 0.42 && gapY > medCharH * 0.55) continue;
            if (crossesObstacle(a, b)) continue;
            const uBox = { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.max(a.x + a.w, b.x + b.w) - Math.min(a.x, b.x), h: Math.max(a.y + a.h, b.y + b.h) - Math.min(a.y, b.y) };
            // Do not bridge across a third unrelated block
            let hitsOther = false;
            for (let k = 0; k < bands.length; k++) {
              if (k === i || k === j) continue;
              if (boxesOverlapPadding(uBox, bands[k], -2)) { hitsOther = true; break; }
            }
            if (hitsOther) continue;
            const clsB = classifyBandOrComp(cclBin, sw, sh, b, b.comps, ctxMeta);
            if (clsB.type !== 'text' && clsB.type !== 'handwriting') continue;
            unionBand(a, b);
            bands.splice(j, 1);
            changed = true; break;
          }
        }
      }

      for (const fb of figSeeds) bands.push(fb);

      for (const b of bands) {
        if (b.w < 10 && b.h < 10) continue;
        const cls = b.isFigureSeed
          ? { type: 'figure', conf: b.isAxisChart ? 0.91 : (b.isWave ? 0.88 : 0.86), reason: b.isAxisChart ? 'axis-chart' : (b.isWave ? 'wave-diagram' : 'chart-or-geometry-skeleton') }
          : (b.lockedFormula
              ? { type: 'formula', conf: 0.86, reason: 'stacked-fraction' }
              : classifyBandOrComp(cclBin, sw, sh, b, b.comps, ctxMeta));
        regions.push({
          id: 'reg_' + (regions.length + 1), type: cls.type,
          box: {
            x: Math.max(0, Math.round(b.x * scX) - 4),
            y: Math.max(0, Math.round(b.y * scY) - 4),
            w: Math.min(cv.width, Math.round(b.w * scX) + 8),
            h: Math.min(cv.height, Math.round(b.h * scY) + 8)
          },
          conf: cls.conf, reason: cls.reason
        });
      }

      const resolved = resolveRegionOverlaps(regions, cv.width, cv.height);
      const contextual = refineRegionTypesByPageContext(resolved, isRuledPaper);
      // Never tag line 2 or an overlapping top prose line as page header when a wide paragraph starts above/alongside it
      for (const hr of contextual) {
        if (hr.type === 'header' && contextual.some(o => o !== hr && (o.type === 'text' || o.type === 'formula') && o.box.w >= cv.width * 0.40 && o.box.y <= hr.box.y + 8)) {
          hr.type = 'text';
          hr.reason = 'prose-near-top';
        }
      }

      // Apply user hints override if passed
      if (Array.isArray(opts.hints)) {
        for (const h of opts.hints) {
          const tgt = contextual.find((r, idx) => (h.id && r.id === h.id) || (h.index != null && idx === h.index) || (h.box && Math.abs(r.box.x - h.box.x) <= 10 && Math.abs(r.box.y - h.box.y) <= 10));
          if (tgt && h.type) { tgt.type = h.type; tgt.conf = 1; tgt.reason = 'user-hint'; }
        }
      }

      const ordered = orderRegionsTwoCol(contextual, cv.width).map((r, i) => Object.assign({}, r, { id: 'reg_' + (i + 1) }));
      return { regions: ordered, width: cv.width, height: cv.height, stats: { isRuledPaper, medCharH, calloutsStripped: calloutBoxes.length } };
    } finally { freeCanvas(cv); }
  }

  /* ================= 2B. BẢNG (ocr-table) ================= */
  function clusterPositions(vals, minGap) {
    if (!vals.length) return [];
    const sorted = vals.slice().sort((a, b) => a - b);
    const out = [[sorted[0]]];
    for (let i = 1; i < sorted.length; i++) {
      if (sorted[i] - out[out.length - 1][out[out.length - 1].length - 1] <= minGap) out[out.length - 1].push(sorted[i]);
      else out.push([sorted[i]]);
    }
    return out.map(g => Math.round(g.reduce((a, b) => a + b, 0) / g.length));
  }

  function tableCellsToOutputs(cells, rows, cols) {
    const grid = Array.from({ length: rows }, () => new Array(cols).fill(''));
    for (const c of cells) if (grid[c.r] && c.c < cols) grid[c.r][c.c] = (c.text || '').replace(/\n+/g, ' ').trim();
    const mdLines = [];
    if (rows > 0 && cols > 0) {
      mdLines.push('| ' + grid[0].map(v => v.replace(/\|/g, '\\|')).join(' | ') + ' |');
      mdLines.push('| ' + new Array(cols).fill('---').join(' | ') + ' |');
      for (let r = 1; r < rows; r++) mdLines.push('| ' + grid[r].map(v => v.replace(/\|/g, '\\|')).join(' | ') + ' |');
    }
    const md = mdLines.join('\n');
    const html = '<table>' + cellsToHtmlRows(cells, rows, cols) + '</table>';
    const escCsv = v => (/[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v);
    const csv = grid.map(r => r.map(escCsv).join(',')).join('\n');
    return { md, html, csv };
  }

  function cellsToHtmlRows(cells, rows, cols) {
    const map = new Map();
    const covered = new Set();
    for (const c of cells) {
      map.set(c.r + ':' + c.c, c);
      for (let dr = 0; dr < (c.rs || 1); dr++) {
        for (let dc = 0; dc < (c.cs || 1); dc++) {
          if (dr || dc) covered.add((c.r + dr) + ':' + (c.c + dc));
        }
      }
    }
    let h = '';
    for (let r = 0; r < rows; r++) {
      h += '<tr>';
      for (let c = 0; c < cols; c++) {
        if (covered.has(r + ':' + c)) continue;
        const cell = map.get(r + ':' + c) || { r, c, rs: 1, cs: 1, text: '' };
        const tag = r === 0 ? 'th' : 'td';
        h += '<' + tag + (cell.rs > 1 ? ' rowspan="' + cell.rs + '"' : '') + (cell.cs > 1 ? ' colspan="' + cell.cs + '"' : '') + '>' + E(cell.text) + '</' + tag + '>';
      }
      h += '</tr>';
    }
    return h;
  }

  function stripCellPerimeterGridInk(ctx, w, h) {
    if (w < 8 || h < 8) return;
    const id = ctx.getImageData(0, 0, w, h), d = id.data;
    const maxStrip = 6, cov = 0.60;
    let changed = false;
    const darkAt = (x, y) => {
      const p = (y * w + x) * 4;
      return (0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]) < 170;
    };
    const clearRow = y => {
      changed = true;
      for (let x = 0; x < w; x++) {
        const p = (y * w + x) * 4;
        d[p] = 255; d[p + 1] = 255; d[p + 2] = 255; d[p + 3] = 255;
      }
    };
    const clearCol = x => {
      changed = true;
      for (let y = 0; y < h; y++) {
        const p = (y * w + x) * 4;
        d[p] = 255; d[p + 1] = 255; d[p + 2] = 255; d[p + 3] = 255;
      }
    };
    for (let dy = 0; dy < maxStrip && dy < h; dy++) {
      let topD = 0, botD = 0;
      for (let x = 0; x < w; x++) {
        if (darkAt(x, dy)) topD++;
        if (darkAt(x, h - 1 - dy)) botD++;
      }
      if (topD / w >= cov) clearRow(dy); else if (dy > 0) break;
      if (botD / w >= cov) clearRow(h - 1 - dy);
    }
    for (let dx = 0; dx < maxStrip && dx < w; dx++) {
      let leftD = 0, rightD = 0;
      for (let y = 0; y < h; y++) {
        if (darkAt(dx, y)) leftD++;
        if (darkAt(w - 1 - dx, y)) rightD++;
      }
      if (leftD / h >= cov) clearCol(dx); else if (dx > 0) break;
      if (rightD / h >= cov) clearCol(w - 1 - dx);
    }
    if (changed) ctx.putImageData(id, 0, 0);
  }

  function makePaddedCellCanvas(srcCv, box) {
    const pad = 18;
    const rawW = Math.max(4, Math.round(box.w));
    const rawH = Math.max(4, Math.round(box.h));
    const cleanCell = doc.createElement('canvas');
    cleanCell.width = rawW; cleanCell.height = rawH;
    try {
      const cctx = cleanCell.getContext('2d');
      cctx.fillStyle = '#ffffff'; cctx.fillRect(0, 0, rawW, rawH);
      cctx.drawImage(srcCv, box.x, box.y, box.w, box.h, 0, 0, rawW, rawH);
      if (rawW >= 12 && rawH >= 12) stripCellPerimeterGridInk(cctx, rawW, rawH);

      const scale = box.h < 90 ? Math.min(3, Math.max(2, Math.round(96 / Math.max(12, box.h)))) : 1;
      const innerW = Math.max(20, Math.round(rawW * scale));
      const innerH = Math.max(16, Math.round(rawH * scale));
      const cv = doc.createElement('canvas');
      cv.width = innerW + pad * 2;
      cv.height = innerH + pad * 2;
      const ctx = cv.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, cv.width, cv.height);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(cleanCell, 0, 0, rawW, rawH, pad, pad, innerW, innerH);
      if (scale > 1) {
        // Preserve crisp contrast on small decimal dots & sub-glyphs when upscaled
        const id = ctx.getImageData(0, 0, cv.width, cv.height), d = id.data;
        for (let i = 0; i < d.length; i += 4) {
          const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
          if (lum > 224) { d[i] = d[i + 1] = d[i + 2] = 255; }
          else if (lum < 155) {
            const k = lum < 90 ? 0.55 : 0.78;
            d[i] = Math.round(d[i] * k); d[i + 1] = Math.round(d[i + 1] * k); d[i + 2] = Math.round(d[i + 2] * k);
          }
        }
        ctx.putImageData(id, 0, 0);
      }
      return cv;
    } finally { freeCanvas(cleanCell); }
  }

  async function readTable(regionOrCanvas, opts) {
    opts = opts || {};
    const cv = await toCanvas(regionOrCanvas);
    try {
      const { bin, sw, sh, scX, scY } = getBinaryMap(cv, 800);
      const rProj = new Float32Array(sh), cProj = new Float32Array(sw);
      for (let y = 0; y < sh; y++) {
        let s = 0, off = y * sw; for (let x = 0; x < sw; x++) s += bin[off + x];
        rProj[y] = s / sw;
      }
      for (let x = 0; x < sw; x++) {
        let s = 0; for (let y = 0; y < sh; y++) s += bin[y * sw + x];
        cProj[x] = s / sh;
      }
      const hRaw = [], vRaw = [];
      for (let y = 0; y < sh; y++) if (rProj[y] >= 0.45) hRaw.push(y);
      for (let x = 0; x < sw; x++) if (cProj[x] >= 0.45) vRaw.push(x);
      let ys = clusterPositions(hRaw, 4).map(y => Math.round(y * scY));
      let xs = clusterPositions(vRaw, 4).map(x => Math.round(x * scX));

      let gridDetected = ys.length >= 2 && xs.length >= 2;
      let warning = null;

      // Fallback borderless / horizontal-rule academic tables: detect row bands + vertical gutters
      if (!gridDetected) {
        const yBands = [];
        let inBand = false, bStart = 0;
        for (let y = 0; y < sh; y++) {
          if (rProj[y] > 0.02 && !inBand) { inBand = true; bStart = y; }
          else if (rProj[y] <= 0.02 && inBand) { inBand = false; yBands.push([bStart, y]); }
        }
        if (inBand) yBands.push([bStart, sh]);

        // Compute column ink ignoring horizontal border rows so open academic tables find column gutters cleanly
        const bodyColProj = new Float32Array(sw);
        let bodyRows = 0;
        for (let y = 0; y < sh; y++) {
          if (rProj[y] >= 0.42) continue;
          bodyRows++;
          const off = y * sw;
          for (let x = 0; x < sw; x++) if (bin[off + x]) bodyColProj[x]++;
        }
        const vGutters = [];
        const minGutterW = Math.max(14, Math.round(sw * 0.032));
        let inGut = false, gStart = 0;
        for (let x = 0; x < sw; x++) {
          const density = bodyRows ? bodyColProj[x] / bodyRows : cProj[x];
          if (density <= 0.015 && !inGut) { inGut = true; gStart = x; }
          else if ((density > 0.015 || x === sw - 1) && inGut) {
            inGut = false;
            if (gStart > 4 && x < sw - 4 && (x - gStart) >= minGutterW) {
              vGutters.push(Math.round(((gStart + x) / 2) * scX));
            }
          }
        }
        if (ys.length >= 2 && vGutters.length >= 1) {
          xs = [0].concat(vGutters).concat([cv.width]);
          const hasBandInk = (yA, yB) => {
            let inkRows = 0;
            for (let y = Math.max(0, yA); y < Math.min(sh, yB); y++) {
              if (rProj[y] > 0.008 && rProj[y] < 0.44) inkRows++;
            }
            return inkRows >= 3;
          };
          if (ys[0] > cv.height * 0.08 && hasBandInk(0, Math.round(ys[0] / Math.max(1e-6, scY)) - 3)) ys.unshift(0);
          if (ys[ys.length - 1] < cv.height * 0.92 && hasBandInk(Math.round(ys[ys.length - 1] / Math.max(1e-6, scY)) + 3, sh)) ys.push(cv.height);
          // Split multi-row whitespace intervals strictly between horizontal rules (open academic tables)
          const splitYs = [ys[0]];
          for (let i = 0; i < ys.length - 1; i++) {
            const sy0 = Math.max(0, Math.min(sh - 1, Math.round(ys[i] / Math.max(1e-6, scY)) + 2));
            const sy1 = Math.max(sy0, Math.min(sh, Math.round(ys[i + 1] / Math.max(1e-6, scY)) - 2));
            const subBands = [];
            let inSub = false, sB = 0;
            for (let y = sy0; y < sy1; y++) {
              const ink = rProj[y] > 0.008 && rProj[y] < 0.44;
              if (ink && !inSub) { inSub = true; sB = y; }
              else if (!ink && inSub) { inSub = false; if (y - sB >= 3) subBands.push([sB, y]); }
            }
            if (inSub && sy1 - sB >= 3) subBands.push([sB, sy1]);
            if (subBands.length >= 2) {
              for (let b = 0; b < subBands.length - 1; b++) {
                const gapMid = Math.round(((subBands[b][1] + subBands[b + 1][0]) / 2) * scY);
                if (gapMid > splitYs[splitYs.length - 1] + 4 && gapMid < ys[i + 1] - 4) splitYs.push(gapMid);
              }
            }
            splitYs.push(ys[i + 1]);
          }
          ys = splitYs;
          warning = 'Bảng kẻ ngang mở: đã tách hàng tự động và gióng cột theo khoảng trắng dọc.';
        } else if (yBands.length >= 2 && vGutters.length >= 1) {
          ys = [0].concat(yBands.slice(1).map((b, idx) => Math.round(((yBands[idx][1] + b[0]) / 2) * scY))).concat([cv.height]);
          xs = [0].concat(vGutters).concat([cv.width]);
          warning = 'Bảng không kẻ: gióng cột theo khoảng trắng dọc (nên soát lại).';
        } else {
          warning = 'Không phát hiện đủ lưới bảng — trả về dạng văn bản thường.';
          let fallbackTxt = '';
          if (typeof opts.readCell === 'function') fallbackTxt = await opts.readCell(cv, 0, 0);
          else if (win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function') {
            try { fallbackTxt = (await win.LIBX.ocr2.run(cv, Object.assign({ tier: 'fast' }, opts.ocrOpts || {}))).text; } catch (e) {}
          }
          return { rows: 1, cols: 1, cells: [{ r: 0, c: 0, rs: 1, cs: 1, text: fallbackTxt }], md: fallbackTxt, html: '<p>' + E(fallbackTxt) + '</p>', csv: fallbackTxt, gridDetected: false, warning };
        }
      }

      const rows = Math.max(1, ys.length - 1), cols = Math.max(1, xs.length - 1);
      // Detect missing interior vertical/horizontal borders for basic colspan/rowspan merging
      const hasRightSep = (r, c) => {
        if (!gridDetected || c >= cols - 1) return true;
        const bx = Math.round(xs[c + 1] / scX), yA = Math.round(ys[r] / scY) + 3, yB = Math.round(ys[r + 1] / scY) - 3;
        if (yB <= yA) return true;
        let on = 0, tot = 0;
        for (let y = yA; y <= yB; y++) {
          tot++;
          if ((bx > 0 && bin[y * sw + bx - 1]) || bin[y * sw + bx] || (bx + 1 < sw && bin[y * sw + bx + 1])) on++;
        }
        return tot ? (on / tot >= 0.22) : true;
      };
      const hasBotSep = (r, c) => {
        if (!gridDetected || r >= rows - 1) return true;
        const by = Math.round(ys[r + 1] / scY), xA = Math.round(xs[c] / scX) + 3, xB = Math.round(xs[c + 1] / scX) - 3;
        if (xB <= xA) return true;
        let on = 0, tot = 0;
        for (let x = xA; x <= xB; x++) {
          tot++;
          if ((by > 0 && bin[(by - 1) * sw + x]) || bin[by * sw + x] || (by + 1 < sh && bin[(by + 1) * sw + x])) on++;
        }
        return tot ? (on / tot >= 0.22) : true;
      };

      const visitedCell = Array.from({ length: rows }, () => new Uint8Array(cols));
      const cellSpecs = [];
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          if (visitedCell[r][c]) continue;
          let cs = 1;
          while (c + cs < cols && !visitedCell[r][c + cs] && !hasRightSep(r, c + cs - 1)) cs++;
          let rs = 1;
          while (r + rs < rows) {
            let openAll = true;
            for (let cc = c; cc < c + cs; cc++) {
              if (visitedCell[r + rs][cc] || hasBotSep(r + rs - 1, cc)) { openAll = false; break; }
            }
            if (!openAll) break;
            rs++;
          }
          for (let dr = 0; dr < rs; dr++) for (let dc = 0; dc < cs; dc++) visitedCell[r + dr][c + dc] = 1;
          const spanW = xs[c + cs] - xs[c], spanH = ys[r + rs] - ys[r];
          const insetX = gridDetected && spanW > 24 ? Math.min(5, Math.max(3, Math.round(spanW * 0.035))) : (spanW > 24 ? 2 : 1);
          const insetY = gridDetected && spanH > 20 ? Math.min(5, Math.max(3, Math.round(spanH * 0.035))) : (spanH > 20 ? 2 : 1);
          const x = xs[c] + insetX, y = ys[r] + insetY;
          const w = Math.max(4, spanW - insetX * 2), h = Math.max(4, spanH - insetY * 2);
          cellSpecs.push({ r, c, rs, cs, box: { x, y, w, h } });
        }
      }

      const cells = [];
      const useBatchFast = typeof opts.readCell !== 'function' && !opts.cellTexts &&
        win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function';

      if (useBatchFast) {
        const cellTextsOut = new Array(cellSpecs.length).fill('');
        const flatIdx = [], tallIdx = [];
        const countCellInkBands = bx => {
          const y0 = Math.max(0, Math.round(bx.y / scY)), y1 = Math.min(sh, Math.round((bx.y + bx.h) / scY));
          const x0 = Math.max(0, Math.round(bx.x / scX)), x1 = Math.min(sw, Math.round((bx.x + bx.w) / scX));
          let bands = 0, inBand = false, bandRows = 0;
          for (let y = y0; y < y1; y++) {
            let on = false;
            const off = y * sw;
            for (let x = x0; x < x1; x++) if (bin[off + x]) { on = true; break; }
            if (on) {
              if (!inBand) { inBand = true; bandRows = 1; } else bandRows++;
            } else if (inBand) {
              if (bandRows >= 3) bands++;
              inBand = false;
            }
          }
          if (inBand && bandRows >= 3) bands++;
          return bands;
        };
        for (let i = 0; i < cellSpecs.length; i++) {
          const bands = countCellInkBands(cellSpecs[i].box);
          if (bands >= 2) tallIdx.push(i);
          else flatIdx.push(i);
        }
        const runCellBatch = async (indices, psmVal, langVal) => {
          if (!indices.length) return;
          const batchCvs = indices.map(idx => makePaddedCellCanvas(cv, cellSpecs[idx].box));
          try {
            checkAbort(opts.signal);
            const batchOpts = Object.assign({
              tier: opts.tier || 'fast',
              psm: psmVal,
              signal: opts.signal,
              pre: { grayscale: false, illumination: false, sharpen: false, denoise: false, trim: false, deskew: false, autoRotate: false, resize: false, binarize: false }
            }, opts.ocrOpts || {});
            if (langVal) batchOpts.lang = langVal;
            const rr = await win.LIBX.ocr2.run(batchCvs, batchOpts);
            const texts = Array.isArray(rr && rr.pageTexts) && rr.pageTexts.length === indices.length ? rr.pageTexts : [];
            for (let k = 0; k < indices.length; k++) {
              cellTextsOut[indices[k]] = String(texts[k] || '').replace(/\n+/g, ' ').trim();
            }
          } finally {
            for (const cc of batchCvs) freeCanvas(cc);
          }
        };
        await runCellBatch(flatIdx, '7', null);
        await runCellBatch(tallIdx, '6', null);
        // Retry empty or ultra-short/symbol-looking cells with eng psm=6 for degree/math tokens (0°, 15°, π/12)
        const retryIdx = [];
        for (let i = 0; i < cellSpecs.length; i++) {
          const t = cellTextsOut[i];
          if (!t || (t.length <= 2 && !/^\d+$/.test(t)) || /[~|_]/.test(t)) retryIdx.push(i);
        }
        if (retryIdx.length) {
          const engCvs = retryIdx.map(idx => makePaddedCellCanvas(cv, cellSpecs[idx].box));
          try {
            const rrEng = await win.LIBX.ocr2.run(engCvs, Object.assign({
              tier: 'fast', psm: '6', lang: 'eng', signal: opts.signal,
              pre: { grayscale: false, illumination: false, sharpen: false, denoise: false, trim: false, deskew: false, autoRotate: false, resize: false, binarize: false }
            }, opts.ocrOpts || {}));
            const engTexts = Array.isArray(rrEng && rrEng.pageTexts) ? rrEng.pageTexts : [];
            for (let k = 0; k < retryIdx.length; k++) {
              const idx = retryIdx[k], cand = String(engTexts[k] || '').replace(/\n+/g, ' ').trim();
              if (cand && (!cellTextsOut[idx] || cand.length > cellTextsOut[idx].length || /[0-9]/.test(cand))) {
                cellTextsOut[idx] = cand;
              }
            }
          } catch (_eEngCell) {} finally {
            for (const cc of engCvs) freeCanvas(cc);
          }
        }
        for (let i = 0; i < cellSpecs.length; i++) {
          const sp = cellSpecs[i];
          cells.push({ r: sp.r, c: sp.c, rs: sp.rs, cs: sp.cs, text: cellTextsOut[i], box: sp.box });
        }
      } else {
        for (let i = 0; i < cellSpecs.length; i++) {
          checkAbort(opts.signal);
          const sp = cellSpecs[i];
          let txt = '';
          const cellCv = cropRegionCanvas(cv, sp.box);
          try {
            if (typeof opts.readCell === 'function') txt = String((await opts.readCell(cellCv, sp.r, sp.c)) || '').trim();
            else if (opts.cellTexts && opts.cellTexts[sp.r] && opts.cellTexts[sp.r][sp.c] != null) txt = String(opts.cellTexts[sp.r][sp.c]);
          } finally { freeCanvas(cellCv); }
          cells.push({ r: sp.r, c: sp.c, rs: sp.rs, cs: sp.cs, text: txt, box: sp.box });
          await yieldTick();
        }
      }

      const fmt = tableCellsToOutputs(cells, rows, cols);
      return { rows, cols, cells, md: fmt.md, html: fmt.html, csv: fmt.csv, gridDetected, warning };
    } finally { freeCanvas(cv); }
  }

  /* ================= 2C. CÔNG THỨC (ocr-math) ================= */
  function validateLatex(latex) {
    const issues = [], src = String(latex || '').trim();
    if (!src) return { valid: false, issues: ['Công thức rỗng'] };
    let depth = 0;
    for (let i = 0; i < src.length; i++) {
      if (src[i] === '\\' && (src[i + 1] === '{' || src[i + 1] === '}')) { i++; continue; }
      if (src[i] === '{') depth++;
      else if (src[i] === '}') { depth--; if (depth < 0) { issues.push('Dư dấu `}`'); break; } }
    }
    if (depth > 0) issues.push('Thiếu ' + depth + ' dấu `}`');
    if ((src.match(/\\left\b/g) || []).length !== (src.match(/\\right\b/g) || []).length) issues.push('\\left và \\right không cân đối');
    const bgs = Array.from(src.matchAll(/\\begin\{([^}]+)\}/g)).map(m => m[1]);
    const eds = Array.from(src.matchAll(/\\end\{([^}]+)\}/g)).map(m => m[1]);
    if (bgs.length !== eds.length) issues.push('\\begin và \\end không khớp');
    if (win.katex && typeof win.katex.renderToString === 'function') {
      try { win.katex.renderToString(src, { throwOnError: true }); }
      catch (e) { issues.push('KaTeX: ' + ((e && e.message) || e)); }
    }
    return { valid: issues.length === 0, issues };
  }

  const SUB = { '0':'₀','1':'₁','2':'₂','3':'₃','4':'₄','5':'₅','6':'₆','7':'₇','8':'₈','9':'₉','+':'₊','-':'₋','=':'₌','(':'₍',')':'₎',a:'ₐ',e:'ₑ',i:'ᵢ',n:'ₙ',o:'ₒ',r:'ᵣ',x:'ₓ' };
  const SUP = { '0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹','+':'⁺','-':'⁻','=':'⁼','(':'⁽',')':'⁾',n:'ⁿ',i:'ⁱ' };
  function latexToUnicode(latex) {
    let out = String(latex || '').replace(/^\$\$|\$\$$/g, '').replace(/^\$|\$$/g, '').trim();
    for (let p = 0; p < 3; p++) {
      out = out.replace(/\\d?frac\{([^{}]+)\}\{([^{}]+)\}/g, (_m, n, d) => ((/[+\-\s]/.test(n.trim()) ? '(' + n.trim() + ')' : n.trim()) + '/' + (/[+\-\s]/.test(d.trim()) ? '(' + d.trim() + ')' : d.trim())));
    }
    out = out.replace(/\\sqrt\{([^{}]+)\}/g, (_m, x) => x.trim().length <= 2 ? '√' + x.trim() : '√(' + x.trim() + ')');
    const reps = [
      [/\\rightleftharpoons\b/g, '⇌'], [/\\longrightarrow\b|\\rightarrow\b|\\to\b/g, '→'], [/\\leftarrow\b/g, '←'],
      [/\\Leftrightarrow\b/g, '⇔'], [/\\Rightarrow\b/g, '⇒'], [/\\Delta\b/g, 'Δ'], [/\\alpha\b/g, 'α'],
      [/\\beta\b/g, 'β'], [/\\gamma\b/g, 'γ'], [/\\theta\b/g, 'θ'], [/\\pi\b/g, 'π'], [/\\omega\b/g, 'ω'],
      [/\\infty\b/g, '∞'], [/\\pm\b/g, '±'], [/\\times\b/g, '×'], [/\\cdot\b/g, '·'], [/\\le\b|\\leq\b/g, '≤'],
      [/\\ge\b|\\geq\b/g, '≥'], [/\\neq\b|\\ne\b/g, '≠'], [/\\approx\b/g, '≈'], [/\\in\b/g, '∈'],
      [/\\cap\b/g, '∩'], [/\\cup\b/g, '∪'], [/\\sum\b/g, '∑'], [/\\int\b/g, '∫'], [/\\degree\b|\\circ\b/g, '°'],
      [/\\text\{([^{}]+)\}/g, '$1'], [/\\mathrm\{([^{}]+)\}/g, '$1'], [/\\left|\\right/g, '']
    ];
    for (const [r, s] of reps) out = out.replace(r, s);
    out = out.replace(/_\{([^{}]+)\}/g, (_m, g) => Array.from(g).every(c => SUB[c]) ? Array.from(g).map(c => SUB[c]).join('') : '_(' + g + ')');
    out = out.replace(/\^\{([^{}]+)\}/g, (_m, g) => Array.from(g).every(c => SUP[c]) ? Array.from(g).map(c => SUP[c]).join('') : '^(' + g + ')');
    out = out.replace(/_([0-9a-z])/g, (_m, c) => SUB[c] || '_' + c);
    out = out.replace(/\^([0-9+\-ni])/g, (_m, c) => SUP[c] || '^' + c);
    return out.replace(/\\(sin|cos|tan|cot|log|ln|lim)\b/g, '$1').replace(/\s+/g, ' ').trim();
  }

  function repairLatex(srcIn) {
    let out = String(srcIn || '').replace(/^```(?:latex|tex)?\s*|\s*```$/g, '').replace(/^\$\$|\$\$$/g, '').replace(/^\$|\$$/g, '').trim();
    if (!out) return '';
    let depth = 0;
    for (let i = 0; i < out.length; i++) {
      if (out[i] === '\\' && (out[i + 1] === '{' || out[i + 1] === '}')) { i++; continue; }
      if (out[i] === '{') depth++;
      else if (out[i] === '}') depth = Math.max(0, depth - 1);
    }
    if (depth > 0 && depth <= 3) out += '}'.repeat(depth);
    const lCnt = (out.match(/\\left\b/g) || []).length, rCnt = (out.match(/\\right\b/g) || []).length;
    if (lCnt > rCnt && lCnt - rCnt <= 2) out += ' \\right.'.repeat(lCnt - rCnt);
    return out.trim();
  }

  function normalizeTextToLatex(raw) {
    let s = String(raw || '').replace(/\r\n?/g, '\n').trim();
    if (!s) return '';
    const lns = s.split('\n').map(l => l.trim()).filter(Boolean);
    if (lns.length === 2 && !/[{}]/.test(s) && lns[0].length <= 48 && lns[1].length <= 48 && !/^\w+\s*:/.test(lns[0])) {
      s = '\\frac{' + lns[0] + '}{' + lns[1] + '}';
    } else {
      s = lns.join(' ');
    }
    s = s
      .replace(/<=>|⇌/g, ' \\rightleftharpoons ')
      .replace(/->|→/g, ' \\rightarrow ')
      .replace(/<=/g, ' \\le ').replace(/>=/g, ' \\ge ').replace(/!=/g, ' \\ne ')
      .replace(/π/g, '\\pi ').replace(/α/g, '\\alpha ').replace(/β/g, '\\beta ')
      .replace(/γ/g, '\\gamma ').replace(/Δ/g, '\\Delta ').replace(/ω/g, '\\omega ').replace(/φ/g, '\\varphi ')
      .replace(/√\(([^)]+)\)/g, '\\sqrt{$1}').replace(/√([A-Za-z0-9]+)/g, '\\sqrt{$1}')
      .replace(/\b(sin|cos|tan|cot|log|ln|lim)\b/g, '\\$1')
      .replace(/([A-Z][a-z]?|\))(\d+)/g, '$1_{$2}');
    return repairLatex(s.replace(/\s+/g, ' ').trim());
  }

  async function canvasToBlobJpeg(cv) {
    return await new Promise((ok, no) => {
      if (cv.toBlob) cv.toBlob(b => (b ? ok(b) : no(new Error('toBlob-null'))), 'image/jpeg', 0.9);
      else ok(new Blob([], { type: 'image/jpeg' }));
    });
  }

  async function readMath(regionOrCanvas, opts) {
    opts = opts || {};
    const cv = await toCanvas(regionOrCanvas);
    try {
      let latex = '', conf = 0.5, via = 'none';
      if (typeof opts.localMathModel === 'function') {
        const lm = await opts.localMathModel(cv, opts.signal);
        latex = repairLatex((lm && lm.latex) || '');
        conf = lm && lm.conf != null ? lm.conf : 0.85;
        via = 'local-slot';
      } else if (typeof opts.askVision === 'function') {
        const ok = typeof opts.confirm === 'function' ? await opts.confirm('1 vùng công thức') : true;
        if (!ok) throw mkErr('invalid', 'Đã hủy gửi vùng công thức cho AI.');
        const bl = await canvasToBlobJpeg(cv);
        const prompt = 'Hãy chuyển biểu thức Toán/Vật lí/Hóa học trong ảnh thành mã LaTeX thuần (giữ đúng chỉ số trên/dưới, phân số \\frac, phản ứng \\rightarrow / \\rightleftharpoons, độ/đơn vị). Chỉ trả biểu thức LaTeX, không bao $ và không giải thích. Chỗ không rõ ghi [?].';
        const ans = String((await opts.askVision([bl], prompt)) || '').trim();
        latex = repairLatex(ans);
        conf = latex ? 0.91 : 0.3;
        via = 'ai-vision';
      } else if (opts.fallbackText) {
        latex = normalizeTextToLatex(opts.fallbackText); via = 'text-fallback'; conf = 0.62;
      } else {
        via = 'unconnected'; conf = 0.25;
        latex = '';
      }
      const val = validateLatex(latex);
      const unicode = latex ? latexToUnicode(latex) : '';
      return { latex, unicode, validLatex: val.valid, latexIssues: val.issues, conf: val.valid ? conf : Math.min(conf, 0.5), via };
    } finally { freeCanvas(cv); }
  }

  /* ================= 2D. HÌNH MINH HỌA & ĐỒ THỊ (ocr-figure) ================= */
  function buildChartColorInkMask(cv, sw, sh, bin) {
    const mask = new Uint8Array(bin);
    try {
      const sm = doc.createElement('canvas');
      sm.width = sw; sm.height = sh;
      try {
        const ctx = sm.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, sw, sh);
        ctx.drawImage(cv, 0, 0, sw, sh);
        const d = ctx.getImageData(0, 0, sw, sh).data;
        // Sample 4 corner border strips for background paper RGB
        let bgR = 255, bgG = 255, bgB = 255, sR = 0, sG = 0, sB = 0, cnt = 0;
        for (let y = 0; y < sh; y += Math.max(1, sh >> 3)) {
          for (const x of [1, sw - 2]) {
            const p = (y * sw + x) * 4;
            if (d[p] > 180 && d[p + 1] > 180 && d[p + 2] > 180) { sR += d[p]; sG += d[p + 1]; sB += d[p + 2]; cnt++; }
          }
        }
        if (cnt >= 4) { bgR = sR / cnt; bgG = sG / cnt; bgB = sB / cnt; }
        const bgLum = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;
        for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
          if (mask[i]) continue;
          const r = d[p], g = d[p + 1], b = d[p + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;
          const dist = Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB);
          const chroma = Math.max(r, g, b) - Math.min(r, g, b);
          if (bgLum - lum >= 18 || dist >= 45 || chroma >= 22) mask[i] = 1;
        }
      } finally { freeCanvas(sm); }
    } catch (_eMask) {}
    return mask;
  }

  function dilateMask(src, w, h, radius) {
    const out = new Uint8Array(src.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (!src[y * w + x]) continue;
        const y0 = Math.max(0, y - radius), y1 = Math.min(h - 1, y + radius);
        const x0 = Math.max(0, x - radius), x1 = Math.min(w - 1, x + radius);
        for (let yy = y0; yy <= y1; yy++) {
          const off = yy * w;
          for (let xx = x0; xx <= x1; xx++) out[off + xx] = 1;
        }
      }
    }
    return out;
  }

  function analyzePieChartWedges(cv, bin, sw, sh, comps, chartMask) {
    try {
      const ctx = cv.getContext('2d');
      const fullData = ctx.getImageData(0, 0, cv.width, cv.height).data;
      const scX = cv.width / Math.max(1, sw), scY = cv.height / Math.max(1, sh);
      const mask = chartMask || bin;
      const dil = dilateMask(mask, sw, sh, 3);
      const dilComps = cclRegionCandidates(dil, sw, sh, []);

      // Prefer a compact solid/circular disk component from dilated color mask, else fall back to binary circle
      const pickBest = arr => arr
        .filter(c => {
          const asp = c.w / Math.max(1, c.h);
          return asp >= 0.72 && asp <= 1.38 && c.w >= Math.max(40, sw * 0.16) && c.h >= Math.max(40, sh * 0.16);
        })
        .sort((a, b) => (b.w * b.h) - (a.w * a.h));

      const dilCands = pickBest(dilComps);
      const binCands = pickBest(comps);
      const target = dilCands[0] || binCands[0];
      if (!target) return { pieScore: 0, wedges: [], cx: 0.5, cy: 0.5, radNorm: 0 };

      const cx = target.x + target.w * 0.5, cy = target.y + target.h * 0.5;
      // Dilated by 3px adds ~3px per side, so subtract ~2px from raw radius estimate
      const rawRad = Math.min(target.w, target.h) * 0.5;
      const rad = Math.max(14, rawRad - (dilCands[0] === target ? 3 : 0));

      // Verify circularity: interior ring (0.55*rad) vs rim boundary (~rad) vs just outside (1.14*rad)
      let rimHits = 0, solidDiskHits = 0, outsideBg = 0;
      const rimSteps = 36;
      for (let k = 0; k < rimSteps; k++) {
        const ang = (k / rimSteps) * Math.PI * 2;
        let hitRim = false;
        for (let dr = -4; dr <= 4 && !hitRim; dr++) {
          const px = Math.round(cx + Math.cos(ang) * (rad + dr));
          const py = Math.round(cy + Math.sin(ang) * (rad + dr));
          if (px >= 0 && px < sw && py >= 0 && py < sh && mask[py * sw + px]) hitRim = true;
        }
        if (hitRim) rimHits++;

        const ix = Math.round(cx + Math.cos(ang) * (rad * 0.55));
        const iy = Math.round(cy + Math.sin(ang) * (rad * 0.55));
        if (ix >= 0 && ix < sw && iy >= 0 && iy < sh && dil[iy * sw + ix]) solidDiskHits++;

        const ox = Math.round(cx + Math.cos(ang) * (rad * 1.15));
        const oy = Math.round(cy + Math.sin(ang) * (rad * 1.15));
        if (ox < 0 || ox >= sw || oy < 0 || oy >= sh || !mask[oy * sw + ox]) outsideBg++;
      }
      const rimRatio = rimHits / rimSteps;
      const diskFillRatio = solidDiskHits / rimSteps;
      const outRatio = outsideBg / rimSteps;
      const isCircleMask = rimRatio >= 0.65 || (diskFillRatio >= 0.72 && outRatio >= 0.72);
      if (!isCircleMask) return { pieScore: 0, wedges: [], cx: 0.5, cy: 0.5, radNorm: 0 };

      // Sample interior ring r = 0.56 * rad for radial spoke dark/white lines OR distinct RGB sector fills
      const ringR = rad * 0.56;
      const ringN = 180;
      const ringCols = [], ringBoundary = [];
      for (let k = 0; k < ringN; k++) {
        const ang = (k / ringN) * Math.PI * 2;
        const pxS = Math.max(0, Math.min(sw - 1, Math.round(cx + Math.cos(ang) * ringR)));
        const pyS = Math.max(0, Math.min(sh - 1, Math.round(cy + Math.sin(ang) * ringR)));
        const fx = Math.max(0, Math.min(cv.width - 1, Math.round(pxS * scX)));
        const fy = Math.max(0, Math.min(cv.height - 1, Math.round(pyS * scY)));
        const p = (fy * cv.width + fx) * 4;
        const r = fullData[p], g = fullData[p + 1], b = fullData[p + 2];
        ringCols.push([r, g, b]);
        // Detect white gap spoke inside a colored disk OR dark ink line spoke inside an outline pie
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const isWhiteGap = diskFillRatio >= 0.70 && lum > 225 && (Math.max(r, g, b) - Math.min(r, g, b) < 18);
        const isDarkSpoke = diskFillRatio < 0.70 && bin[pyS * sw + pxS] === 1;
        ringBoundary.push(isWhiteGap || isDarkSpoke ? 1 : 0);
      }

      const boundaries = [];
      const colDist = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
      let inSpoke = false, sStart = 0;
      for (let k = 0; k < ringN; k++) {
        const nxt = (k + 1) % ringN;
        const isColorEdge = colDist(ringCols[k], ringCols[nxt]) > 46;
        const isSpoke = ringBoundary[k] === 1;
        if (isSpoke && !inSpoke) { inSpoke = true; sStart = k; }
        else if (!isSpoke && inSpoke) {
          inSpoke = false;
          if (k - sStart <= 8) boundaries.push(Math.round((sStart + k) / 2));
        } else if (isColorEdge && !inSpoke) {
          if (!boundaries.length || Math.abs(k - boundaries[boundaries.length - 1]) >= 4) boundaries.push(k);
        }
      }
      if (inSpoke && ringN - sStart <= 8) boundaries.push(Math.round((sStart + ringN) / 2) % ringN);

      const cleanBounds = [];
      for (const b of boundaries.sort((a, b) => a - b)) {
        if (!cleanBounds.length || b - cleanBounds[cleanBounds.length - 1] >= 4) cleanBounds.push(b);
      }
      if (cleanBounds.length >= 2 && ringN - cleanBounds[cleanBounds.length - 1] + cleanBounds[0] < 4) cleanBounds.pop();

      const wedges = [];
      if (cleanBounds.length >= 2) {
        for (let i = 0; i < cleanBounds.length; i++) {
          const a0 = cleanBounds[i];
          const a1 = i + 1 < cleanBounds.length ? cleanBounds[i + 1] : cleanBounds[0] + ringN;
          const spanSteps = a1 - a0;
          const pct = Math.round((spanSteps / ringN) * 1000) / 10;
          const midAng = (((a0 + a1) * 0.5) / ringN) * Math.PI * 2;
          const mx = (cx + Math.cos(midAng) * rad * 0.68) / sw;
          const my = (cy + Math.sin(midAng) * rad * 0.68) / sh;
          if (pct >= 2.0) wedges.push({ index: wedges.length, nx: mx, ny: my, pct });
        }
      }
      const geomScore = Math.max(rimRatio, Math.min(diskFillRatio, outRatio));
      const pieScore = Math.min(1, geomScore * 0.6 + (wedges.length >= 2 ? 0.4 : 0));
      return { pieScore, wedges, cx: cx / sw, cy: cy / sh, radNorm: rad / Math.max(sw, sh) };
    } catch (_ePie) {
      return { pieScore: 0, wedges: [], cx: 0.5, cy: 0.5, radNorm: 0 };
    }
  }

  function detectFigureSubtypeAndLabels(cv) {
    try {
      const { bin, sw, sh } = getBinaryMap(cv, 360);
      const chartMask = buildChartColorInkMask(cv, sw, sh, bin);
      const { hLines, vLines } = findLineRuns(bin, sw, sh, Math.max(20, Math.round(sw * 0.24)), Math.max(20, Math.round(sh * 0.24)));
      const hAxes = mergeGridLines(hLines.filter(h => (h.x1 - h.x0) >= sw * 0.25), true);
      const vAxes = mergeGridLines(vLines.filter(v => (v.y1 - v.y0) >= sh * 0.25), false);
      let axisH = null, axisV = null, bestAxScore = -1;
      for (const h of hAxes) {
        if (h.y < sh * 0.42 || h.y > sh * 0.985) continue;
        for (const v of vAxes) {
          if (v.x < 0 || v.x > sw * 0.62) continue;
          if (v.x >= h.x0 - 10 && v.x <= h.x1 + 10 && h.y >= v.y0 - 10 && h.y <= v.y1 + 10) {
            const bottomBonus = Math.abs(h.y - v.y1) <= 10 ? 1.5 : 0.6;
            const leftCornerBonus = Math.abs(v.x - h.x0) <= Math.max(18, sw * 0.08) ? 1.6 : 0.6;
            const sc = ((h.x1 - h.x0) / sw + (v.y1 - v.y0) / sh) * bottomBonus * leftCornerBonus + (h.y / sh) * 0.4 - (v.x / sw) * 0.3;
            if (sc > bestAxScore) { bestAxScore = sc; axisH = h; axisV = v; }
          }
        }
      }
      if (!axisH) axisH = hAxes.slice().sort((a, b) => b.y - a.y).find(h => h.y >= sh * 0.42 && h.y <= sh * 0.985) || hAxes.find(h => h.y >= sh * 0.35 && h.y <= sh * 0.985);
      if (!axisV) axisV = vAxes.slice().sort((a, b) => a.x - b.x).find(v => v.x >= 0 && v.x <= sw * 0.62);
      const hasAxisPair = Boolean(axisH && axisV);

      const comps = cclRegionCandidates(bin, sw, sh, []);
      const colorComps = cclRegionCandidates(chartMask, sw, sh, []);
      let barCount = 0, hBarCount = 0;
      let hasWave = false;
      const vBars = [], hBars = [];
      for (const c of colorComps) {
        if (c.fill >= 0.60 && c.h >= sh * 0.14 && c.w >= 4 && c.w <= sw * 0.22 && c.h > c.w * 1.15) {
          barCount++;
          vBars.push({ index: vBars.length, nx: (c.x + c.w * 0.5) / sw, ny: c.y / sh, relSize: c.h / Math.max(1, sh * 0.65) });
        }
        if (c.fill >= 0.60 && c.w >= sw * 0.12 && c.h >= 4 && c.h <= sh * 0.22 && c.w > c.h * 1.15) {
          hBarCount++;
          hBars.push({ index: hBars.length, nx: (c.x + c.w) / sw, ny: (c.y + c.h * 0.5) / sh, relSize: c.w / Math.max(1, sw * 0.65) });
        }
      }
      for (const c of comps) {
        if (c.w >= sw * 0.30 && c.h >= sh * 0.14 && !hasWave) {
          const runs = computeRunsPerRowAvg(bin, sw, sh, c);
          if (detectWaveCurveInBand(bin, sw, sh, c, runs)) hasWave = true;
        }
      }

      // Bottom-up scan from horizontal axis using color+ink mask (immune to data labels floating above bars!)
      if (axisH && barCount < 3) {
        const yBot = Math.max(8, axisH.y - 3);
        const xStart = axisV ? Math.min(sw - 4, axisV.x + 4) : Math.max(0, axisH.x0);
        const minBarH = Math.max(12, Math.round(sh * 0.10));
        const colH = new Int32Array(sw);
        const colIsBar = new Uint8Array(sw);
        const axTop = axisV ? Math.max(2, axisV.y0) : Math.max(2, Math.round(sh * 0.04));
        for (let x = xStart; x < sw - 2; x++) {
          // Anchor bottom near axisH.y (within 4px)
          let yBase = -1;
          for (let y = yBot; y >= Math.max(axTop, yBot - 4); y--) {
            if (chartMask[y * sw + x]) { yBase = y; break; }
          }
          if (yBase < 0) continue;
          let run = 0, gaps = 0;
          for (let y = yBase; y >= axTop; y--) {
            if (chartMask[y * sw + x]) { run++; gaps = 0; }
            else {
              gaps++;
              if (gaps >= 2) break;
            }
          }
          if (run >= minBarH) { colIsBar[x] = 1; colH[x] = run; }
        }
        const scanVBars = [];
        let inB = false, bS = 0;
        const minBarW = Math.max(4, Math.round(sw * 0.02));
        for (let x = xStart; x < sw; x++) {
          if (colIsBar[x] && !inB) { inB = true; bS = x; }
          else if ((!colIsBar[x] || x === sw - 1) && inB) {
            inB = false;
            const bw = x - bS;
            if (bw >= minBarW && bw <= sw * 0.25) {
              let maxS = 0;
              for (let xx = bS; xx < x; xx++) if (colH[xx] > maxS) maxS = colH[xx];
              const ySpanMax = Math.max(1, yBot - axTop);
              scanVBars.push({
                index: scanVBars.length,
                nx: (bS + bw * 0.5) / sw,
                ny: Math.max(0.05, (yBot - maxS) / sh),
                relSize: Math.min(1, maxS / ySpanMax)
              });
            }
          }
        }
        if (scanVBars.length >= barCount) { barCount = scanVBars.length; if (scanVBars.length) { vBars.length = 0; scanVBars.forEach(b => vBars.push(b)); } }
      }

      // Left-to-right scan from vertical axis using color+ink mask (immune to value labels floating after bar tips!)
      if (hasAxisPair && barCount < 3 && hBarCount < 3 && axisH && axisV) {
        const xLeft = Math.min(sw - 8, axisV.x + 3);
        const yBot = Math.max(8, axisH.y - 4);
        const yTop = Math.max(4, axisV.y0);
        const minBarW = Math.max(12, Math.round(sw * 0.10));
        const rowW = new Int32Array(sh);
        const rowIsBar = new Uint8Array(sh);
        for (let y = yTop; y < yBot; y++) {
          let xBase = -1;
          for (let x = xLeft; x <= Math.min(sw - 4, xLeft + 5); x++) {
            if (chartMask[y * sw + x]) { xBase = x; break; }
          }
          if (xBase < 0) continue;
          let run = 0, gaps = 0;
          for (let x = xBase; x < sw - 2; x++) {
            if (chartMask[y * sw + x]) { run++; gaps = 0; }
            else {
              gaps++;
              if (gaps >= 2) break;
            }
          }
          if (run >= minBarW) { rowIsBar[y] = 1; rowW[y] = run; }
        }
        const scanHBars = [];
        let inB = false, bS = 0;
        const minBarH = Math.max(4, Math.round(sh * 0.025));
        for (let y = yTop; y <= yBot; y++) {
          if (rowIsBar[y] && !inB) { inB = true; bS = y; }
          else if ((!rowIsBar[y] || y === yBot) && inB) {
            inB = false;
            const bh = y - bS;
            if (bh >= minBarH && bh <= sh * 0.25) {
              let maxS = 0;
              for (let yy = bS; yy < y; yy++) if (rowW[yy] > maxS) maxS = rowW[yy];
              const xSpanMax = Math.max(1, Math.min(sw - 6, axisH.x1) - xLeft);
              scanHBars.push({
                index: scanHBars.length,
                nx: Math.min(0.95, (xLeft + maxS) / sw),
                ny: (bS + bh * 0.5) / sh,
                relSize: Math.min(1, maxS / xSpanMax)
              });
            }
          }
        }
        if (scanHBars.length >= hBarCount) { hBarCount = scanHBars.length; if (scanHBars.length) { hBars.length = 0; scanHBars.forEach(b => hBars.push(b)); } }
      }

      const isStrictLChart = Boolean(
        hasAxisPair && axisH && axisV &&
        axisH.y >= sh * 0.68 &&
        Math.abs(axisH.y - axisV.y1) <= 14 &&
        Math.abs(axisV.x - axisH.x0) <= 18
      );
      const pieInfo = !isStrictLChart ? analyzePieChartWedges(cv, bin, sw, sh, comps, chartMask) : { pieScore: 0, wedges: [] };
      if (pieInfo.pieScore >= 0.60) {
        return { figureType: 'chart', subType: 'pie-chart', bin, sw, sh, comps, pieInfo, axisH, axisV };
      }
      if (barCount >= 3 && (hasAxisPair || axisH)) {
        return { figureType: 'chart', subType: 'bar-chart', bin, sw, sh, comps, bars: vBars, axisH, axisV };
      }
      if (hasAxisPair && hBarCount >= 3) {
        return { figureType: 'chart', subType: 'hbar-chart', bin, sw, sh, comps, hBars, axisH, axisV };
      }
      if (hasWave) return { figureType: 'chart', subType: 'wave-diagram', bin, sw, sh, comps, axisH, axisV };

      let curveMetrics = null;
      if (hasAxisPair && axisH && axisV && barCount < 2 && hBarCount < 2) {
        const xs = [], ys = [];
        const x0 = axisV.x + 6, x1 = Math.min(sw - 4, axisH.x1 - 4), y0 = Math.max(4, axisV.y0 + 4), y1 = axisH.y - 5;
        for (let x = x0; x <= x1; x += Math.max(2, Math.round((x1 - x0) / 36))) {
          let sy = 0, sc = 0;
          for (let y = y0; y <= y1; y++) if (bin[y * sw + x]) { sy += y; sc++; }
          if (sc > 0 && sc <= (y1 - y0) * 0.35) { xs.push(x / sw); ys.push((sy / sc) / sh); }
        }
        if (xs.length >= 6) {
          const minY = Math.min(...ys), maxY = Math.max(...ys);
          if (maxY - minY >= 0.14) curveMetrics = { xs, ys, minY, maxY };
        }
      }
      if (hasAxisPair && curveMetrics) {
        return { figureType: 'chart', subType: 'line-chart', bin, sw, sh, comps, curveMetrics, axisH, axisV };
      }
      if (hasAxisPair) return { figureType: 'chart', subType: 'axis-plot', bin, sw, sh, comps, axisH, axisV };

      const hasGeomLines = hLines.length >= 1 || comps.some(c => c.area >= sw * sh * 0.015 && c.fill < 0.28);
      if (hasGeomLines) return { figureType: 'geometry', subType: 'geometry', bin, sw, sh, comps };
      return { figureType: 'diagram', subType: 'diagram', bin, sw, sh, comps };
    } catch (e) {
      return { figureType: 'diagram', subType: 'diagram', bin: null, sw: 0, sh: 0, comps: [] };
    }
  }

  async function extractFigureLabelsLocal(cv, binInfo, opts) {
    try {
      if (opts.extractLabels === false || cv.width < 64 || cv.height < 48) return [];
      const ocr2 = win.LIBX && win.LIBX.ocr2;
      if (!ocr2 || typeof ocr2.run !== 'function') return [];
      const comps = binInfo.comps || [];
      const sw = binInfo.sw, sh = binInfo.sh;
      if (!comps.length || !sw || !sh) return [];

      // Collect compact glyph/tick label components outside huge diagram strokes or flat horizontal/vertical line dashes
      const glyphs = comps.filter(c =>
        c.area >= 4 &&
        c.w >= 2 && c.w <= sw * 0.20 &&
        c.h >= 5 && c.h <= sh * 0.16 &&
        !(c.h <= 5 && c.w >= c.h * 3) &&
        c.w < sw * 0.26 && c.h < sh * 0.26
      ).sort((a, b) => a.y - b.y || a.x - b.x);
      if (!glyphs.length) return [];

      const hs = glyphs.map(g => g.h).sort((a, b) => a - b);
      const medH = hs[hs.length >> 1] || 10;
      const groups = [];
      for (const g of glyphs) {
        let placed = false;
        for (let i = groups.length - 1; i >= 0 && i >= groups.length - 8; i--) {
          const b = groups[i];
          const yOv = Math.min(b.y + b.h, g.y + g.h) - Math.max(b.y, g.y);
          const cyDiff = Math.abs((b.y + b.h / 2) - (g.y + g.h / 2));
          const gapX = Math.max(g.x - (b.x + b.w), b.x - (g.x + g.w));
          if ((yOv > 0 || cyDiff <= Math.max(4, medH * 0.65)) && gapX <= Math.max(12, medH * 1.45) && b.w + g.w < sw * 0.45) {
            const nx = Math.min(b.x, g.x), ny = Math.min(b.y, g.y);
            b.w = Math.max(b.x + b.w, g.x + g.w) - nx;
            b.h = Math.max(b.y + b.h, g.y + g.h) - ny;
            b.x = nx; b.y = ny; b.cnt++;
            placed = true;
            break;
          }
        }
        if (!placed) groups.push({ x: g.x, y: g.y, w: g.w, h: g.h, cnt: 1 });
      }

      const labelBoxes = groups
        .filter(g => g.w <= sw * 0.44 && g.h <= Math.max(26, medH * 2.4) && (g.h >= 6 || g.cnt >= 2))
        .slice(0, 16);
      if (!labelBoxes.length) return [];

      const scX = cv.width / sw, scY = cv.height / sh;
      const chipCvs = [];
      const chipMeta = [];
      for (const b of labelBoxes) {
        const bx = Math.max(0, Math.round(b.x * scX) - 5);
        const by = Math.max(0, Math.round(b.y * scY) - 5);
        const bw = Math.min(cv.width - bx, Math.max(6, Math.round(b.w * scX) + 10));
        const bh = Math.min(cv.height - by, Math.max(6, Math.round(b.h * scY) + 10));
        chipMeta.push({ nx: (bx + bw * 0.5) / cv.width, ny: (by + bh * 0.5) / cv.height });
        chipCvs.push(makePaddedCellCanvas(cv, { x: bx, y: by, w: bw, h: bh }));
      }
      try {
        const targetLang = opts.lang || 'vie+eng';
        const rr = await ocr2.run(chipCvs, {
          tier: 'fast', lang: targetLang, psm: '7', skipContrastRetry: true, signal: opts.signal,
          pre: { trim: false, deskew: false, autoRotate: false, binarize: false, grayscale: false, illumination: false }
        });
        const pageTexts = Array.isArray(rr && rr.pageTexts) ? rr.pageTexts : [];
        const items = [];
        for (let i = 0; i < chipMeta.length; i++) {
          const clean = String(pageTexts[i] || '').replace(/\n+/g, ' ').replace(/^[|,.;:—\-]+|[|,.;:—\-]+$/g, '').trim();
          if (!clean || clean.length > 28 || /^[|~^_`\\[\]{}—\-]+$/.test(clean)) continue;
          items.push({ text: clean, nx: chipMeta[i].nx, ny: chipMeta[i].ny });
        }
        return items;
      } finally {
        for (const c of chipCvs) freeCanvas(c);
      }
    } catch (_eFigLbl) { return []; }
  }

  function extractChartQuantitativeData(binInfo, labelItems) {
    const sub = binInfo.subType;
    const matchBars = (bars, axis) => {
      if (!Array.isArray(bars) || !bars.length) return [];
      const totalSize = bars.reduce((s, b) => s + Math.max(0, b.relSize), 0);
      const used = new Set();
      return bars.map((bar, idx) => {
        let bestCat = -1, bestCatD = Infinity, bestVal = -1, bestValD = Infinity;
        for (let li = 0; li < labelItems.length; li++) {
          if (used.has(li)) continue;
          const it = labelItems[li], txt = it.text.trim();
          if (!txt) continue;
          const isNum = /^[~≈]?\d+(?:[.,]\d+)?\s*%?$/.test(txt);
          if (axis === 'vertical') {
            const dx = Math.abs(it.nx - bar.nx);
            if (dx > 0.14) continue;
            if (isNum && it.ny <= bar.ny + 0.10) {
              const d = dx * 2 + Math.abs(it.ny - bar.ny);
              if (d < bestValD) { bestValD = d; bestVal = li; }
            } else if (!isNum && it.ny > bar.ny) {
              const d = dx * 2 + Math.abs(it.ny - 0.88) * 0.5;
              if (d < bestCatD) { bestCatD = d; bestCat = li; }
            }
          } else {
            const dy = Math.abs(it.ny - bar.ny);
            if (dy > 0.14) continue;
            if (isNum && it.nx >= bar.nx - 0.08) {
              const d = dy * 2 + Math.abs(it.nx - bar.nx);
              if (d < bestValD) { bestValD = d; bestVal = li; }
            } else if (!isNum && it.nx < bar.nx) {
              const d = dy * 2 + Math.abs(it.nx - 0.10) * 0.5;
              if (d < bestCatD) { bestCatD = d; bestCat = li; }
            }
          }
        }
        if (bestCat >= 0) used.add(bestCat);
        if (bestVal >= 0) used.add(bestVal);
        const pct = totalSize > 0 ? Math.round((bar.relSize / totalSize) * 1000) / 10 : undefined;
        return {
          label: bestCat >= 0 ? labelItems[bestCat].text : ('Cột #' + (idx + 1)),
          value: bestVal >= 0 ? labelItems[bestVal].text : (Math.round(bar.relSize * 100) + '% trục'),
          pct
        };
      });
    };

    if (sub === 'bar-chart' && Array.isArray(binInfo.bars) && binInfo.bars.length) {
      return matchBars(binInfo.bars, 'vertical');
    }
    if (sub === 'hbar-chart' && Array.isArray(binInfo.hBars) && binInfo.hBars.length) {
      return matchBars(binInfo.hBars, 'horizontal');
    }
    if (sub === 'pie-chart' && binInfo.pieInfo && Array.isArray(binInfo.pieInfo.wedges) && binInfo.pieInfo.wedges.length) {
      const used = new Set();
      return binInfo.pieInfo.wedges.map((w, idx) => {
        let bestL = -1, bestD = Infinity;
        for (let li = 0; li < labelItems.length; li++) {
          if (used.has(li)) continue;
          const it = labelItems[li];
          const d = Math.hypot(it.nx - w.nx, it.ny - w.ny);
          if (d < 0.35 && d < bestD) { bestD = d; bestL = li; }
        }
        if (bestL >= 0) used.add(bestL);
        return {
          label: bestL >= 0 ? labelItems[bestL].text : ('Phần #' + (idx + 1)),
          value: w.pct + '%',
          pct: w.pct
        };
      });
    }
    if (sub === 'line-chart' && binInfo.curveMetrics) {
      const cm = binInfo.curveMetrics;
      const pts = [];
      const firstVal = Math.round((1 - cm.ys[0]) * 100);
      const lastVal = Math.round((1 - cm.ys[cm.ys.length - 1]) * 100);
      const minVal = Math.round((1 - cm.maxY) * 100);
      const maxVal = Math.round((1 - cm.minY) * 100);
      pts.push({ label: 'Điểm đầu → cuối (tương đối)', value: firstVal + '% → ' + lastVal + '%' });
      pts.push({ label: 'Biên độ cực tiểu / cực đại', value: minVal + '% .. ' + maxVal + '%' });
      return pts;
    }
    return [];
  }

  async function readFigure(regionOrCanvas, opts) {
    opts = opts || {};
    const cv = await toCanvas(regionOrCanvas);
    try {
      const dataUrl = cv.toDataURL('image/png');
      const info = detectFigureSubtypeAndLabels(cv);
      const figureType = info.figureType;
      const subType = info.subType;
      const labelItems = await extractFigureLabelsLocal(cv, info, opts);
      const labels = [];
      const seenLbl = new Set();
      for (const it of labelItems) {
        if (!seenLbl.has(it.text)) { seenLbl.add(it.text); labels.push(it.text); }
        if (labels.length >= 12) break;
      }
      const chartSeries = extractChartQuantitativeData(info, labelItems);
      let description = null;
      if (opts.describeWithAi && typeof opts.askVision === 'function') {
        const ok = typeof opts.confirm === 'function' ? await opts.confirm('1 vùng hình minh họa') : true;
        if (ok) {
          const bl = await canvasToBlobJpeg(cv);
          description = String((await opts.askVision([bl], 'Mô tả ngắn gọn hình minh họa/đồ thị/hình học này bằng tiếng Việt (1-2 câu) và liệt kê nhãn trục/đỉnh chính nếu có.')) || '').trim();
        }
      }
      const subLabelsVi = {
        'bar-chart': 'Biểu đồ cột',
        'hbar-chart': 'Biểu đồ cột ngang',
        'pie-chart': 'Biểu đồ tròn / tỉ lệ',
        'wave-diagram': 'Đồ thị sóng / Hàm tuần hoàn',
        'line-chart': 'Biểu đồ đường',
        'axis-plot': 'Đồ thị tọa độ / Biểu đồ',
        'geometry': 'Hình hình học',
        'diagram': 'Hình minh họa'
      };
      const labelTypeVi = subLabelsVi[subType] || (figureType === 'chart' ? 'Đồ thị/Biểu đồ' : 'Hình minh họa');
      const seriesSuffix = chartSeries.length ? (' · ' + chartSeries.slice(0, 4).map(s => s.label + ': ' + s.value).join(', ')) : '';
      const labelSuffix = !seriesSuffix && labels.length ? (' · Nhãn: ' + labels.join(', ')) : '';
      return {
        dataUrl, figureType, subType, width: cv.width, height: cv.height, labels, labelItems, chartSeries, description,
        text: description || ('[' + labelTypeVi + ' ' + cv.width + '×' + cv.height + (seriesSuffix || labelSuffix) + ']')
      };
    } finally { freeCanvas(cv); }
  }

  /* ================= 2E. BỘ ĐỊNH TUYẾN SIÊU OCR (ocr-route) ================= */
  function assignLinesToPrintedRegions(pageLines, regs) {
    const map = new Map();
    for (const r of regs) map.set(r.id, []);
    if (!Array.isArray(pageLines) || !pageLines.length) return map;

    const printedRegs = regs.filter(r => r.type === 'text' || r.type === 'header' || r.type === 'footer');
    if (!printedRegs.length) return map;

    const pad = 10;
    for (const ln of pageLines) {
      if (!ln || !ln.box || ln.box.w <= 0 || ln.box.h <= 0 || !String(ln.text || '').trim()) continue;
      const b = ln.box;
      const cx = b.x + b.w * 0.5, cy = b.y + b.h * 0.5;
      const bArea = Math.max(1, b.w * b.h);
      let bestReg = null, bestScore = -1;
      for (const reg of printedRegs) {
        const rb = reg.box;
        const ix = Math.max(0, Math.min(b.x + b.w, rb.x + rb.w + pad) - Math.max(b.x, rb.x - pad));
        const iy = Math.max(0, Math.min(b.y + b.h, rb.y + rb.h + pad) - Math.max(b.y, rb.y - pad));
        if (ix <= 0 || iy <= 0) continue;
        const ovRatio = (ix * iy) / bArea;
        const centerIn = cx >= rb.x - pad && cx <= rb.x + rb.w + pad && cy >= rb.y - pad && cy <= rb.y + rb.h + pad;
        if (!centerIn && ovRatio < 0.45) continue;
        const sc = ovRatio + (centerIn ? 0.6 : 0);
        if (sc > bestScore) { bestScore = sc; bestReg = reg; }
      }
      if (bestReg) {
        const rb = bestReg.box;
        const localBox = {
          x: Math.max(0, Math.round(b.x - rb.x)),
          y: Math.max(0, Math.round(b.y - rb.y)),
          w: Math.max(1, Math.round(b.w)),
          h: Math.max(1, Math.round(b.h))
        };
        map.get(bestReg.id).push(Object.assign({}, ln, { box: localBox, _pageBox: b }));
      }
    }
    return map;
  }

  async function runSuper(imagesIn, opts) {
    opts = opts || {};
    const images = Array.isArray(imagesIn) ? imagesIn : [imagesIn];
    const t0 = Date.now(), onProg = typeof opts.onProg === 'function' ? opts.onProg : () => {}, signal = opts.signal;
    const preFn = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.pre;
    const blocks = [], allLines = [], allRegions = [], notes = [];
    let aiCalls = 0, aiConfirmedOnce = false;

    const confirmOnce = async desc => {
      if (aiConfirmedOnce) return true;
      if (typeof opts.confirm !== 'function') throw mkErr('invalid', 'Cần xác nhận trước khi gửi vùng không chắc ra ngoài cho AI');
      const ok = await opts.confirm(desc);
      if (ok) aiConfirmedOnce = true;
      return ok;
    };

    const noPre = { trim: false, deskew: false, autoRotate: false, invertDarkBg: false, removeLines: false, binarize: false, grayscale: false, illumination: false };

    for (let p = 0; p < images.length; p++) {
      checkAbort(signal);
      onProg(5 + Math.round((p / images.length) * 15), 'Đang phân tích bố cục trang ' + (p + 1) + '/' + images.length + '…');
      let workCv = null, preCreated = false;
      try {
        if (typeof preFn === 'function') {
          const pr = await preFn(images[p], Object.assign({ mode: 'standard', binarize: false, grayscale: false, illumination: false }, opts.pre || {}));
          workCv = pr.canvas; preCreated = true;
        } else { workCv = await toCanvas(images[p]); preCreated = true; }

        const layout = await analyzeLayout(workCv, opts);
        const regs = layout.regions;
        if (!regs.length) regs.push({ id: 'reg_1', type: 'text', box: { x: 0, y: 0, w: workCv.width, h: workCv.height }, order: 1, conf: 0.7 });

        // Fast single-pass page pre-scan when >= 2 printed regions exist on the page (avoids 20-35 redundant per-region requests)
        const printedRegs = regs.filter(r => r.type === 'text' || r.type === 'header' || r.type === 'footer');
        let v3ByReg = null, distByReg = null;
        if (printedRegs.length >= 2 && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function') {
          onProg(16 + Math.round((p / images.length) * 10), 'Quét song song toàn trang (v3 + Chưng cất)…');
          const v3Task = win.LIBX.ocr2.run(workCv, {
            tier: opts.fallbackTier || 'fast', lang: opts.lang || 'vie', modelBase: opts.modelBase,
            profile: opts.profile || 'high', pre: noPre, signal
          }).catch(() => null);
          const distTask = opts.combineDistilled !== false
            ? win.LIBX.ocr2.run(workCv, {
                tier: 'distilled', localModel: 'printed', profile: opts.profile || 'high',
                beam: opts.beam, pre: noPre, signal
              }).catch(() => null)
            : Promise.resolve(null);
          const [v3PageRes, distPageRes] = await Promise.all([v3Task, distTask]);
          const v3PageLines = (v3PageRes && Array.isArray(v3PageRes.lines) ? v3PageRes.lines : []).filter(l => l && l.box && l.box.w > 0 && l.box.h > 0);
          const distPageLines = (distPageRes && Array.isArray(distPageRes.lines) ? distPageRes.lines : []).filter(l => l && l.box && l.box.w > 0 && l.box.h > 0);
          if (v3PageLines.length >= 2 || distPageLines.length >= 2) {
            v3ByReg = assignLinesToPrintedRegions(v3PageLines, regs);
            distByReg = assignLinesToPrintedRegions(distPageLines, regs);
          }
        }

        for (let ri = 0; ri < regs.length; ri++) {
          checkAbort(signal);
          const reg = regs[ri];
          allRegions.push(Object.assign({ page: p + 1 }, reg));
          onProg(26 + Math.round(((p + (ri + 1) / regs.length) / images.length) * 68), 'Đọc vùng ' + reg.type + ' (' + (ri + 1) + '/' + regs.length + ')…');

          const isPrintedType = reg.type === 'text' || reg.type === 'header' || reg.type === 'footer';
          const preV3Lines = (isPrintedType && v3ByReg) ? (v3ByReg.get(reg.id) || []) : [];
          const preDistLines = (isPrintedType && distByReg) ? (distByReg.get(reg.id) || []) : [];

          if (isPrintedType && (preV3Lines.length > 0 || preDistLines.length > 0)) {
            let txt = '', rLines = [];
            if (preV3Lines.length && preDistLines.length && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.fuseEngines === 'function') {
              const fusedReg = await win.LIBX.ocr2.fuseEngines(preV3Lines, preDistLines, {
                autoFix: false, syllables: opts.syllables, distilled: opts.distilled
              });
              txt = fusedReg.text || '';
              rLines = fusedReg.lines || [];
            } else {
              const chosen = preDistLines.length ? preDistLines : preV3Lines;
              txt = chosen.map(l => l.text).filter(Boolean).join('\n');
              rLines = chosen;
            }
            if (opts.autoFix !== false && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.fix === 'function' && txt) {
              try {
                const fx = await win.LIBX.ocr2.fix(txt, { lines: rLines, autoApply: true });
                if (fx && fx.text) txt = fx.text;
              } catch (eFx) {}
            }
            rLines.forEach(ln => {
              const pb = ln._pageBox || (ln.box ? { x: Math.max(0, reg.box.x + ln.box.x), y: Math.max(0, reg.box.y + ln.box.y), w: ln.box.w, h: ln.box.h } : reg.box);
              allLines.push(Object.assign({}, ln, { box: pb, regionType: reg.type }));
            });
            blocks.push({ type: reg.type, order: blocks.length + 1, box: reg.box, text: txt, conf: reg.conf });
            await yieldTick();
            continue;
          }

          const regCv = cropRegionCanvas(workCv, reg.box);
          try {
            if (reg.type === 'figure') {
              const fg = await readFigure(regCv, Object.assign({}, opts, { confirm: () => confirmOnce('vùng hình minh họa') }));
              blocks.push({
                type: 'figure',
                figureType: fg.figureType,
                subType: fg.subType,
                order: blocks.length + 1,
                box: reg.box,
                img: fg.dataUrl,
                labels: fg.labels,
                labelItems: fg.labelItems,
                chartSeries: fg.chartSeries,
                text: fg.text,
                conf: reg.conf
              });
            } else if (reg.type === 'table') {
              const tb = await readTable(regCv, Object.assign({}, opts, { ocrOpts: { modelBase: opts.modelBase, profile: opts.profile || 'high', beam: opts.beam } }));
              let tbCells = tb.cells, tbMd = tb.md, tbHtml = tb.html, tbCsv = tb.csv;
              if (opts.autoFix !== false && Array.isArray(tbCells) && tbCells.length && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.fix === 'function') {
                try {
                  let anyChanged = false;
                  const fixedCells = [];
                  for (let ci = 0; ci < tbCells.length; ci++) {
                    const cl = tbCells[ci];
                    const hasViWords = cl.text && cl.text.length >= 4 && !/[°π√±≤≥≠\\/]/.test(cl.text) &&
                      (/[àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵđ]/i.test(cl.text) || cl.text.trim().split(/\s+/).length >= 2);
                    if (hasViWords && /[A-Za-zÀ-ỹ]{2,}/.test(cl.text)) {
                      const fxc = await win.LIBX.ocr2.fix(cl.text, { autoApply: true });
                      if (fxc && fxc.text && fxc.text !== cl.text) {
                        anyChanged = true;
                        fixedCells.push(Object.assign({}, cl, { text: fxc.text }));
                        continue;
                      }
                    }
                    fixedCells.push(cl);
                  }
                  if (anyChanged) {
                    const fmtFixed = tableCellsToOutputs(fixedCells, tb.rows, tb.cols);
                    tbCells = fixedCells; tbMd = fmtFixed.md; tbHtml = fmtFixed.html; tbCsv = fmtFixed.csv;
                  }
                } catch (_eTblFix) {}
              }
              blocks.push({ type: 'table', order: blocks.length + 1, box: reg.box, rows: tb.rows, cols: tb.cols, cells: tbCells, md: tbMd, html: tbHtml, csv: tbCsv, text: tbMd, conf: tb.gridDetected ? 0.88 : 0.58 });
              if (tb.warning) notes.push(tb.warning);
            } else if (reg.type === 'formula') {
              let fm = null;
              try {
                fm = await readMath(regCv, Object.assign({}, opts, { confirm: () => confirmOnce('vùng công thức toán/hóa') }));
                if (!fm || (!fm.latex && !fm.unicode)) throw new Error('offline-formula-fallback');
              } catch (visErr) {
                notes.push('Vùng công thức #' + (blocks.length + 1) + ': ' + ((visErr && visErr.message) || visErr) + ' (hợp nhất v3 + chưng cất & chuẩn hóa LaTeX).');
                let fb = '';
                if (win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function') {
                  const fmTier = opts.combineDistilled !== false ? 'combined' : (opts.fallbackTier || 'fast');
                  const padFmCv = makePaddedCellCanvas(regCv, { x: 0, y: 0, w: regCv.width, h: regCv.height });
                  try {
                    const rr = await win.LIBX.ocr2.run(padFmCv, {
                      tier: fmTier, v3Tier: opts.fallbackTier || 'fast', localModel: 'printed',
                      profile: opts.profile || 'high', lang: opts.lang || 'eng', psm: '6',
                      pre: { trim: false, deskew: false, autoRotate: false, binarize: false, grayscale: false, illumination: false }
                    });
                    fb = (rr.text || '').trim();
                    if (!fb) {
                      const rrEng = await win.LIBX.ocr2.run(padFmCv, {
                        tier: 'fast', localModel: 'printed',
                        profile: opts.profile || 'high', lang: 'eng', psm: '7',
                        pre: { trim: false, deskew: false, autoRotate: false, binarize: false, grayscale: false, illumination: false }
                      });
                      fb = (rrEng && rrEng.text || '').trim();
                    }
                    if (!fb && opts.lang !== 'vie') {
                      const rrVi = await win.LIBX.ocr2.run(padFmCv, {
                        tier: 'fast', localModel: 'printed',
                        profile: opts.profile || 'high', lang: 'vie', psm: '6',
                        pre: { trim: false, deskew: false, autoRotate: false, binarize: false, grayscale: false, illumination: false }
                      });
                      fb = (rrVi && rrVi.text || '').trim();
                    }
                  } catch (e2) {} finally { freeCanvas(padFmCv); }
                }
                if (win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.fix === 'function' && fb && /[àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵđ]/i.test(fb)) {
                  try { const fxFb = await win.LIBX.ocr2.fix(fb, { autoApply: true }); fb = fxFb.text || fb; } catch (e3) {}
                }
                const ltx = normalizeTextToLatex(fb);
                const val = validateLatex(ltx);
                const uni = ltx ? latexToUnicode(ltx) : '';
                fm = { latex: ltx, unicode: uni || fb || '[Công thức cần soát]', validLatex: val.valid, latexIssues: val.valid ? [] : ['Chưa kết nối AI Vision'], conf: val.valid ? 0.65 : 0.45, via: 'fallback-normalized' };
              }
              if (fm.via === 'ai-vision') aiCalls++;
              blocks.push({ type: 'formula', order: blocks.length + 1, box: reg.box, latex: fm.latex, unicode: fm.unicode, validLatex: fm.validLatex, latexIssues: fm.latexIssues, text: fm.unicode || fm.latex || '[Công thức cần soát]', conf: fm.conf });
            } else {
              let txt = '', rLines = [];
              const hwLocalApi = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.hwLocal;
              let hwHandled = false;
              const padPx = 16;
              const paddedRegCv = doc.createElement('canvas');
              paddedRegCv.width = Math.max(1, regCv.width + padPx * 2);
              paddedRegCv.height = Math.max(1, regCv.height + padPx * 2);
              try {
                const pctx = paddedRegCv.getContext('2d');
                pctx.fillStyle = '#ffffff';
                pctx.fillRect(0, 0, paddedRegCv.width, paddedRegCv.height);
                pctx.drawImage(regCv, padPx, padPx);

                if (reg.type === 'handwriting' && hwLocalApi && hwLocalApi.ready && typeof hwLocalApi.recognize === 'function' && opts.preferLocalHw !== false) {
                  try {
                    const hwRes = await hwLocalApi.recognize(paddedRegCv, { beam: opts.beam || 4, signal });
                    if (hwRes && hwRes.text && hwRes.text.trim()) {
                      const avgHwConf = hwRes.conf != null ? hwRes.conf : 0.78;
                      const wantAiEscalation = Boolean(opts.allowAiForHandwriting && typeof opts.askVision === 'function' && avgHwConf < (opts.hwAiThreshold || 0.70));
                      if (!wantAiEscalation) {
                        txt = hwRes.text;
                        rLines = Array.isArray(hwRes.lines) ? hwRes.lines : [];
                        if (opts.combineDistilled !== false && avgHwConf < 0.72 && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function' && typeof win.LIBX.ocr2.fuseEngines === 'function') {
                          try {
                            const v3Hw = await win.LIBX.ocr2.run(paddedRegCv, {
                              tier: opts.fallbackTier || 'fast', lang: opts.lang || 'vie', profile: opts.profile || 'high',
                              pre: { trim: false, deskew: false, autoRotate: false }
                            });
                            if (v3Hw && Array.isArray(v3Hw.lines) && v3Hw.lines.length) {
                              const fusedHw = await win.LIBX.ocr2.fuseEngines(v3Hw.lines, rLines, { autoFix: false });
                              if (fusedHw && fusedHw.text) {
                                txt = fusedHw.text;
                                rLines = fusedHw.lines || rLines;
                              }
                            }
                          } catch (_eHwFuse) {}
                        }
                        hwHandled = true;
                        if (hwRes.modelUsed) notes.push('Vùng viết tay #' + (blocks.length + 1) + ': ' + hwRes.modelUsed);
                      }
                    }
                  } catch (_hwErr) {}
                }

                if (!hwHandled) {
                  const useAiHw = reg.type === 'handwriting' && typeof opts.askVision === 'function' && opts.allowAiForHandwriting;
                  const wantCombined = !useAiHw && opts.combineDistilled !== false && (reg.type === 'text' || reg.type === 'header' || reg.type === 'footer' || reg.type === 'handwriting');
                  const tierForReg = useAiHw ? 'ai' : (wantCombined ? 'combined' : (opts.fallbackTier || 'fast'));
                  if (win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.run === 'function') {
                    const rr = await win.LIBX.ocr2.run(paddedRegCv, {
                      tier: tierForReg, v3Tier: opts.fallbackTier || 'fast', lang: opts.lang || 'vie', modelBase: opts.modelBase, profile: opts.profile || 'high', beam: opts.beam, signal,
                      localModel: (tierForReg === 'distilled' || tierForReg === 'combined') ? (reg.type === 'handwriting' ? 'hw' : 'printed') : undefined,
                      pre: { trim: false, deskew: false, autoRotate: false },
                      askVision: opts.askVision, confirm: () => confirmOnce('vùng chữ viết tay')
                    });
                    txt = rr.text || ''; rLines = rr.lines || [];
                    if (rr.aiCalls) aiCalls += rr.aiCalls;
                  }
                }
              } finally { freeCanvas(paddedRegCv); }

              if (opts.autoFix !== false && win.LIBX && win.LIBX.ocr2 && typeof win.LIBX.ocr2.fix === 'function' && txt) {
                try {
                  const fx = await win.LIBX.ocr2.fix(txt, { lines: rLines, autoApply: true });
                  if (fx && fx.text) txt = fx.text;
                } catch (eFx) {}
              }
              rLines.forEach(ln => {
                const nb = ln.box ? { x: Math.max(0, reg.box.x + ln.box.x - padPx), y: Math.max(0, reg.box.y + ln.box.y - padPx), w: ln.box.w, h: ln.box.h } : reg.box;
                allLines.push(Object.assign({}, ln, { box: nb, regionType: reg.type }));
              });
              blocks.push({ type: reg.type, order: blocks.length + 1, box: reg.box, text: txt, conf: reg.conf });
            }
          } finally { freeCanvas(regCv); }
          await yieldTick();
        }
      } finally { if (preCreated) freeCanvas(workCv); }
    }

    const exp = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.export;
    const md = exp && typeof exp.toMarkdown === 'function' ? exp.toMarkdown(blocks) : blocks.map(b => b.md || b.latex || b.text || '').filter(Boolean).join('\n\n');
    const text = exp && typeof exp.toText === 'function' ? exp.toText(blocks) : blocks.map(b => b.text || '').filter(Boolean).join('\n\n');
    return { blocks, md, text, lines: allLines, regions: allRegions, notes, aiCalls, tier: 'super', elapsedMs: Date.now() - t0 };
  }

  /* ================= 2F. UI CHỒNG KHUNG VÙNG + TAB + CHẾ ĐỘ SIÊU OCR ================= */
  const REG_COLORS = {
    text: '#2563EB', handwriting: '#D97706', table: '#059669',
    formula: '#7C3AED', figure: '#DC2626', header: '#64748B', footer: '#64748B'
  };
  const REG_CYCLE = ['text', 'handwriting', 'table', 'formula', 'figure'];

  function injectSuperUiStyles() {
    if ($('o3-lo2-css')) return;
    const s = doc.createElement('style');
    s.id = 'o3-lo2-css';
    s.textContent = [
      '.o3-ovwrap{position:relative;width:100%;margin-top:8px;border:1px solid #D5DDE8;border-radius:10px;background:#fff;overflow:hidden}',
      '.o3-ovcv{display:block;width:100%;height:auto;cursor:pointer}',
      '.o3-tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}',
      '.o3-tab{min-height:40px;padding:0 12px;border:1px solid #D5DDE8;border-radius:8px;background:#fff;font:600 12.5px/1.2 inherit;cursor:pointer}',
      '.o3-tab.on{border-color:#243B8F;background:#EEF2FA;color:#243B8F}',
      '.o3-prebox{padding:10px;border:1px solid #D5DDE8;border-radius:10px;background:#fff;font-size:13px;line-height:1.5;max-height:240px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}'
    ].join('\n');
    doc.head.appendChild(s);
  }

  function enhanceO2CardWithSuperMode() {
    const card = doc.querySelector('[data-o2-card]');
    if (!card) return;
    const tiersRow = card.querySelector('.o2-tiers');
    if (tiersRow && !tiersRow.querySelector('[data-o3-superbtn]')) {
      tiersRow.style.gridTemplateColumns = 'repeat(4,minmax(0,1fr))';
      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.className = 'o2-tbtn';
      btn.setAttribute('data-o3-superbtn', '1');
      btn.innerHTML = 'Siêu OCR<small>Bố cục · Bảng</small>';
      tiersRow.appendChild(btn);
    }
  }

  const OVERLAY_STATE = { cv: null, regions: [], hints: [], blocks: [], activeTab: 'text' };

  function drawRegionsOverlay(canvasEl) {
    if (!canvasEl || !OVERLAY_STATE.cv) return;
    const src = OVERLAY_STATE.cv;
    const sc = Math.min(1, 560 / Math.max(1, src.width));
    canvasEl.width = Math.max(1, Math.round(src.width * sc));
    canvasEl.height = Math.max(1, Math.round(src.height * sc));
    const ctx = canvasEl.getContext('2d');
    ctx.drawImage(src, 0, 0, canvasEl.width, canvasEl.height);
    const placed = [];
    const collides = (a, b) => a.x < b.x + b.w + 2 && a.x + a.w + 2 > b.x && a.y < b.y + b.h + 2 && a.y + a.h + 2 > b.y;
    const scaledBoxes = OVERLAY_STATE.regions.map(r => ({ x: r.box.x * sc, y: r.box.y * sc, w: r.box.w * sc, h: r.box.h * sc }));
    OVERLAY_STATE.regions.forEach((r, idx) => {
      const col = REG_COLORS[r.type] || '#243B8F';
      const x = r.box.x * sc, y = r.box.y * sc, w = r.box.w * sc, h = r.box.h * sc;
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
      const tag = '#' + (idx + 1) + ' ' + r.type;
      ctx.font = 'bold 11px sans-serif';
      const bw = Math.min(104, ctx.measureText(tag).width + 10), bh = 16;
      const clampX = vx => Math.min(Math.max(0, vx), Math.max(0, canvasEl.width - bw));
      const clampY = vy => Math.min(Math.max(0, vy), Math.max(0, canvasEl.height - bh));
      const candidates = [
        { x: clampX(x), y: clampY(y - bh), w: bw, h: bh },
        { x: clampX(x + w + 4), y: clampY(y), w: bw, h: bh },
        { x: clampX(x - bw - 4), y: clampY(y), w: bw, h: bh },
        { x: clampX(x + w - bw), y: clampY(y - bh), w: bw, h: bh },
        { x: clampX(x), y: clampY(y + h + 2), w: bw, h: bh },
        { x: clampX(x + 2), y: clampY(y + 2), w: bw, h: bh }
      ];
      let chosen = candidates[0], bestPenalty = Infinity;
      for (const c of candidates) {
        let pen = 0;
        for (const p of placed) if (collides(c, p)) pen += 1000;
        for (let k = 0; k < scaledBoxes.length; k++) {
          if (collides(c, scaledBoxes[k])) pen += (k === idx ? 35 : 90);
        }
        if (pen < bestPenalty) { bestPenalty = pen; chosen = c; }
        if (pen === 0) break;
      }
      placed.push(chosen);
      ctx.fillStyle = col; ctx.fillRect(chosen.x, chosen.y, chosen.w, chosen.h);
      ctx.fillStyle = '#fff';
      ctx.fillText(tag, chosen.x + 4, chosen.y + 12);
    });
  }

  function renderSuperPanel(card, superRes, sourceCv) {
    if (!card) return;
    if (sourceCv) OVERLAY_STATE.cv = sourceCv;
    if (superRes) {
      OVERLAY_STATE.regions = superRes.regions || [];
      OVERLAY_STATE.blocks = superRes.blocks || [];
    }
    let panel = card.querySelector('[data-o3-superpanel]');
    if (!panel) {
      panel = doc.createElement('div');
      panel.setAttribute('data-o3-superpanel', '1');
      card.appendChild(panel);
    }
    let h = '';
    if (OVERLAY_STATE.cv && OVERLAY_STATE.regions.length) {
      h += '<div class="o3-ovwrap"><canvas class="o3-ovcv" data-o3-ovcv="1"></canvas></div>';
    }
    if (OVERLAY_STATE.blocks.length) {
      h += '<div class="o3-tabs">' + [['text', 'Văn bản'], ['md', 'Markdown + LaTeX'], ['table', 'Bảng'], ['figure', 'Hình & Vùng']]
        .map(t => '<button type="button" class="o3-tab' + (OVERLAY_STATE.activeTab === t[0] ? ' on' : '') + '" data-o3-tab="' + t[0] + '">' + E(t[1]) + '</button>').join('') + '</div>';
      const tab = OVERLAY_STATE.activeTab;
      if (tab === 'text') h += '<div class="o3-prebox">' + E(OVERLAY_STATE.blocks.map(b => b.text || '').filter(Boolean).join('\n\n')) + '</div>';
      else if (tab === 'md') {
        const expMd = win.LIBX && win.LIBX.ocr2 && win.LIBX.ocr2.export && typeof win.LIBX.ocr2.export.toMarkdown === 'function'
          ? win.LIBX.ocr2.export.toMarkdown(OVERLAY_STATE.blocks)
          : OVERLAY_STATE.blocks.map(b => b.md || (b.latex ? '$$' + b.latex + '$$' : b.text) || '').filter(Boolean).join('\n\n');
        h += '<div class="o3-prebox">' + E(expMd) + '</div>';
      } else if (tab === 'table') {
        const tbls = OVERLAY_STATE.blocks.filter(b => b.type === 'table');
        h += '<div class="o3-prebox">' + (tbls.length ? tbls.map(t => t.html || E(t.md)).join('<hr>') : 'Không có bảng trong trang này.') + '</div>';
      } else {
        const figs = OVERLAY_STATE.blocks.filter(b => b.type === 'figure');
        h += '<div class="o3-prebox">' + (figs.length ? figs.map(f => '<div><img src="' + f.img + '" style="max-width:100%;max-height:140px;display:block;margin-bottom:4px"><div>' + E(f.text || '') + '</div></div>').join('<hr>') : 'Chạm vào khung trên ảnh để đổi loại vùng.') + '</div>';
      }
    }
    panel.innerHTML = h;
    const cvEl = panel.querySelector('[data-o3-ovcv]');
    if (cvEl) drawRegionsOverlay(cvEl);
  }

  doc.addEventListener('click', async e => {
    const sb = e.target.closest && e.target.closest('[data-o3-superbtn]');
    if (sb) {
      const card = sb.closest('[data-o2-card]');
      if (card) {
        card.querySelectorAll('.o2-tbtn').forEach(b => b.classList.remove('on'));
        sb.classList.add('on');
        if (win.LIBX && win.LIBX.ocr2) win.LIBX.ocr2._superModeSelected = true;
      }
      return;
    }
    const tb = e.target.closest && e.target.closest('[data-o3-tab]');
    if (tb) {
      OVERLAY_STATE.activeTab = tb.dataset.o3Tab;
      renderSuperPanel(tb.closest('[data-o2-card]'));
      return;
    }
    const ovcv = e.target.closest && e.target.closest('[data-o3-ovcv]');
    if (ovcv && OVERLAY_STATE.cv) {
      const rect = ovcv.getBoundingClientRect();
      const sc = ovcv.width / Math.max(1, OVERLAY_STATE.cv.width);
      const px = (e.clientX - rect.left) * (ovcv.width / Math.max(1, rect.width)) / sc;
      const py = (e.clientY - rect.top) * (ovcv.height / Math.max(1, rect.height)) / sc;
      let hit = null, hitArea = Infinity;
      for (const r of OVERLAY_STATE.regions) {
        if (px >= r.box.x && px <= r.box.x + r.box.w && py >= r.box.y && py <= r.box.y + r.box.h) {
          const area = r.box.w * r.box.h;
          if (area < hitArea) { hit = r; hitArea = area; }
        }
      }
      if (hit) {
        const nextType = REG_CYCLE[(REG_CYCLE.indexOf(hit.type) + 1) % REG_CYCLE.length];
        hit.type = nextType; hit.reason = 'user-tap';
        drawRegionsOverlay(ovcv);
        say('Đã đổi loại vùng thành: ' + nextType);
      }
    }
  });

  // Smart Post-Preprocessing enhancements: sliding-window curved ruled-line suppression, adaptive peripheral clutter crop, and zero canvas leaks
  function suppressCurvedRuledLinesInCanvas(cv) {
    const w = cv.width, h = cv.height;
    if (w < 96 || h < 48) return 0;
    const ctx = cv.getContext('2d'), id = ctx.getImageData(0, 0, w, h), d = id.data;
    const lum = new Uint8Array(w * h);
    let lSum = 0;
    for (let i = 0, p = 0; i < lum.length; i++, p += 4) {
      const l = Math.round(0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2]);
      lum[i] = l; lSum += l;
    }
    const paperEst = Math.max(175, Math.min(248, Math.round(lSum / lum.length + 18)));
    const strips = 6, sw = Math.ceil(w / strips);
    let removedRows = 0;
    for (let s = 0; s < strips; s++) {
      const x0 = s * sw, x1 = Math.min(w, x0 + sw), curW = x1 - x0;
      if (curW < 24) continue;
      for (let y = 3; y < h - 3; y++) {
        const row = y * w;
        let dark = 0, thinDark = 0, brightAcc = 0, brightCnt = 0;
        for (let x = x0; x < x1; x++) {
          const v = lum[row + x];
          if (v < paperEst - 22) {
            dark++;
            const abv = lum[(y - 2) * w + x] < paperEst - 32 && lum[(y - 3) * w + x] < paperEst - 32;
            const blw = lum[(y + 2) * w + x] < paperEst - 32 && lum[(y + 3) * w + x] < paperEst - 32;
            if (!(abv && blw) && v > paperEst * 0.36) thinDark++;
          } else {
            brightAcc += v; brightCnt++;
          }
        }
        if (dark / curW >= 0.42 && thinDark / Math.max(1, dark) >= 0.40) {
          removedRows++;
          const bg = Math.max(225, brightCnt ? Math.round(brightAcc / brightCnt) : paperEst);
          for (let x = x0; x < x1; x++) {
            const p = (row + x) * 4;
            const abv = lum[(y - 2) * w + x] < paperEst - 32 && lum[(y - 3) * w + x] < paperEst - 32;
            const blw = lum[(y + 2) * w + x] < paperEst - 32 && lum[(y + 3) * w + x] < paperEst - 32;
            if (!(abv && blw) && lum[row + x] > paperEst * 0.36 && lum[row + x] < paperEst - 18) {
              d[p] = bg; d[p + 1] = bg; d[p + 2] = bg;
            }
          }
        }
      }
    }
    if (removedRows > 0) ctx.putImageData(id, 0, 0);
    return Math.round(removedRows / strips);
  }

  function trimPeripheralDeskOrMat(cv) {
    const w = cv.width, h = cv.height;
    if (w < 320 || h < 320) return null;
    const sc = Math.min(1, 320 / Math.max(w, h));
    const sw = Math.max(32, Math.round(w * sc)), sh = Math.max(32, Math.round(h * sc));
    const sm = doc.createElement('canvas'); sm.width = sw; sm.height = sh;
    try {
      const sctx = sm.getContext('2d');
      sctx.drawImage(cv, 0, 0, sw, sh);
      const sd = sctx.getImageData(0, 0, sw, sh).data;
      // Estimate clean paper brightness from central 50% core
      const cLums = [];
      for (let y = Math.floor(sh * 0.25); y < Math.ceil(sh * 0.75); y += 2) {
        for (let x = Math.floor(sw * 0.25); x < Math.ceil(sw * 0.75); x += 2) {
          const p = (y * sw + x) * 4;
          cLums.push(0.299 * sd[p] + 0.587 * sd[p + 1] + 0.114 * sd[p + 2]);
        }
      }
      cLums.sort((a, b) => a - b);
      const paperL = cLums[Math.floor(cLums.length * 0.75)] || 0;
      if (paperL < 168) return null;

      // Score each row/col by how "busy-non-paper" (bamboo mat, finger, dark desk) vs clean paper it looks
      const isRowBorder = y => {
        let nonPaper = 0, edgeHits = 0, tot = 0;
        let prevL = 0;
        const rowOff = y * sw * 4;
        for (let x = 2; x < sw - 2; x++) {
          const p = rowOff + x * 4;
          const r = sd[p], g = sd[p + 1], b = sd[p + 2];
          const l = 0.299 * r + 0.587 * g + 0.114 * b;
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          if (l < paperL - 36 || sat > 28) nonPaper++;
          if (x > 2 && Math.abs(l - prevL) > 20) edgeHits++;
          prevL = l; tot++;
        }
        return tot > 0 && ((nonPaper / tot > 0.52) || (nonPaper / tot > 0.34 && edgeHits / tot > 0.28));
      };
      const isColBorder = x => {
        let nonPaper = 0, edgeHits = 0, tot = 0;
        let prevL = 0;
        for (let y = 2; y < sh - 2; y++) {
          const p = (y * sw + x) * 4;
          const r = sd[p], g = sd[p + 1], b = sd[p + 2];
          const l = 0.299 * r + 0.587 * g + 0.114 * b;
          const sat = Math.max(r, g, b) - Math.min(r, g, b);
          if (l < paperL - 36 || sat > 28) nonPaper++;
          if (y > 2 && Math.abs(l - prevL) > 20) edgeHits++;
          prevL = l; tot++;
        }
        return tot > 0 && ((nonPaper / tot > 0.54) || (nonPaper / tot > 0.36 && edgeHits / tot > 0.30));
      };

      let sy0 = 0; while (sy0 < Math.floor(sh * 0.16) && isRowBorder(sy0)) sy0++;
      let sy1 = sh - 1; while (sy1 > Math.ceil(sh * 0.72) && isRowBorder(sy1)) sy1--;
      let sx0 = 0; while (sx0 < Math.floor(sw * 0.12) && isColBorder(sx0)) sx0++;
      let sx1 = sw - 1; while (sx1 > Math.ceil(sw * 0.88) && isColBorder(sx1)) sx1--;
      if (sy0 === 0 && sy1 === sh - 1 && sx0 === 0 && sx1 === sw - 1) return null;

      const x0 = Math.max(0, Math.round(sx0 / sc));
      const y0 = Math.max(0, Math.round(sy0 / sc));
      const x1 = Math.min(w, Math.round((sx1 + 1) / sc));
      const y1 = Math.min(h, Math.round((sy1 + 1) / sc));
      const cw = x1 - x0, ch = y1 - y0;
      if (cw < w * 0.68 || ch < h * 0.65 || (cw * ch) / (w * h) > 0.965) return null;

      const out = doc.createElement('canvas');
      out.width = cw; out.height = ch;
      const octx = out.getContext('2d');
      octx.fillStyle = '#ffffff'; octx.fillRect(0, 0, cw, ch);
      octx.drawImage(cv, x0, y0, cw, ch, 0, 0, cw, ch);
      return out;
    } finally { freeCanvas(sm); }
  }

  function countDiacriticsAboveVsBelow(cv) {
    try {
      // Render at >=1100px so 12pt Vietnamese tone marks remain >=2px area (do NOT skip area<7)
      const { bin, sw, sh } = getBinaryMap(cv, 1100);
      const vis = new Uint8Array(sw * sh);
      const stk = [], comps = [];
      for (let i = 0; i < bin.length; i++) {
        if (!bin[i] || vis[i]) continue;
        vis[i] = 1; stk.push(i);
        let area = 0, minX = sw, maxX = -1, minY = sh, maxY = -1;
        while (stk.length) {
          const cur = stk.pop(), cy = (cur / sw) | 0, cx = cur - cy * sw;
          area++; if (cx < minX) minX = cx; if (cx > maxX) maxX = cx; if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
          if (cx > 0 && bin[cur - 1] && !vis[cur - 1]) { vis[cur - 1] = 1; stk.push(cur - 1); }
          if (cx + 1 < sw && bin[cur + 1] && !vis[cur + 1]) { vis[cur + 1] = 1; stk.push(cur + 1); }
          if (cy > 0 && bin[cur - sw] && !vis[cur - sw]) { vis[cur - sw] = 1; stk.push(cur - sw); }
          if (cy + 1 < sh && bin[cur + sw] && !vis[cur + sw]) { vis[cur + sw] = 1; stk.push(cur + sw); }
        }
        if (area < 2) continue;
        const bw = maxX - minX + 1, bh = maxY - minY + 1;
        if (bw <= sw * 0.10 && bh <= sh * 0.06) comps.push({ x: minX, y: minY, w: bw, h: bh, area });
      }
      if (comps.length < 24) return { above: 0, below: 0 };
      const bodyComps = comps.filter(c => c.h >= 7 && c.w >= 3 && c.area >= 12);
      if (bodyComps.length < 12) return { above: 0, below: 0 };
      const hs = bodyComps.map(c => c.h).sort((a, b) => a - b);
      const medH = hs[hs.length >> 1] || 14;
      const smalls = comps.filter(c => c.h <= Math.max(7, medH * 0.62) && c.w <= Math.max(14, medH * 1.45) && c.area <= medH * medH * 0.45);
      let above = 0, below = 0;
      for (const s of smalls) {
        const scx = s.x + s.w * 0.5, scy = s.y + s.h * 0.5;
        let bestParent = null, bestDist = Infinity;
        for (const p of bodyComps) {
          if (p.h < medH * 0.65 || p.h > medH * 2.2) continue;
          if (scx < p.x - 4 || scx > p.x + p.w + 4) continue;
          const dist = Math.abs(scy - (p.y + p.h * 0.5));
          if (dist <= medH * 1.65 && dist < bestDist) { bestDist = dist; bestParent = p; }
        }
        if (!bestParent) continue;
        if (s.y + s.h <= bestParent.y + Math.max(3, bestParent.h * 0.28)) above++;
        else if (s.y >= bestParent.y + bestParent.h - Math.max(3, bestParent.h * 0.28)) below++;
      }
      return { above, below };
    } catch (_eRot) { return { above: 0, below: 0 }; }
  }

  function rotateCanvas180(cv) {
    const out = doc.createElement('canvas');
    out.width = cv.width; out.height = cv.height;
    const ctx = out.getContext('2d');
    ctx.translate(out.width, out.height);
    ctx.rotate(Math.PI);
    ctx.drawImage(cv, 0, 0);
    return out;
  }

  function wrapSmartPre(libx) {
    if (!libx.ocr2 || typeof libx.ocr2.pre !== 'function' || libx.ocr2.pre._o3Smart) return;
    const origPre = libx.ocr2.pre;
    const smartPre = async function (imageOrBitmap, opts) {
      opts = opts || {};
      const res = await origPre(imageOrBitmap, opts);
      if (!res || !res.canvas || opts._rawPre) return res;
      let curCv = res.canvas;
      try {
        // Guard against false 180-deg flip on printed Vietnamese/math pages (check diacritics above vs below baselines)
        if (opts.autoRotate !== false && !(Number(opts.rotation) || 0) && res.info && res.info.autoRotation === 180) {
          const stats = countDiacriticsAboveVsBelow(curCv);
          if (stats.below >= 5 && stats.below >= stats.above * 0.90) {
            const reverted = rotateCanvas180(curCv);
            freeCanvas(curCv);
            curCv = reverted;
            res.canvas = curCv;
            res.info.autoRotation = 0;
            res.info.rotation = 0;
            if (Array.isArray(res.steps)) res.steps.push('autoRotate:revert-180(abv=' + stats.above + ',blw=' + stats.below + ')');
          }
        }
        if (opts.trim !== false && opts.invertDarkBg !== true && curCv.width >= 320 && curCv.height >= 320) {
          const cropped = trimPeripheralDeskOrMat(curCv);
          if (cropped) {
            freeCanvas(curCv);
            curCv = cropped;
            res.canvas = curCv;
            res.info = res.info || {};
            res.info.width = curCv.width;
            res.info.height = curCv.height;
            res.info.trimmed = true;
            if (Array.isArray(res.steps)) res.steps.push('trim:smart-border(' + curCv.width + 'x' + curCv.height + ')');
          }
        }
        if (opts.removeLines === true) {
          const extra = suppressCurvedRuledLinesInCanvas(curCv);
          if (extra > 0 && Array.isArray(res.steps)) res.steps.push('lines-curved-removed:' + extra);
        }
      } catch (_eSmart) {}
      return res;
    };
    smartPre._o3Smart = true;
    libx.ocr2.pre = smartPre;
  }

  function attach(libx) {
    injectSuperUiStyles();
    libx.ocr2 = libx.ocr2 || {};
    wrapSmartPre(libx);
    libx.ocr2.layout = analyzeLayout;
    libx.ocr2.table = readTable;
    libx.ocr2.math = readMath;
    libx.ocr2.mathValidate = validateLatex;
    libx.ocr2.latexToUnicode = latexToUnicode;
    libx.ocr2.figure = readFigure;
    libx.ocr2._runSuper = runSuper;
    libx.ocr2._renderSuperPanel = renderSuperPanel;
    enhanceO2CardWithSuperMode();
    if (doc.body && win.MutationObserver) {
      new MutationObserver(() => enhanceO2CardWithSuperMode()).observe(doc.body, { childList: true, subtree: true });
    }
  }

  if (win.LIBX) attach(win.LIBX);
  else {
    const t0 = Date.now();
    const iv = setInterval(() => {
      if (win.LIBX) { clearInterval(iv); attach(win.LIBX); }
      else if (Date.now() - t0 >= 3000) { clearInterval(iv); say('ocr3-lo2: thiếu LIBX'); }
    }, 100);
  }
})();
