import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  OCR_MODEL_PROFILES,
  beamSearchDecodeCore,
  cer,
  dauErr,
  detectTokenLang,
  exportBlocksMarkdown,
  exportBlocksText,
  exportTableCsv,
  fuseVariantsROVER,
  isProtectedToken,
  latexToUnicode,
  normalizeTextToLatex,
  repairLatex,
  resolveModelProfile,
  tryChemMathFix,
  validateLatex,
  wer,
} from './core.ts';

describe('OCR v3 Metrics (cer, wer, dauErr)', () => {
  it('normalizes NFC and whitespace identically to v2.1', () => {
    assert.equal(cer('Xin   chào\nViệt', 'Xin chào Vi\u0065\u0323\u0302t'), 0);
    assert.ok(Math.abs(cer('abcd', 'abce') - 0.25) < 1e-6);
    assert.ok(Math.abs(wer('Thế nhưng người', 'Thế nhưng những người') - 0.25) < 1e-6);
  });

  it('detects diacritic-only errors accurately via dauErr', () => {
    // Exact match -> 0
    assert.equal(dauErr('Họ vẫn lau sạch', 'Họ vẫn lau sạch'), 0);
    // "van" vs "vẫn" (1 char out of 3), "sach" vs "sạch" (1 char out of 4) => total 2/8 = 0.25
    const err = dauErr('van sach', 'vẫn sạch');
    assert.ok(Math.abs(err - 0.25) < 1e-6, `Expected 0.25, got ${err}`);
  });
});

describe('Beam Search Decoder (beam=1 vs beam=3)', () => {
  const vocab = 'abC';
  const offset = 4;
  const eos = 2;

  it('beam=1 produces exact greedy output', async () => {
    // At step 0, token 'a' (idx 4) has -0.2, 'b' (idx 5) has -0.9
    // Even if 'b' leads to high-prob path later, greedy must pick 'a'.
    const res = await beamSearchDecodeCore({
      initState: 'init',
      sos: 1,
      eos,
      offset,
      vocab,
      maxSeqLength: 5,
      beamWidth: 1,
      stepFn: async (_tok, state, step) => {
        const lp = new Float32Array(10).fill(-20);
        if (step === 0) {
          lp[4] = -0.2;
          lp[5] = -0.9;
          return { logProbs: lp, state: 's0' };
        }
        if (step === 1 && state === 's0') {
          lp[eos] = -0.1;
          return { logProbs: lp, state: 's1' };
        }
        lp[eos] = -0.05;
        return { logProbs: lp, state: 'done' };
      },
    });
    assert.equal(res.text, 'a');
    assert.equal(res.charConf.length, 1);
    assert.ok(Math.abs(res.charConf[0] - Math.exp(-0.2)) < 1e-5);
  });

  it('beam=3 finds higher-total-probability path and returns n-best alts', async () => {
    // Step 0: 'a' (-0.5), 'b' (-0.6). Branch from 'a' hits -5.0; branch from 'b' hits -0.05 -> 'bC' wins!
    const res = await beamSearchDecodeCore({
      initState: 'root',
      sos: 1,
      eos,
      offset,
      vocab,
      maxSeqLength: 4,
      beamWidth: 3,
      topK: 3,
      stepFn: async (tok, state, step) => {
        const lp = new Float32Array(10).fill(-15);
        if (step === 0) {
          lp[4] = -0.5; // 'a'
          lp[5] = -0.6; // 'b'
          return { logProbs: lp, state: tok === 1 ? 'branch' : state };
        }
        if (step === 1) {
          if (tok === 4) lp[6] = -5.0; // 'aC' bad
          else if (tok === 5) lp[6] = -0.05; // 'bC' great
          else lp[eos] = -0.1;
          return { logProbs: lp, state: tok === 4 ? 'A' : 'B' };
        }
        lp[eos] = -0.02;
        return { logProbs: lp, state: 'done' };
      },
    });
    assert.equal(res.text, 'bC');
    assert.ok(res.alts.length >= 2);
    assert.equal(res.alts[0].text, 'bC');
    assert.equal(res.alts[1].text, 'aC');
  });
});

describe('Language-aware token classifier & Scientific Protection', () => {
  const miniVi = new Set(['trường', 'học', 'tiếng', 'việt', 'an', 'bàn']);
  it('protects English words and distinguishes Vietnamese', () => {
    assert.equal(detectTokenLang('teacher', miniVi), 'en');
    assert.equal(detectTokenLang('equilibrium', miniVi), 'en');
    assert.equal(detectTokenLang('trường', miniVi), 'vi');
    assert.equal(detectTokenLang('España', miniVi), 'other-latin');
  });

  it('protects trig functions, units, Roman numerals, and chemical formulas', () => {
    assert.equal(isProtectedToken('cos'), true);
    assert.equal(isProtectedToken('H2SO4'), true);
    assert.equal(isProtectedToken('SBD'), true);
    assert.equal(isProtectedToken('III'), true);
    assert.equal(isProtectedToken('XIII'), true);
    assert.equal(isProtectedToken('IV'), true);
    assert.equal(isProtectedToken('truomg'), false);
  });

  it('repairs chemical OCR digit/letter confusions and exposes model profiles up to beam 8', () => {
    assert.equal(tryChemMathFix('H2S04'), 'H2SO4');
    assert.equal(tryChemMathFix('Na2Ss04'), 'Na2SO4');
    assert.equal(tryChemMathFix('2H20'), '2H2O');
    assert.equal(tryChemMathFix('2026'), null);
    assert.equal(resolveModelProfile('ultra').beam, 8);
    assert.equal(OCR_MODEL_PROFILES.high.detMaxSide, 1280);
  });

  it('fuses multiple OCR variants via character-aligned ROVER consensus', () => {
    const fused = fuseVariantsROVER([
      { text: 'Họ vẫn lau sach từng vết bẩn', conf: 0.72 },
      { text: 'Họ vẫn Iau sạch từng vết bẩn', conf: 0.70 },
      { text: 'Họ văn lau sạch từng vết bẩn', conf: 0.68 },
    ]);
    assert.equal(fused.text, 'Họ vẫn lau sạch từng vết bẩn');
  });
});

describe('LaTeX Validation, Repair & Math/Chemistry Unicode Conversion', () => {
  it('validates balanced braces, left/right, and begin/end', () => {
    assert.equal(validateLatex('\\frac{1}{2} + \\sqrt{x}').valid, true);
    assert.equal(validateLatex('\\left( x + 1 \\right)').valid, true);
    const bad1 = validateLatex('\\frac{1}{2');
    assert.equal(bad1.valid, false);
    const bad2 = validateLatex('\\left( x + 1');
    assert.equal(bad2.valid, false);
  });

  it('repairs minor brace truncation and converts plain math/chem text to LaTeX', () => {
    assert.equal(validateLatex(repairLatex('\\frac{1}{2')).valid, true);
    const ltx = normalizeTextToLatex('H2SO4 + 2NaOH\nNa2SO4 + 2H2O');
    assert.equal(validateLatex(ltx).valid, true);
    assert.ok(ltx.includes('\\frac{H_{2}SO_{4} + 2NaOH}{Na_{2}SO_{4} + 2H_{2}O}'));
    const eq = normalizeTextToLatex('N2 + 3H2 <=> 2NH3');
    assert.ok(eq.includes('\\rightleftharpoons'));
    assert.equal(latexToUnicode(eq), 'N₂ + 3H₂ ⇌ 2NH₃');
  });

  it('converts Chemistry and Math LaTeX cleanly to Unicode', () => {
    assert.equal(latexToUnicode('H_2SO_4'), 'H₂SO₄');
    assert.equal(latexToUnicode('Fe^{3+} + 3OH^- \\rightarrow Fe(OH)_3'), 'Fe³⁺ + 3OH⁻ → Fe(OH)₃');
    assert.equal(latexToUnicode('N_2 + 3H_2 \\rightleftharpoons 2NH_3'), 'N₂ + 3H₂ ⇌ 2NH₃');
    assert.equal(latexToUnicode('\\sin^2 x + \\cos^2 x = 1'), 'sin² x + cos² x = 1');
  });
});

describe('Export Formatting (Text, Markdown, CSV)', () => {
  it('formats mixed blocks cleanly', () => {
    const blocks = [
      { type: 'text' as const, order: 1, box: { x: 0, y: 0, w: 100, h: 30 }, conf: 0.95, text: 'Câu 1: Cân bằng phản ứng' },
      { type: 'formula' as const, order: 2, box: { x: 0, y: 40, w: 100, h: 30 }, conf: 0.92, latex: 'H_2SO_4', unicode: 'H₂SO₄' },
      {
        type: 'table' as const,
        order: 3,
        box: { x: 0, y: 80, w: 200, h: 80 },
        conf: 0.88,
        rows: 2,
        cols: 2,
        cells: [
          { r: 0, c: 0, rs: 1, cs: 1, text: 'Chất' },
          { r: 0, c: 1, rs: 1, cs: 1, text: 'pH' },
          { r: 1, c: 0, rs: 1, cs: 1, text: 'HCl, 0.1M' },
          { r: 1, c: 1, rs: 1, cs: 1, text: '1' },
        ],
        md: '| Chất | pH |\n| --- | --- |\n| HCl, 0.1M | 1 |',
      },
    ];
    const md = exportBlocksMarkdown(blocks);
    assert.ok(md.includes('$$H_2SO_4$$'));
    assert.ok(md.includes('| Chất | pH |'));
    const txt = exportBlocksText(blocks);
    assert.ok(txt.includes('H₂SO₄'));
    const csv = exportTableCsv(blocks[2].cells!, 2, 2);
    assert.equal(csv, 'Chất,pH\n"HCl, 0.1M",1');
  });
});

describe('Distilled Vietnamese LM & Contextual OCR Rescorer', () => {
  it('rescores beam alternatives and fixes in-vocab handwriting confusions via distilled bigrams', async () => {
    const { parseDistilledLM, rescoreAltsWithDistilledLM, contextualCorrectLine } = await import('./core.ts');
    const lm = parseDistilledLM(
      {
        bigrams: [
          'thế nhưng', 'những người', 'bỏ công', 'đi tìm', 'không buồn', 'cũng không',
          'vứt trở', 'trở lại', 'phế liệu', 'vết bẩn', 'lưu giữ', 'cẩn thận', 'đi bộ',
        ],
        trigrams: ['vứt trở lại', 'vẫn lưu giữ'],
      },
      new Set([
        'thế', 'nhưng', 'những', 'người', 'đã', 'bỏ', 'công', 'đi', 'tìm', 'không', 'buồn',
        'cũng', 'với', 'vớt', 'vứt', 'trổ', 'trở', 'lại', 'đống', 'phế', 'hiệu', 'liệu',
        'họ', 'vẫn', 'lau', 'sạch', 'từng', 'vết', 'bẩm', 'bẩn', 'bầm', 'hưu', 'lưu', 'giữ',
        'cản', 'cẩn', 'thận', 'bộ',
      ])
    );

    // 1) Beam search alt rescoring picks 'trở lại' over 'trổ lại'
    const rescored = rescoreAltsWithDistilledLM(
      [
        { text: 'Thế nhưng, cũng không vớt trổ lại', score: -6.12 },
        { text: 'Thế nhưng, cũng không vớt trở lại', score: -6.35 },
      ],
      lm,
      { lmWeight: 0.12 }
    );
    assert.equal(rescored[0].text, 'Thế nhưng, cũng không vớt trở lại');

    // 2) Contextual confusion correction resolves in-vocab errors cleanly
    const hw0Fixed = contextualCorrectLine(
      'Thế nhưng, những người đã bỏ công đi tìm không buồn, cũng không vớt trở lại',
      lm,
      { conf: 0.85 }
    );
    assert.equal(
      hw0Fixed.text,
      'Thế nhưng, những người đã bỏ công đi tìm không buồn, cũng không vứt trở lại'
    );

    const hw1Fixed = contextualCorrectLine(
      'đống phế hiệu. Họ vẫn lau sạch từng vết bẩm, vẫn hưu giữ cản thận.',
      lm,
      { conf: 0.82 }
    );
    assert.equal(
      hw1Fixed.text,
      'đống phế liệu. Họ vẫn lau sạch từng vết bẩn, vẫn lưu giữ cẩn thận.'
    );

    // 3) Preserves valid standalone bigrams ("đi bộ") and protects English / formulas
    const keepSafe = contextualCorrectLine('Em đi bộ học acid H2SO4', lm, { conf: 0.78 });
    assert.equal(keepSafe.text, 'Em đi bộ học acid H2SO4');
  });
});

describe('Combined v3 + Distilled ONNX Ensemble Fusion', () => {
  it('scores accented Vietnamese and protected scientific formulas accurately', async () => {
    const { parseDistilledLM, scoreOcrLineWithDistilledLM, fuseTwoAlignedLines, fuseEngineOutputs } =
      await import('./core.ts');

    const lm = parseDistilledLM(
      {
        bigrams: ['phản ứng', 'hóa học', 'thế nhưng', 'những người', 'vứt trở', 'trở lại'],
        trigrams: ['vứt trở lại'],
        enLex: ['feature', 'map', 'encoder', 'decoder'],
      },
      new Set(['phản', 'ứng', 'hóa', 'học', 'thế', 'nhưng', 'những', 'người', 'vứt', 'vớt', 'trở', 'lại', 'tốt', 'đẹp', 'va', 'và'])
    );

    const goodVi = scoreOcrLineWithDistilledLM('Thế nhưng những người vứt trở lại', 0.9, lm);
    const badTess = scoreOcrLineWithDistilledLM('The nìuung nìngười vót tro lai |', 0.45, lm);
    assert.ok(goodVi > badTess + 8, `Expected ${goodVi} >> ${badTess}`);

    // Token-level cross-fusion takes clean formula + English from v3 and accented Vietnamese from Distilled
    const hybridLine = fuseTwoAlignedLines(
      { text: 'Phan ung H2SO4 va Feature map', conf: 0.92 },
      { text: 'Phản ứng H2S04 và Fêature map', conf: 0.85 },
      lm
    );
    assert.equal(hybridLine.text, 'Phản ứng H2SO4 và Feature map');

    // Many-to-one box matching prevents duplicating table cells & drops low-conf junk while keeping unique lines
    const fused = fuseEngineOutputs(
      [
        { text: 'Chat So mol Khoi luong', conf: 0.93, box: { x: 40, y: 100, w: 500, h: 32 } },
        { text: 'Phan ung H2SO4', conf: 0.91, box: { x: 40, y: 150, w: 280, h: 30 } },
        { text: '| ~', conf: 0.35, box: { x: 600, y: 150, w: 20, h: 25 } },
      ],
      [
        { text: 'Chat', conf: 0.88, box: { x: 45, y: 102, w: 90, h: 28 } },
        { text: 'So mol', conf: 0.88, box: { x: 180, y: 102, w: 120, h: 28 } },
        { text: 'Khoi luong', conf: 0.88, box: { x: 350, y: 102, w: 170, h: 28 } },
        { text: 'Phản ứng H2S04', conf: 0.87, box: { x: 42, y: 151, w: 270, h: 29 } },
        { text: 'hóa học tốt đẹp', conf: 0.91, box: { x: 40, y: 210, w: 260, h: 30 } },
      ],
      lm
    );
    assert.equal(fused.lines.length, 3);
    assert.equal(fused.lines[0].text, 'Chat So mol Khoi luong');
    assert.equal(fused.lines[1].text, 'Phản ứng H2SO4');
    assert.equal(fused.lines[2].text, 'hóa học tốt đẹp');
    assert.equal(fused.stats.matched, 2);
    assert.equal(fused.stats.fromDistOnly, 1);

    // Offset overlap deduplication prevents double-emitting overlapping lines
    const deduped = fuseEngineOutputs(
      [{ text: 'Phan ung hoa hoc', conf: 0.9, box: { x: 20, y: 100, w: 300, h: 30 } }],
      [{ text: 'Phản ứng hóa học', conf: 0.92, box: { x: 20, y: 112, w: 295, h: 28 } }],
      lm
    );
    assert.equal(deduped.lines.length, 1);
    assert.equal(deduped.lines[0].text, 'Phản ứng hóa học');
  });
});

describe('Smart Layout Classification & Overlap Resolution', () => {
  it('classifies MCQ prose cleanly without false formulas, detects waves/charts, and removes nested overlaps', async () => {
    const { classifyRegionStructure, resolveLayoutRegionOverlaps } = await import('./core.ts');

    // 1) Centered MCQ option "A. đi lên" (smallComps=5, NO fraction bar / 2D bimodality) MUST stay printed text
    const mcqClass = classifyRegionStructure({
      w: 140, h: 20, x: 220, y: 200, pageW: 640, pageH: 360, medCharH: 14,
      compCount: 9, smallCompCount: 5, largeSkeletonCount: 0, maxCompH: 15,
      maxArea: 45, totalArea: 220, isRuledPaper: false,
      hasMidFractionBar: false, topInkRatio: 0, botInkRatio: 0, hasVertBimodality: false,
      runsPerRowAvg: 6.2, longCursiveCount: 0, longCursiveRatio: 0,
      heightSpread: 0.25, baselineJitter: 0.08, hasAxisPair: false, hasWaveCurve: false,
      inMarginTop: false, inMarginBot: false, isShortStrip: false,
    });
    assert.equal(mcqClass.type, 'text');

    // 2) Stacked fraction equation with numerator + bar + denominator MUST classify as formula
    const fracClass = classifyRegionStructure({
      w: 220, h: 46, x: 200, y: 180, pageW: 640, pageH: 480, medCharH: 14,
      compCount: 18, smallCompCount: 8, largeSkeletonCount: 0, maxCompH: 16,
      maxArea: 120, totalArea: 720, isRuledPaper: false,
      hasMidFractionBar: true, topInkRatio: 0.28, botInkRatio: 0.30, hasVertBimodality: true,
      runsPerRowAvg: 3.1, longCursiveCount: 0, longCursiveRatio: 0,
      heightSpread: 0.4, baselineJitter: 0.1, hasAxisPair: false, hasWaveCurve: false,
      inMarginTop: false, inMarginBot: false, isShortStrip: false,
    });
    assert.equal(fracClass.type, 'formula');

    // 3) Wave diagram (A--M--N--B sinusoidal curve + dashed axis) MUST classify as figure
    const waveClass = classifyRegionStructure({
      w: 185, h: 42, x: 420, y: 65, pageW: 640, pageH: 360, medCharH: 13,
      compCount: 14, smallCompCount: 6, largeSkeletonCount: 1, maxCompH: 36,
      maxArea: 420, totalArea: 760, isRuledPaper: false,
      hasMidFractionBar: false, topInkRatio: 0, botInkRatio: 0, hasVertBimodality: false,
      runsPerRowAvg: 2.6, longCursiveCount: 1, longCursiveRatio: 0.07,
      heightSpread: 0.7, baselineJitter: 0.14, hasAxisPair: false, hasWaveCurve: true,
      inMarginTop: false, inMarginBot: false, isShortStrip: false,
    });
    assert.equal(waveClass.type, 'figure');

    // 4) Ruled-paper handwriting MUST stay handwriting even if skeleton spans wide
    const hwRuledClass = classifyRegionStructure({
      w: 360, h: 64, x: 110, y: 260, pageW: 640, pageH: 960, medCharH: 18,
      compCount: 42, smallCompCount: 10, largeSkeletonCount: 1, maxCompH: 48,
      maxArea: 320, totalArea: 1900, isRuledPaper: true,
      hasMidFractionBar: false, topInkRatio: 0, botInkRatio: 0, hasVertBimodality: false,
      runsPerRowAvg: 6.8, longCursiveCount: 5, longCursiveRatio: 0.12,
      heightSpread: 1.05, baselineJitter: 0.28, hasAxisPair: false, hasWaveCurve: false,
      inMarginTop: false, inMarginBot: false, isShortStrip: false,
    });
    assert.equal(hwRuledClass.type, 'handwriting');

    // 5) Overlap resolver drops huge wrapper swallowing inner blocks and absorbs trapped fragments in figures
    const resolved = resolveLayoutRegionOverlaps(
      [
        { id: 'big_wrap', type: 'text', box: { x: 20, y: 40, w: 600, h: 300 }, order: 1, conf: 0.8 },
        { id: 'r1', type: 'text', box: { x: 30, y: 50, w: 560, h: 45 }, order: 2, conf: 0.85 },
        { id: 'r2', type: 'text', box: { x: 30, y: 110, w: 560, h: 45 }, order: 3, conf: 0.85 },
        { id: 'fig', type: 'figure', box: { x: 400, y: 180, w: 180, h: 120 }, order: 4, conf: 0.9 },
        { id: 'fig_label', type: 'text', box: { x: 430, y: 240, w: 40, h: 20 }, order: 5, conf: 0.8 },
      ],
      640,
      360
    );
    assert.equal(resolved.some((r) => r.id === 'big_wrap'), false);
    assert.equal(resolved.some((r) => r.id === 'fig_label'), false);
    assert.equal(resolved.length, 3);
  });

  it('prevents stuttered fusion bloat, keeps wide top prose as text, and deduplicates overlapping boxes', async () => {
    const {
      parseDistilledLM,
      scoreOcrLineWithDistilledLM,
      fuseTwoAlignedLines,
      mergeGroupLines,
      classifyRegionStructure,
      resolveLayoutRegionOverlaps,
    } = await import('./core.ts');

    const lm = parseDistilledLM(
      {
        bigrams: ['tâm trương', 'giá trị', 'trị lượng', 'lượng giác', 'giãn ra'],
      },
      new Set(['tâm', 'trương', 'cáp', 'giá', 'trị', 'lượng', 'giác', 'xã', 'là', 'khi', 'tim', 'giãn', 'ra'])
    );

    // 1) Stuttered duplicate phrases lose to concise clean lines
    const cleanScore = scoreOcrLineWithDistilledLM('giá trị lượng giác', 0.9, lm);
    const stutterScore = scoreOcrLineWithDistilledLM('giá trị xã là giá trị lượng giác', 0.9, lm);
    assert.ok(cleanScore > stutterScore, `Expected clean (${cleanScore}) > stutter (${stutterScore})`);

    const fused = fuseTwoAlignedLines(
      { text: 'tâm trương', conf: 0.92 },
      { text: 'tâm cáp tâm trương', conf: 0.88 },
      lm
    );
    assert.equal(fused.text, 'tâm trương');

    // 2) Horizontally subsumed DBNet boxes are deduplicated instead of glued twice
    const merged = mergeGroupLines(
      [
        { text: 'tâm cáp', conf: 0.72, box: { x: 100, y: 50, w: 70, h: 24 } },
        { text: 'tâm trương', conf: 0.91, box: { x: 102, y: 50, w: 120, h: 24 } },
      ],
      'distilled'
    );
    assert.equal(merged.text, 'tâm trương');

    // 3) Wide body paragraph at y=8 after trimMargins stays text, while tiny corner page tag stays footer
    const topBody = classifyRegionStructure({
      w: 540, h: 36, x: 20, y: 6, pageW: 640, pageH: 900, medCharH: 12,
      compCount: 52, smallCompCount: 20, largeSkeletonCount: 0, maxCompH: 14,
      maxArea: 60, totalArea: 1200, isRuledPaper: false,
      hasMidFractionBar: false, topInkRatio: 0, botInkRatio: 0, hasVertBimodality: false,
      runsPerRowAvg: 7.5, longCursiveCount: 0, longCursiveRatio: 0,
      heightSpread: 0.25, baselineJitter: 0.08, hasAxisPair: false, hasWaveCurve: false,
      inMarginTop: true, inMarginBot: false, isShortStrip: false,
    });
    assert.equal(topBody.type, 'text');

    const cornerPageNum = classifyRegionStructure({
      w: 28, h: 16, x: 580, y: 878, pageW: 640, pageH: 900, medCharH: 12,
      compCount: 2, smallCompCount: 0, largeSkeletonCount: 0, maxCompH: 14,
      maxArea: 55, totalArea: 100, isRuledPaper: false,
      hasMidFractionBar: false, topInkRatio: 0, botInkRatio: 0, hasVertBimodality: false,
      runsPerRowAvg: 2.0, longCursiveCount: 0, longCursiveRatio: 0,
      heightSpread: 0.1, baselineJitter: 0.05, hasAxisPair: false, hasWaveCurve: false,
      inMarginTop: false, inMarginBot: true, isShortStrip: false,
    });
    assert.equal(cornerPageNum.type, 'footer');

    // 4) Overlapping inline formula fragments merge instead of staying duplicate overlays
    const ovFixed = resolveLayoutRegionOverlaps(
      [
        { id: 'f1', type: 'formula', box: { x: 100, y: 200, w: 150, h: 42 }, order: 1, conf: 0.85 },
        { id: 'f2', type: 'formula', box: { x: 180, y: 202, w: 120, h: 40 }, order: 2, conf: 0.84 },
      ],
      640,
      900
    );
    assert.equal(ovFixed.length, 1);

    // 5) Concise accurate line beats multi-word hallucinated seq2seq bloat on the same row
    const antiBloat = fuseTwoAlignedLines(
      { text: 'Nhận biết công thức nghiệm của phương trình sin x', conf: 0.90 },
      { text: '1922 HD2 Nhận biết công thức và thực nghiệm của phương thế trong trình sin x', conf: 0.85 },
      lm
    );
    assert.equal(antiBloat.text, 'Nhận biết công thức nghiệm của phương trình sin x');

    // 6) Fuzzy seam stitch skips noisy boundary tokens on both tail of chunk1 & head of chunk2
    const { stitchGroupTexts } = await import('./core');
    assert.equal(
      stitchGroupTexts(['Để giải phương trình, thông thường', 'trong thường ta biến đổi']),
      'Để giải phương trình, thông thường ta biến đổi'
    );
    assert.equal(
      stitchGroupTexts(['Để giải phương trình, thông tl', '13 thông thường ta biến đổi']),
      'Để giải phương trình, thông thường ta biến đổi'
    );
    assert.equal(
      stitchGroupTexts(['Cho hình lăng trụ tam giác ABC', "1980 giác ABC.A'B'C'."]),
      "Cho hình lăng trụ tam giác ABC.A'B'C'."
    );

    // 7) Phantom 19xx year hallucination loses to clean uncorrupted line
    const noPhantomYr = fuseTwoAlignedLines(
      { text: '4.41. Cho hình chóp S.ABCD có đáy ABCD là hình thang', conf: 0.86 },
      { text: '1984.41. Cho hình chóp S.ABCD có đáy ABCD là hình thang', conf: 0.88 },
      lm
    );
    assert.equal(noPhantomYr.text, '4.41. Cho hình chóp S.ABCD có đáy ABCD là hình thang');

    // 8) Short math/geometry seam stitching + math operator preservation + same-row lexical overlap dedup
    assert.equal(
      stitchGroupTexts(['Cho hình chóp S.AB', 'Phọp S.ABCD có đáy là hình thang']),
      'Cho hình chóp S.ABCD có đáy là hình thang'
    );
    assert.equal(
      stitchGroupTexts(['AB//', 'Trog, AB//CD']),
      'AB//CD'
    );
    const keepMathOp = fuseTwoAlignedLines(
      { text: 'Mặt phẳng chứa AB // CD tại điểm M', conf: 0.85 },
      { text: 'Mặt phẳng chứa AB/CD tại điểm M', conf: 0.90 },
      lm
    );
    assert.equal(keepMathOp.text, 'Mặt phẳng chứa AB // CD tại điểm M');

    const dedupOffset = mergeGroupLines(
      [
        { text: 'Trong hình vẽ bên', conf: 0.85, box: { x: 20, y: 100, w: 120, h: 24 } },
        { text: 'Trong hình vẽ bên dưới', conf: 0.90, box: { x: 18, y: 100, w: 190, h: 24 } },
      ],
      'distilled'
    );
    assert.equal(dedupOffset.text, 'Trong hình vẽ bên dưới');

    // 9) Detailed figure sub-type classification + table border strip helper
    const { classifyFigureSubtypeDetailed, filterEdgeGridInkRun } = await import('./core.ts');
    assert.deepEqual(
      classifyFigureSubtypeDetailed({
        sw: 320, sh: 220,
        hLines: [{ x0: 40, x1: 290, y: 185 }],
        vLines: [{ x: 42, y0: 20, y1: 188 }],
        barCount: 4,
      }),
      { figureType: 'chart', subType: 'bar-chart' }
    );
    assert.deepEqual(
      classifyFigureSubtypeDetailed({
        sw: 320, sh: 220,
        hLines: [{ x0: 30, x1: 290, y: 120 }],
        vLines: [{ x: 48, y0: 20, y1: 195 }],
        hasWaveCurve: true,
      }),
      { figureType: 'chart', subType: 'wave-diagram' }
    );
    assert.deepEqual(
      classifyFigureSubtypeDetailed({
        sw: 320, sh: 220,
        hLines: [{ x0: 50, x1: 260, y: 180 }],
        vLines: [],
        diagCount: 3,
      }),
      { figureType: 'geometry', subType: 'geometry' }
    );
    assert.equal(filterEdgeGridInkRun([0.85, 0.78, 0.12]), 2);
    assert.equal(filterEdgeGridInkRun([0.08, 0.75, 0.09]), 2);
    assert.equal(filterEdgeGridInkRun([0.10, 0.14, 0.08]), 0);
  });

  it('detects open horizontal-rule tables, splits multi-row intervals, matches chart series, and exports complete Markdown', async () => {
    const {
      classifyFigureSubtypeDetailed,
      detectOpenHorizontalTableMetrics,
      exportBlocksMarkdown,
      exportMarkdownDocument,
      formatTableCellsMarkdown,
      matchChartLabelsToSeries,
      splitIntervalRowsByProjection,
    } = await import('./core.ts');

    // 1) Row splitting between consecutive horizontal rules (open academic table)
    const rProj = new Float32Array(120);
    for (let y = 10; y <= 24; y++) rProj[y] = 0.20; // row 1 inside [0..35]
    for (let y = 45; y <= 58; y++) rProj[y] = 0.22; // row 2 inside [35..115]
    for (let y = 78; y <= 92; y++) rProj[y] = 0.25; // row 3 inside [35..115]
    const splitYs = splitIntervalRowsByProjection([0, 35, 115], rProj, 1);
    assert.equal(splitYs.length, 4, `Expected 4 Y boundaries (3 rows), got ${JSON.stringify(splitYs)}`);
    assert.ok(splitYs[2] >= 60 && splitYs[2] <= 76);

    // 2) Open academic table metrics (3 horizontal rules, 2 vertical gutters, 0 vertical borders)
    const colProjBody = new Float32Array(240).fill(0.25);
    for (let x = 75; x <= 95; x++) colProjBody[x] = 0; // gutter 1
    for (let x = 155; x <= 175; x++) colProjBody[x] = 0; // gutter 2
    const openTbl = detectOpenHorizontalTableMetrics({
      hLines: [
        { x0: 10, x1: 230, y: 4 },
        { x0: 10, x1: 230, y: 35 },
        { x0: 10, x1: 230, y: 115 },
      ],
      vLines: [],
      sw: 240,
      sh: 120,
      rowProj: rProj,
      colProjBody,
    });
    assert.equal(openTbl.detected, true);
    assert.equal(openTbl.gutterCount, 2);
    assert.equal(openTbl.rowBandCount, 3);

    // 3) Extended chart subtype detection: pie, horizontal bar, line chart
    assert.deepEqual(
      classifyFigureSubtypeDetailed({ sw: 240, sh: 240, hLines: [], vLines: [], pieScore: 0.78 }),
      { figureType: 'chart', subType: 'pie-chart' }
    );
    assert.deepEqual(
      classifyFigureSubtypeDetailed({
        sw: 320, sh: 220,
        hLines: [{ x0: 40, x1: 290, y: 190 }],
        vLines: [{ x: 42, y0: 20, y1: 192 }],
        hBarCount: 4,
      }),
      { figureType: 'chart', subType: 'hbar-chart' }
    );
    assert.deepEqual(
      classifyFigureSubtypeDetailed({
        sw: 320, sh: 220,
        hLines: [{ x0: 40, x1: 290, y: 190 }],
        vLines: [{ x: 42, y0: 20, y1: 192 }],
        lineCurveCount: 1,
      }),
      { figureType: 'chart', subType: 'line-chart' }
    );

    // 4) Chart bar geometry <-> OCR label matching
    const matchedSeries = matchChartLabelsToSeries(
      [
        { index: 0, nx: 0.25, ny: 0.42, relSize: 0.5 },
        { index: 1, nx: 0.50, ny: 0.25, relSize: 0.8 },
        { index: 2, nx: 0.75, ny: 0.62, relSize: 0.3 },
      ],
      [
        { text: 'Toán', nx: 0.25, ny: 0.90 },
        { text: 'Lý', nx: 0.50, ny: 0.90 },
        { text: 'Hóa', nx: 0.75, ny: 0.90 },
        { text: '50', nx: 0.25, ny: 0.36 },
        { text: '80', nx: 0.50, ny: 0.19 },
        { text: '30', nx: 0.75, ny: 0.56 },
      ],
      'vertical'
    );
    assert.equal(matchedSeries.length, 3);
    assert.equal(matchedSeries[0].label, 'Toán');
    assert.equal(matchedSeries[0].value, '50');
    assert.equal(matchedSeries[1].label, 'Lý');
    assert.equal(matchedSeries[1].value, '80');

    // 5) Complete GFM table + reference-link image + chartSeries Markdown export
    const spannedMd = formatTableCellsMarkdown(
      [
        { r: 0, c: 0, rs: 1, cs: 2, text: 'Bảng tổng hợp' },
        { r: 1, c: 0, rs: 1, cs: 1, text: 'Môn' },
        { r: 1, c: 1, rs: 1, cs: 1, text: 'Điểm' },
      ],
      2,
      2
    );
    assert.ok(spannedMd.includes('| Bảng tổng hợp | ↳ |'));
    assert.ok(spannedMd.includes('Ghi chú ô gộp'));

    const fullMd = exportBlocksMarkdown([
      { type: 'text', order: 1, box: { x: 0, y: 0, w: 300, h: 30 }, conf: 0.95, text: 'Bài 1: Thống kê điểm số' },
      { type: 'formula', order: 2, box: { x: 0, y: 40, w: 200, h: 30 }, conf: 0.92, latex: '\\frac{H_2SO_4}{2}' },
      {
        type: 'figure',
        order: 3,
        box: { x: 0, y: 80, w: 320, h: 200 },
        conf: 0.9,
        figureType: 'chart',
        subType: 'bar-chart',
        labels: ['Toán', 'Lý', 'Hóa'],
        chartSeries: matchedSeries,
        img: 'data:image/png;base64,AAA',
      },
    ]);
    assert.ok(fullMd.includes('### Bài 1: Thống kê điểm số'));
    assert.ok(fullMd.includes('$$\\frac{H_2SO_4}{2}$$'));
    assert.ok(fullMd.includes('> **[Biểu đồ cột · 320×200px]**'));
    assert.ok(fullMd.includes('| Toán | 50 | 31.3% |'));
    assert.ok(fullMd.includes('![Biểu đồ cột: Toán, Lý, Hóa][fig-1]'));
    assert.ok(fullMd.includes('[fig-1]: data:image/png;base64,AAA'));

    const plainDocMd = exportMarkdownDocument({ text: 'Chương I\n• Ý thứ nhất\nCâu 2: Giải phương trình' });
    assert.ok(plainDocMd.includes('## Chương I'));
    assert.ok(plainDocMd.includes('- Ý thứ nhất'));
    assert.ok(plainDocMd.includes('### Câu 2: Giải phương trình'));
  });
});
