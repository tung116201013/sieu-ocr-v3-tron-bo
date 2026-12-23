/**
 * Pure TypeScript core logic for Dobai OCR v3 ("Siêu OCR").
 * Decoupled from browser DOM so every algorithm can be unit-tested in Node (`node:test`)
 * and kept aligned with the browser IIFE modules under `public/ocr3/`.
 */

export interface DecoderAlt {
  text: string;
  score: number;
}

export interface DecodedSequence {
  text: string;
  conf: number;
  charConf: number[];
  alts: DecoderAlt[];
}

export interface DecoderStepResult {
  logProbs: Float32Array | number[];
  state: unknown;
}

export interface TokenFixChange {
  id: number;
  from: string;
  to: string;
  line: number;
  partIdx: number;
  reason: string;
  applied: boolean;
}

export interface RegionBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type RegionType = 'text' | 'handwriting' | 'table' | 'formula' | 'figure' | 'header' | 'footer';

export interface RegionItem {
  id: string;
  type: RegionType;
  box: RegionBox;
  order: number;
  conf: number;
  reason?: string;
}

export interface ChartSeriesPoint {
  label: string;
  value?: string | number;
  pct?: number;
  metric?: string;
}

export interface FigureLabelItem {
  text: string;
  nx: number;
  ny: number;
}

export interface OutputBlock {
  type: RegionType;
  order: number;
  box: RegionBox;
  conf: number;
  text?: string;
  md?: string;
  html?: string;
  csv?: string;
  latex?: string;
  unicode?: string;
  cells?: Array<{ r: number; c: number; rs: number; cs: number; text: string }>;
  rows?: number;
  cols?: number;
  img?: string;
  figureType?: 'chart' | 'geometry' | 'diagram' | string;
  subType?: DetailedFigureSubType | string;
  labels?: string[];
  labelItems?: FigureLabelItem[];
  chartSeries?: ChartSeriesPoint[];
  summaryMd?: string;
  notes?: string[];
}

export function normText(s: unknown): string {
  return String(s == null ? '' : s)
    .normalize('NFC')
    .replace(/\s+/g, ' ')
    .trim();
}

export function editDist<T>(seqA: readonly T[], seqB: readonly T[]): number {
  const m = seqA.length;
  const n = seqB.length;
  if (!m) return n;
  if (!n) return m;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ai = seqA[i - 1];
    for (let j = 1; j <= n; j++) {
      const cost = ai === seqB[j - 1] ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

export function cer(hyp: unknown, ref: unknown): number {
  const a = Array.from(normText(hyp));
  const b = Array.from(normText(ref));
  return !b.length ? (a.length ? 1 : 0) : editDist(a, b) / b.length;
}

export function wer(hyp: unknown, ref: unknown): number {
  const na = normText(hyp);
  const nb = normText(ref);
  const a = na ? na.split(' ') : [];
  const b = nb ? nb.split(' ') : [];
  return !b.length ? (a.length ? 1 : 0) : editDist(a, b) / b.length;
}

export function stripViDiacritics(s: string): string {
  return s
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .normalize('NFC');
}

/**
 * Computes diacritic-only error rate: characters whose base Latin letter matches
 * in Needleman-Wunsch alignment on base characters, yet NFC full characters differ.
 */
export function dauErr(hyp: unknown, ref: unknown): number {
  const a = Array.from(normText(hyp));
  const b = Array.from(normText(ref));
  if (!b.length) return 0;

  const baseA = a.map(stripViDiacritics);
  const baseB = b.map(stripViDiacritics);
  const m = baseA.length;
  const n = baseB.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = baseA[i - 1] === baseB[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }

  let i = m;
  let j = n;
  let dauMismatch = 0;
  while (i > 0 && j > 0) {
    if (baseA[i - 1] === baseB[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      if (a[i - 1] !== b[j - 1]) dauMismatch++;
      i--;
      j--;
    } else if (dp[i][j] === dp[i - 1][j - 1] + 1) {
      i--;
      j--;
    } else if (dp[i][j] === dp[i - 1][j] + 1) {
      i--;
    } else {
      j--;
    }
  }
  return dauMismatch / b.length;
}

export type OcrModelProfileId = 'standard' | 'high' | 'ultra';

export interface OcrModelProfile {
  id: OcrModelProfileId;
  label: string;
  beam: number;
  detMaxSide: number;
  detBoxExpand: number;
  lengthPenalty: number;
  lmWeight: number;
  bigramBoost: number;
  variants: string[];
  roverVote: boolean;
  fastUpscaleMinH: number;
}

export const OCR_MODEL_PROFILES: Record<OcrModelProfileId, OcrModelProfile> = {
  standard: {
    id: 'standard',
    label: 'Chuẩn · Beam 3 · 960px',
    beam: 3,
    detMaxSide: 960,
    detBoxExpand: 2.15,
    lengthPenalty: 0.7,
    lmWeight: 0.25,
    bigramBoost: 0.25,
    variants: ['contrast', 'sauvola'],
    roverVote: false,
    fastUpscaleMinH: 40,
  },
  high: {
    id: 'high',
    label: 'Nâng cao · Beam 5 · 1280px',
    beam: 5,
    detMaxSide: 1280,
    detBoxExpand: 2.25,
    lengthPenalty: 0.72,
    lmWeight: 0.35,
    bigramBoost: 0.35,
    variants: ['contrast', 'sauvola', 'sharpen', 'clahe'],
    roverVote: true,
    fastUpscaleMinH: 52,
  },
  ultra: {
    id: 'ultra',
    label: 'Siêu sâu · Beam 8 · 1600px + ROVER',
    beam: 8,
    detMaxSide: 1600,
    detBoxExpand: 2.35,
    lengthPenalty: 0.75,
    lmWeight: 0.45,
    bigramBoost: 0.45,
    variants: ['contrast', 'sauvola', 'tall', 'sharpen', 'clahe'],
    roverVote: true,
    fastUpscaleMinH: 64,
  },
};

export function resolveModelProfile(profile?: OcrModelProfileId | string): OcrModelProfile {
  if (profile === 'standard' || profile === 'high' || profile === 'ultra') {
    return OCR_MODEL_PROFILES[profile];
  }
  return OCR_MODEL_PROFILES.high;
}

export function alignPairChars(a: readonly string[], b: readonly string[]): Array<[string, string]> {
  const m = a.length;
  const n = b.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  const pairs: Array<[string, string]> = [];
  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
      pairs.push([a[i - 1], b[j - 1]]);
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      pairs.push([a[i - 1], '']);
      i--;
    } else {
      pairs.push(['', b[j - 1]]);
      j--;
    }
  }
  return pairs.reverse();
}

/**
 * Recognizer Output Voting Error Reduction (ROVER):
 * Aligns multiple candidate recognitions at character level so isolated errors in
 * individual preprocessing variants cancel out into a lower-CER consensus string.
 */
export function fuseVariantsROVER(
  candidates: Array<{ text: string; conf: number }>
): { text: string; conf: number; voted: boolean } {
  const valid = candidates.filter((c) => c && normText(c.text).length > 0);
  if (!valid.length) return { text: '', conf: 0, voted: false };
  if (valid.length === 1) return { text: normText(valid[0].text), conf: valid[0].conf, voted: false };

  const sorted = valid.slice().sort((a, b) => b.conf - a.conf);
  const backbone = Array.from(normText(sorted[0].text));
  const weights = sorted.map((c) => Math.max(0.2, Math.min(1.5, c.conf + 0.25)));

  // Build aligned matrix rows of length = backbone.length + optional insertions
  const slotVotes: Array<Map<string, number>> = backbone.map((ch) => {
    const mp = new Map<string, number>();
    mp.set(ch, weights[0]);
    return mp;
  });

  for (let k = 1; k < sorted.length; k++) {
    const seq = Array.from(normText(sorted[k].text));
    const aligned = alignPairChars(backbone, seq);
    let bIdx = 0;
    for (const [bc, sc] of aligned) {
      if (bc !== '' && bIdx < slotVotes.length) {
        const key = sc; // '' means deletion vote
        slotVotes[bIdx].set(key, (slotVotes[bIdx].get(key) || 0) + weights[k]);
        bIdx++;
      }
    }
  }

  let out = '';
  for (const mp of slotVotes) {
    let bestCh = '';
    let bestW = -1;
    for (const [ch, w] of mp.entries()) {
      if (w > bestW) {
        bestW = w;
        bestCh = ch;
      }
    }
    out += bestCh;
  }
  const fused = normText(out);
  const avgConf = sorted.reduce((s, c) => s + c.conf, 0) / sorted.length;
  return {
    text: fused || normText(sorted[0].text),
    conf: Math.min(0.99, avgConf + (sorted.length > 2 ? 0.04 : 0.02)),
    voted: fused !== normText(sorted[0].text),
  };
}

/**
 * Pure async beam search decoder matching VietOCR greedy step-for-step at beam=1.
 */
export async function beamSearchDecodeCore(params: {
  initState: unknown;
  sos: number;
  eos: number;
  offset: number;
  vocab: string;
  maxSeqLength: number;
  beamWidth?: number;
  topK?: number;
  stepFn: (tokenId: number, state: unknown, step: number) => Promise<DecoderStepResult>;
  disposeState?: (state: unknown) => void;
}): Promise<DecodedSequence> {
  const {
    initState,
    sos,
    eos,
    offset,
    vocab,
    maxSeqLength,
    beamWidth = 3,
    topK = 3,
    stepFn,
    disposeState,
  } = params;
  const beam = Math.max(1, Math.min(8, Math.round(beamWidth)));

  // Exact greedy fast path for beam === 1 (v2.1 regression invariant)
  if (beam === 1) {
    let curTok = sos;
    let state = initState;
    const chars: string[] = [];
    const charConf: number[] = [];
    let score = 0;
    try {
      for (let step = 0; step < maxSeqLength; step++) {
        const res = await stepFn(curTok, state, step);
        const prev = state;
        state = res.state;
        if (disposeState && prev !== state && prev !== initState) {
          disposeState(prev);
        }
        const lp = res.logProbs;
        let bestId = 0;
        let bestVal = -Infinity;
        for (let j = 0; j < lp.length; j++) {
          if (lp[j] > bestVal) {
            bestVal = lp[j];
            bestId = j;
          }
        }
        if (bestId === eos) break;
        const vIdx = bestId - offset;
        if (vIdx >= 0 && vIdx < vocab.length) {
          chars.push(vocab[vIdx]);
          const p = bestVal <= 0 ? Math.exp(bestVal) : 1 / (1 + Math.exp(-bestVal));
          charConf.push(p);
        }
        score += bestVal;
        curTok = bestId;
      }
    } finally {
      if (disposeState && state && state !== initState) disposeState(state);
    }
    const text = chars.join('');
    const conf = charConf.length ? charConf.reduce((a, b) => a + b, 0) / charConf.length : 0;
    return { text, conf, charConf, alts: text ? [{ text, score }] : [] };
  }

  interface BeamHyp {
    tok: number;
    state: unknown;
    chars: string[];
    charConf: number[];
    score: number;
    done: boolean;
  }

  let active: BeamHyp[] = [
    { tok: sos, state: initState, chars: [], charConf: [], score: 0, done: false },
  ];
  const finished: BeamHyp[] = [];

  try {
    for (let step = 0; step < maxSeqLength; step++) {
      if (!active.length) break;
      const nextCands: BeamHyp[] = [];
      for (const hyp of active) {
        const res = await stepFn(hyp.tok, hyp.state, step);
        const lp = res.logProbs;
        // Find top `beam` token indices
        const topIndices: number[] = [];
        for (let j = 0; j < lp.length; j++) {
          if (j === sos) continue;
          if (topIndices.length < beam) {
            topIndices.push(j);
            topIndices.sort((a, b) => lp[b] - lp[a]);
          } else if (lp[j] > lp[topIndices[topIndices.length - 1]]) {
            topIndices[topIndices.length - 1] = j;
            topIndices.sort((a, b) => lp[b] - lp[a]);
          }
        }
        for (const id of topIndices) {
          const val = lp[id];
          const nextScore = hyp.score + val;
          if (id === eos) {
            finished.push({
              tok: id,
              state: null,
              chars: hyp.chars.slice(),
              charConf: hyp.charConf.slice(),
              score: nextScore,
              done: true,
            });
          } else {
            const vIdx = id - offset;
            const nextChars = hyp.chars.slice();
            const nextConf = hyp.charConf.slice();
            if (vIdx >= 0 && vIdx < vocab.length) {
              nextChars.push(vocab[vIdx]);
              nextConf.push(val <= 0 ? Math.exp(val) : 1 / (1 + Math.exp(-val)));
            }
            nextCands.push({
              tok: id,
              state: res.state,
              chars: nextChars,
              charConf: nextConf,
              score: nextScore,
              done: false,
            });
          }
        }
        if (disposeState && hyp.state && hyp.state !== initState && hyp.state !== res.state) {
          // Parent state no longer needed unless shared elsewhere
          if (!nextCands.some((c) => c.state === hyp.state)) {
            disposeState(hyp.state);
          }
        }
      }
      nextCands.sort((a, b) => b.score / Math.max(1, b.chars.length) - a.score / Math.max(1, a.chars.length));
      const kept = nextCands.slice(0, beam);
      const discarded = nextCands.slice(beam);
      if (disposeState) {
        for (const d of discarded) {
          if (d.state && d.state !== initState && !kept.some((k) => k.state === d.state)) {
            disposeState(d.state);
          }
        }
      }
      active = kept;
      if (finished.length >= beam * 2 && (!active.length || active[0].score < finished[0].score)) {
        break;
      }
    }
  } finally {
    if (disposeState) {
      for (const h of active) {
        if (h.state && h.state !== initState) disposeState(h.state);
      }
    }
  }

  const all = finished.concat(active).filter((h) => h.chars.length > 0);
  all.sort(
    (a, b) =>
      b.score / Math.pow(Math.max(1, b.chars.length), 0.7) -
      a.score / Math.pow(Math.max(1, a.chars.length), 0.7)
  );

  const uniqueAlts: DecoderAlt[] = [];
  const seen = new Set<string>();
  for (const h of all) {
    const t = h.chars.join('');
    if (!seen.has(t)) {
      seen.add(t);
      uniqueAlts.push({ text: t, score: Number(h.score.toFixed(4)) });
      if (uniqueAlts.length >= topK) break;
    }
  }

  const best = all[0];
  if (!best) return { text: '', conf: 0, charConf: [], alts: [] };
  const conf = best.charConf.length
    ? best.charConf.reduce((a, b) => a + b, 0) / best.charConf.length
    : 0;
  return {
    text: best.chars.join(''),
    conf,
    charConf: best.charConf,
    alts: uniqueAlts,
  };
}

const CORE_EN_WORDS = new Set([
  'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i', 'it', 'for', 'not', 'on', 'with',
  'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her',
  'she', 'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their', 'what', 'so', 'up',
  'out', 'if', 'about', 'who', 'get', 'which', 'go', 'me', 'when', 'make', 'can', 'like', 'time',
  'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year', 'your', 'good', 'some', 'could',
  'them', 'see', 'other', 'than', 'then', 'now', 'look', 'only', 'come', 'its', 'over', 'think',
  'also', 'back', 'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even',
  'new', 'want', 'because', 'any', 'these', 'give', 'day', 'most', 'us', 'hello', 'teacher',
  'student', 'school', 'class', 'book', 'read', 'write', 'learn', 'english', 'lesson', 'test',
  'exam', 'question', 'answer', 'unit', 'page', 'table', 'figure', 'math', 'physics', 'chemistry',
  'acid', 'base', 'salt', 'water', 'solution', 'molecule', 'atom', 'electron', 'proton', 'neutron',
  'velocity', 'force', 'energy', 'mass', 'wave', 'frequency', 'period', 'sin', 'cos', 'tan', 'cot',
  'log', 'lim', 'max', 'min', 'cat', 'hat', 'hot', 'pen', 'are', 'is', 'was', 'were', 'been',
  'has', 'had', 'does', 'did', 'should', 'could', 'would', 'may', 'might', 'must', 'will', 'shall',
  'word', 'words', 'sentence', 'paragraph', 'text', 'image', 'file', 'model', 'true', 'false',
  'check', 'choose', 'correct', 'complete', 'following', 'below', 'above', 'between', 'under',
  'while', 'where', 'before', 'during', 'through', 'each', 'every', 'both', 'few', 'more', 'many',
  'much', 'such', 'own', 'same', 'different', 'important', 'example', 'number', 'line', 'point',
  'triangle', 'angle', 'circle', 'square', 'area', 'volume', 'function', 'graph', 'equation',
  'amplitude', 'wavelength', 'velocity', 'acceleration', 'momentum', 'harmonic', 'oscillation',
  'equilibrium', 'concentration', 'electrolyte', 'titration', 'reaction', 'catalyst', 'radian',
  'cosine', 'sine', 'tangent', 'cotangent', 'pyramid', 'tetrahedron', 'pentagon', 'derivative',
]);

const SCIENTIFIC_PROTECTED_RE = /^(?:[IVXLCDM]{1,6}|sin|cos|tan|cot|sec|csc|log|ln|lim|exp|mod|rad|deg|mol|atm|ppm|ppb|kPa|MPa|Hz|kHz|MHz|GHz|cm|mm|km|dm|kg|mg|pH|pOH|DNA|RNA|ATP|HCl|NaOH|KOH|NH3|HNO3|H2SO4|H3PO4|BaSO4|CaCO3|NaCl|CO2|H2O|SO2|NO2|N2|O2|H2|Cl2)$/i;

export type TokenLang = 'vi' | 'en' | 'other-latin' | 'mixed' | 'other';

const VI_SPECIFIC_CHAR_RE = /[ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/i;
const OTHER_LATIN_CHAR_RE = /[ñ¿¡ßäöüçœæøå]/i;

export function isProtectedToken(token: string): boolean {
  const clean = String(token || '').trim().replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
  if (!clean) return false;
  if (SCIENTIFIC_PROTECTED_RE.test(clean)) return true;
  // All-uppercase abbreviations >= 2 letters (SBD, THPT, KNTT, QPAN, CHXHCN)
  if (/^[A-ZĐ]{2,8}$/.test(clean)) return true;
  // Mixed letter+digit chemistry or unit formulas (Fe2O3, CH3COOH, SO4^2-, cm/s)
  if (/[A-Za-z]/.test(clean) && /\d/.test(clean)) return true;
  return false;
}

const CHEM_OCR_FIX_MAP: Record<string, string> = {
  h2s04: 'H2SO4',
  h2504: 'H2SO4',
  na2s04: 'Na2SO4',
  na2ss04: 'Na2SO4',
  na2504: 'Na2SO4',
  '2h20': '2H2O',
  h20: 'H2O',
  c02: 'CO2',
  s02: 'SO2',
  s03: 'SO3',
  n02: 'NO2',
  cac03: 'CaCO3',
  kmn04: 'KMnO4',
  fe203: 'Fe2O3',
  al203: 'Al2O3',
  h3p04: 'H3PO4',
  hn03: 'HNO3',
  bas04: 'BaSO4',
  cus04: 'CuSO4',
  na0h: 'NaOH',
  k0h: 'KOH',
  ca0h2: 'Ca(OH)2',
};

export function tryChemMathFix(token: string): string | null {
  const raw = String(token || '').trim();
  if (!raw || raw.length < 3 || raw.length > 16) return null;
  if (!/[A-Za-z]/.test(raw) || !/\d/.test(raw)) return null;
  const low = raw.toLowerCase();
  if (CHEM_OCR_FIX_MAP[low]) return CHEM_OCR_FIX_MAP[low];
  // Generalized stoichiometric prefix + formula (e.g. "2Na2Ss04" -> "2Na2SO4")
  const m = /^(\d{1,2})([a-z0-9]+)$/i.exec(low);
  if (m && CHEM_OCR_FIX_MAP[m[2]]) {
    return m[1] + CHEM_OCR_FIX_MAP[m[2]];
  }
  return null;
}

export function detectTokenLang(token: string, viDict?: Set<string>, enDict: Set<string> = CORE_EN_WORDS): TokenLang {
  const clean = token.normalize('NFC').replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
  if (!clean || !/[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/.test(clean)) return 'other';
  if (isProtectedToken(clean)) return 'other';
  if (VI_SPECIFIC_CHAR_RE.test(clean)) return 'vi';
  if (OTHER_LATIN_CHAR_RE.test(clean)) return 'other-latin';
  const low = clean.toLowerCase();
  if (enDict.has(low) && !(viDict && viDict.has(low) && low.length <= 3 && /^(an|em|ai|ba|ca|co|da|de|do|ha|he|ho|la|le|lo|ma|me|mi|mo|na|ne|no|ra|sa|so|ta|te|to|tu|va|ve|vi|vo|xe)$/.test(low))) {
    return 'en';
  }
  if (/^[A-Za-z]+$/.test(clean) && /(tion|sion|ment|ness|ing|ght|tch|phy|cks|sh|th|wh|ph|qu|chr)/i.test(clean)) {
    return 'en';
  }
  if (viDict && viDict.has(low)) return 'vi';
  return 'mixed';
}

export function validateLatex(latex: string): { valid: boolean; issues: string[] } {
  const issues: string[] = [];
  const src = String(latex || '').trim();
  if (!src) return { valid: false, issues: ['Công thức rỗng'] };

  let braceDepth = 0;
  for (let i = 0; i < src.length; i++) {
    if (src[i] === '\\' && (src[i + 1] === '{' || src[i + 1] === '}')) {
      i++;
      continue;
    }
    if (src[i] === '{') braceDepth++;
    else if (src[i] === '}') {
      braceDepth--;
      if (braceDepth < 0) {
        issues.push('Dư dấu đóng ngoặc nhọn `}`');
        break;
      }
    }
  }
  if (braceDepth > 0) issues.push('Thiếu ' + braceDepth + ' dấu đóng ngoặc nhọn `}`');

  const leftCount = (src.match(/\\left\b/g) || []).length;
  const rightCount = (src.match(/\\right\b/g) || []).length;
  if (leftCount !== rightCount) {
    issues.push(`Số \\left (${leftCount}) không khớp \\right (${rightCount})`);
  }

  const begins = Array.from(src.matchAll(/\\begin\{([^}]+)\}/g)).map((m) => m[1]);
  const ends = Array.from(src.matchAll(/\\end\{([^}]+)\}/g)).map((m) => m[1]);
  if (begins.length !== ends.length) {
    issues.push('Môi trường \\begin{...} và \\end{...} không cân đối');
  } else {
    for (let i = 0; i < begins.length; i++) {
      if (begins[i] !== ends[begins.length - 1 - i] && begins[i] !== ends[i]) {
        issues.push(`Môi trường lồng nhau không khớp (${begins[i]} vs ${ends[i]})`);
        break;
      }
    }
  }

  return { valid: issues.length === 0, issues };
}

/**
 * Repairs mild brace / \\left-\\right imbalances safely before rendering/exporting,
 * while keeping validateLatex() strict for validation checks.
 */
export function repairLatex(latex: string): string {
  let out = String(latex || '')
    .replace(/^```(?:latex|tex)?\s*|\s*```$/g, '')
    .replace(/^\$\$|\$\$$/g, '')
    .replace(/^\$|\$$/g, '')
    .trim();
  if (!out) return '';
  let depth = 0;
  for (let i = 0; i < out.length; i++) {
    if (out[i] === '\\' && (out[i + 1] === '{' || out[i + 1] === '}')) {
      i++;
      continue;
    }
    if (out[i] === '{') depth++;
    else if (out[i] === '}') depth = Math.max(0, depth - 1);
  }
  if (depth > 0 && depth <= 3) out += '}'.repeat(depth);
  const lefts = (out.match(/\\left\b/g) || []).length;
  const rights = (out.match(/\\right\b/g) || []).length;
  if (lefts > rights && lefts - rights <= 2) {
    out += ' \\right.'.repeat(lefts - rights);
  }
  return out.trim();
}

/**
 * Converts plain OCR text from an offline math/chemistry region into structured LaTeX.
 */
export function normalizeTextToLatex(raw: string): string {
  let s = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!s) return '';
  // Two-line stacked fraction heuristic (e.g. numerator \n denominator)
  const lines = s.split('\n').map((l) => l.trim()).filter(Boolean);
  if (lines.length === 2 && !/[{}]/.test(s) && lines[0].length <= 48 && lines[1].length <= 48 && !/^\w+\s*:/.test(lines[0])) {
    s = `\\frac{${lines[0]}}{${lines[1]}}`;
  } else {
    s = lines.join(' ');
  }
  s = s
    .replace(/<=>|⇌/g, ' \\rightleftharpoons ')
    .replace(/->|→/g, ' \\rightarrow ')
    .replace(/<=/g, ' \\le ')
    .replace(/>=/g, ' \\ge ')
    .replace(/!=/g, ' \\ne ')
    .replace(/π/g, '\\pi ')
    .replace(/α/g, '\\alpha ')
    .replace(/β/g, '\\beta ')
    .replace(/γ/g, '\\gamma ')
    .replace(/Δ/g, '\\Delta ')
    .replace(/ω/g, '\\omega ')
    .replace(/φ/g, '\\varphi ')
    .replace(/√\(([^)]+)\)/g, '\\sqrt{$1}')
    .replace(/√([A-Za-z0-9]+)/g, '\\sqrt{$1}')
    .replace(/\b(sin|cos|tan|cot|log|ln|lim)\b/g, '\\$1');
  // Chemical subscripts like H2SO4, Na2CO3, NH3, H2O (leave leading stoichiometric numbers intact)
  s = s.replace(/([A-Z][a-z]?|\))(\d+)/g, '$1_{$2}');
  return repairLatex(s.replace(/\s+/g, ' ').trim());
}

const SUB_MAP: Record<string, string> = {
  '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄',
  '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉',
  '+': '₊', '-': '₋', '=': '₌', '(': '₍', ')': '₎',
  a: 'ₐ', e: 'ₑ', h: 'ₕ', i: 'ᵢ', j: 'ⱼ', k: 'ₖ', l: 'ₗ', m: 'ₘ',
  n: 'ₙ', o: 'ₒ', p: 'ₚ', r: 'ᵣ', s: 'ₛ', t: 'ₜ', u: 'ᵤ', v: 'ᵥ', x: 'ₓ',
};

const SUP_MAP: Record<string, string> = {
  '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
  '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
  '+': '⁺', '-': '⁻', '=': '⁼', '(': '⁽', ')': '⁾',
  n: 'ⁿ', i: 'ⁱ',
};

function mapChars(s: string, map: Record<string, string>, fallbackPrefix: string): string {
  const chars = Array.from(s);
  if (chars.every((c) => map[c] != null)) {
    return chars.map((c) => map[c]).join('');
  }
  return fallbackPrefix + (chars.length > 1 ? `(${s})` : s);
}

/**
 * Converts common Math & Chemistry LaTeX into readable Unicode for Word / Nạp đề.
 */
export function latexToUnicode(latex: string): string {
  let out = String(latex || '').trim();
  out = out.replace(/^\$\$|\$\$$/g, '').replace(/^\$|\$$/g, '').trim();

  // Simple non-nested fractions: \frac{a}{b} -> a/b or (a)/(b)
  for (let pass = 0; pass < 3; pass++) {
    out = out.replace(/\\d?frac\{([^{}]+)\}\{([^{}]+)\}/g, (_m, num: string, den: string) => {
      const n = /[+\-\s]/.test(num.trim()) ? `(${num.trim()})` : num.trim();
      const d = /[+\-\s]/.test(den.trim()) ? `(${den.trim()})` : den.trim();
      return `${n}/${d}`;
    });
  }

  // \sqrt{x} -> √(x) or √x
  out = out.replace(/\\sqrt\{([^{}]+)\}/g, (_m, inner: string) =>
    inner.trim().length <= 2 ? `√${inner.trim()}` : `√(${inner.trim()})`
  );

  out = out.replace(/\\xrightarrow\{([^{}]*)\}/g, (_m, c: string) => (c ? `—(${c})→` : '→'));

  // Chemistry / Math arrows and symbols
  const replacements: Array<[RegExp, string]> = [
    [/\\rightleftharpoons\b/g, '⇌'],
    [/\\longrightarrow\b|\\rightarrow\b|\\to\b/g, '→'],
    [/\\leftarrow\b/g, '←'],
    [/\\Leftrightarrow\b/g, '⇔'],
    [/\\Rightarrow\b/g, '⇒'],
    [/\\Delta\b/g, 'Δ'],
    [/\\alpha\b/g, 'α'], [/\\beta\b/g, 'β'], [/\\gamma\b/g, 'γ'],
    [/\\theta\b/g, 'θ'], [/\\pi\b/g, 'π'], [/\\omega\b/g, 'ω'],
    [/\\lambda\b/g, 'λ'], [/\\mu\b/g, 'μ'], [/\\phi\b/g, 'φ'],
    [/\\infty\b/g, '∞'], [/\\pm\b/g, '±'], [/\\times\b/g, '×'],
    [/\\cdot\b/g, '·'], [/\\div\b/g, '÷'],
    [/\\le\b|\\leq\b/g, '≤'], [/\\ge\b|\\geq\b/g, '≥'],
    [/\\neq\b|\\ne\b/g, '≠'], [/\\approx\b/g, '≈'],
    [/\\in\b/g, '∈'], [/\\notin\b/g, '∉'], [/\\subset\b/g, '⊂'],
    [/\\cap\b/g, '∩'], [/\\cup\b/g, '∪'],
    [/\\sum\b/g, '∑'], [/\\int\b/g, '∫'], [/\\degree\b|\\circ\b/g, '°'],
    [/\\text\{([^{}]+)\}/g, '$1'],
    [/\\mathrm\{([^{}]+)\}/g, '$1'],
    [/\\left|\\right/g, ''],
  ];

  for (const [re, sym] of replacements) {
    out = out.replace(re, sym as string);
  }

  // Braced subscripts & superscripts: _{2}, ^{3+}
  out = out.replace(/_\{([^{}]+)\}/g, (_m, g1: string) => mapChars(g1, SUB_MAP, '_'));
  out = out.replace(/\^\{([^{}]+)\}/g, (_m, g1: string) => mapChars(g1, SUP_MAP, '^'));
  // Single-char subscripts & superscripts: _2, ^2
  out = out.replace(/_([0-9a-z])/g, (_m, c: string) => SUB_MAP[c] || '_' + c);
  out = out.replace(/\^([0-9+\-ni])/g, (_m, c: string) => SUP_MAP[c] || '^' + c);

  // Strip leftover formatting backslashes on trig/log functions
  out = out.replace(/\\(sin|cos|tan|cot|log|ln|lim)\b/g, '$1');
  return out.replace(/\s+/g, ' ').trim();
}

export function exportBlocksText(blocks: OutputBlock[]): string {
  return blocks
    .slice()
    .sort((a, b) => a.order - b.order)
    .map((b) => {
      if (b.type === 'formula') return b.unicode || latexToUnicode(b.latex || b.text || '');
      if (b.type === 'table') {
        if (b.cells && b.rows && b.cols) {
          const grid: string[][] = Array.from({ length: b.rows }, () => new Array(b.cols).fill(''));
          for (const c of b.cells) {
            if (grid[c.r] && c.c < b.cols) grid[c.r][c.c] = c.text;
          }
          return grid.map((r) => r.join(' | ')).join('\n');
        }
        return b.text || b.md || '';
      }
      if (b.type === 'figure') {
        const cap = b.text || (b.labels && b.labels.length ? `[Hình: ${b.labels.join(', ')}]` : '[Hình minh họa]');
        return cap;
      }
      return b.text || '';
    })
    .filter(Boolean)
    .join('\n\n')
    .trim();
}

export interface MarkdownExportOptions {
  imageMode?: 'ref' | 'inline' | 'none';
  title?: string;
}

const SUBTYPE_VI_LABELS: Record<string, string> = {
  'bar-chart': 'Biểu đồ cột',
  'hbar-chart': 'Biểu đồ cột ngang',
  'pie-chart': 'Biểu đồ tròn / tỉ lệ',
  'wave-diagram': 'Đồ thị sóng / Hàm tuần hoàn',
  'line-chart': 'Biểu đồ đường',
  'axis-plot': 'Đồ thị tọa độ / Biểu đồ',
  geometry: 'Hình hình học',
  diagram: 'Hình minh họa / Sơ đồ',
};

export function formatTableCellsMarkdown(
  cells: Array<{ r: number; c: number; rs?: number; cs?: number; text: string }>,
  rows: number,
  cols: number
): string {
  if (!rows || !cols) return '';
  const grid: string[][] = Array.from({ length: rows }, () => new Array(cols).fill(''));
  const spanNotes: string[] = [];
  for (const cell of cells) {
    const clean = String(cell.text == null ? '' : cell.text)
      .replace(/\r\n?/g, '\n')
      .replace(/\n+/g, '<br/>')
      .replace(/\|/g, '\\|')
      .trim();
    if (grid[cell.r] && cell.c < cols) {
      grid[cell.r][cell.c] = clean;
    }
    const rs = Math.max(1, cell.rs || 1);
    const cs = Math.max(1, cell.cs || 1);
    if (rs > 1 || cs > 1) {
      for (let dr = 0; dr < rs; dr++) {
        for (let dc = 0; dc < cs; dc++) {
          if ((dr || dc) && grid[cell.r + dr] && cell.c + dc < cols && !grid[cell.r + dr][cell.c + dc]) {
            grid[cell.r + dr][cell.c + dc] = dr === 0 ? '↳' : '″';
          }
        }
      }
      spanNotes.push(`"${clean || '?'}" (${rs}×${cs})`);
    }
  }
  const mdLines: string[] = [];
  mdLines.push(`| ${grid[0].join(' | ')} |`);
  mdLines.push(`| ${new Array(cols).fill('---').join(' | ')} |`);
  for (let r = 1; r < rows; r++) {
    mdLines.push(`| ${grid[r].join(' | ')} |`);
  }
  if (spanNotes.length) {
    mdLines.push('');
    mdLines.push(`*Ghi chú ô gộp: ${spanNotes.join(', ')}*`);
  }
  return mdLines.join('\n');
}

export function formatTextAsMarkdown(raw: string): string {
  const src = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!src) return '';
  const lines = src.split('\n');
  const out: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trimEnd();
    const tr = line.trim();
    if (!tr) {
      if (out.length && out[out.length - 1] !== '') out.push('');
      continue;
    }
    if (/^(?:#{1,6}\s|>\s|[-*+]\s|\d+\.\s|\$\$|\|)/.test(tr)) {
      out.push(tr);
      continue;
    }
    if (/^[•▪◦‣]\s*/.test(tr)) {
      out.push(`- ${tr.replace(/^[•▪◦‣]\s*/, '')}`);
      continue;
    }
    if (/^(CHƯƠNG|PHẦN|MỤC)\s+[IVXLCDM0-9]+\b/i.test(tr) && tr.length <= 90) {
      out.push(`## ${tr}`);
      continue;
    }
    if (/^(Bài|Câu|Ví dụ|Thí nghiệm)\s+\d+[\.:]/.test(tr) && tr.length <= 110) {
      out.push(`### ${tr}`);
      continue;
    }
    out.push(tr);
  }
  return out.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

export function exportBlocksMarkdown(blocks: OutputBlock[], opts?: MarkdownExportOptions): string {
  const imageMode = opts?.imageMode || 'ref';
  const sorted = blocks.slice().sort((a, b) => a.order - b.order);
  const imgRefs: Array<{ id: string; dataUri: string }> = [];
  const parts: string[] = [];

  if (opts?.title) {
    parts.push(`# ${opts.title.trim()}`);
  }

  for (const b of sorted) {
    if (b.type === 'formula') {
      const ltx = (b.latex || b.text || '').replace(/^\$\$|\$\$$/g, '').trim();
      if (ltx) parts.push(`$$${ltx}$$`);
      continue;
    }
    if (b.type === 'table') {
      let mdTable = (b.md || '').trim();
      if (!mdTable && Array.isArray(b.cells) && b.rows && b.cols) {
        mdTable = formatTableCellsMarkdown(b.cells, b.rows, b.cols);
      } else if (mdTable && Array.isArray(b.cells) && !mdTable.includes('Ghi chú ô gộp')) {
        const merged = b.cells.filter((c) => (c.rs || 1) > 1 || (c.cs || 1) > 1);
        if (merged.length) {
          const notes = merged.map((c) => `"${(c.text || '?').trim()}" (${c.rs || 1}×${c.cs || 1})`);
          mdTable += `\n\n*Ghi chú ô gộp: ${notes.join(', ')}*`;
        }
      }
      if (mdTable || b.text) parts.push(mdTable || b.text || '');
      continue;
    }
    if (b.type === 'figure') {
      const typeLabel =
        (b.subType && SUBTYPE_VI_LABELS[b.subType]) ||
        (b.figureType === 'chart'
          ? 'Đồ thị / Biểu đồ'
          : b.figureType === 'geometry'
            ? 'Hình hình học'
            : 'Hình minh họa');
      const alt = (b.labels && b.labels.length ? `${typeLabel}: ${b.labels.join(', ')}` : b.text || typeLabel).replace(
        /[\[\]]/g,
        ''
      );
      const figLines: string[] = [];
      const dim = b.box && b.box.w && b.box.h ? ` · ${Math.round(b.box.w)}×${Math.round(b.box.h)}px` : '';
      figLines.push(`> **[${typeLabel}${dim}]**`);
      if (b.img && imageMode !== 'none') {
        if (imageMode === 'inline') {
          figLines.push('');
          figLines.push(`![${alt}](${b.img})`);
        } else {
          const refId = `fig-${imgRefs.length + 1}`;
          imgRefs.push({ id: refId, dataUri: b.img });
          figLines.push('');
          figLines.push(`![${alt}][${refId}]`);
        }
      }
      if (Array.isArray(b.chartSeries) && b.chartSeries.length > 0) {
        figLines.push('');
        const hasVal = b.chartSeries.some((pt) => pt.value != null && pt.value !== '');
        const hasPct = b.chartSeries.some((pt) => pt.pct != null);
        const colHeader = hasVal && hasPct ? '| Mục / Trục | Giá trị | Tỉ lệ (%) |' : hasPct ? '| Mục / Thành phần | Tỉ lệ (%) |' : '| Mục / Trục | Giá trị đo |';
        const colSep = hasVal && hasPct ? '| --- | --- | --- |' : '| --- | --- |';
        figLines.push(colHeader);
        figLines.push(colSep);
        for (const pt of b.chartSeries) {
          const lbl = String(pt.label || '—').replace(/\|/g, '\\|');
          const val = pt.value != null && pt.value !== '' ? String(pt.value).replace(/\|/g, '\\|') : '—';
          const pct = pt.pct != null ? `${pt.pct}%` : '—';
          if (hasVal && hasPct) figLines.push(`| ${lbl} | ${val} | ${pct} |`);
          else if (hasPct) figLines.push(`| ${lbl} | ${pct} |`);
          else figLines.push(`| ${lbl} | ${val} |`);
        }
      } else if (b.labels && b.labels.length > 0) {
        figLines.push('');
        figLines.push(`- Nhãn / Đỉnh đọc được: \`${b.labels.join('`, `')}\``);
      }
      if (b.summaryMd) {
        figLines.push('');
        figLines.push(b.summaryMd.trim());
      } else if (b.text && !b.text.startsWith('[')) {
        figLines.push('');
        figLines.push(`*${b.text.trim()}*`);
      }
      parts.push(figLines.join('\n'));
      continue;
    }
    if (b.type === 'header') {
      if (b.text) parts.push(`> ${b.text.trim()}`);
      continue;
    }
    if (b.type === 'footer') {
      if (b.text) parts.push(`*${b.text.trim()}*`);
      continue;
    }
    const formattedText = formatTextAsMarkdown(b.text || '');
    if (formattedText) parts.push(formattedText);
  }

  if (imgRefs.length > 0) {
    parts.push(imgRefs.map((r) => `[${r.id}]: ${r.dataUri}`).join('\n'));
  }

  return parts.filter(Boolean).join('\n\n').trim();
}

export function exportMarkdownDocument(
  input: OutputBlock[] | { blocks?: OutputBlock[]; text?: string; md?: string; title?: string },
  opts?: MarkdownExportOptions
): string {
  if (Array.isArray(input)) return exportBlocksMarkdown(input, opts);
  if (input && Array.isArray(input.blocks) && input.blocks.length > 0) {
    return exportBlocksMarkdown(input.blocks, { ...opts, title: opts?.title || input.title });
  }
  const body = formatTextAsMarkdown((input && (input.md || input.text)) || '');
  if (opts?.title && body) return `# ${opts.title.trim()}\n\n${body}`;
  return body;
}

export function exportTableCsv(cells: Array<{ r: number; c: number; text: string }>, rows: number, cols: number): string {
  const grid: string[][] = Array.from({ length: rows }, () => new Array(cols).fill(''));
  for (const cell of cells) {
    if (grid[cell.r] && cell.c < cols) {
      grid[cell.r][cell.c] = cell.text || '';
    }
  }
  const esc = (v: string) => {
    const s = String(v == null ? '' : v);
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return grid.map((row) => row.map(esc).join(',')).join('\n');
}

export interface DistilledLM {
  syllables: Set<string>;
  bigrams: Set<string>;
  trigrams: Set<string>;
  enLex: Set<string>;
  confusionMap: Map<string, Array<{ to: string; cost: number }>>;
}

const DEFAULT_CONFUSION_PAIRS: Array<[string, string, number]> = [
  ['h', 'l', 0.34], ['l', 'h', 0.34],
  ['m', 'n', 0.36], ['n', 'm', 0.36],
  ['i', 'l', 0.38], ['l', 'i', 0.38],
  ['t', 'l', 0.42], ['l', 't', 0.42],
  ['v', 'y', 0.42], ['y', 'v', 0.42],
  ['u', 'n', 0.40], ['n', 'u', 0.40],
  ['d', 'đ', 0.30], ['đ', 'd', 0.30],
  ['o', 'q', 0.45], ['q', 'o', 0.45],
  ['g', 'q', 0.42], ['q', 'g', 0.42],
  ['c', 'e', 0.44], ['e', 'c', 0.44],
  ['r', 't', 0.44], ['t', 'r', 0.44],
  ['ư', 'ơ', 0.32], ['ơ', 'ư', 0.32],
  ['ứ', 'ớ', 0.28], ['ớ', 'ứ', 0.28],
  ['ở', 'ổ', 0.28], ['ổ', 'ở', 0.28],
  ['ờ', 'ồ', 0.28], ['ồ', 'ờ', 0.28],
  ['ớ', 'ố', 0.28], ['ố', 'ớ', 0.28],
  ['ợ', 'ộ', 0.28], ['ộ', 'ợ', 0.28],
  ['ă', 'â', 0.30], ['â', 'ă', 0.30],
  ['ắ', 'ấ', 0.28], ['ấ', 'ắ', 0.28],
  ['ằ', 'ầ', 0.28], ['ầ', 'ằ', 0.28],
  ['ẳ', 'ẩ', 0.28], ['ẩ', 'ẳ', 0.28],
  ['u', 'ư', 0.35], ['ư', 'u', 0.35],
  ['o', 'ơ', 0.35], ['ơ', 'o', 0.35],
  ['o', 'ô', 0.35], ['ô', 'o', 0.35],
  ['a', 'ă', 0.35], ['ă', 'a', 0.35],
  ['a', 'â', 0.35], ['â', 'a', 0.35],
  ['e', 'ê', 0.35], ['ê', 'e', 0.35],
];

export function parseDistilledLM(
  rawJson: {
    extraSyllables?: string[];
    bigrams?: string | string[];
    trigrams?: string | string[];
    enLex?: string[];
    confusionPairs?: Array<[string, string, number]>;
  },
  baseSyllables?: Set<string>
): DistilledLM {
  const syllables = new Set<string>(baseSyllables || []);
  for (const s of rawJson.extraSyllables || []) {
    const clean = String(s || '').normalize('NFC').trim().toLowerCase();
    if (clean) syllables.add(clean);
  }
  const bigramsRaw = Array.isArray(rawJson.bigrams)
    ? rawJson.bigrams
    : String(rawJson.bigrams || '').split(/\r?\n/);
  const bigrams = new Set<string>();
  for (const b of bigramsRaw) {
    const clean = b.normalize('NFC').trim().toLowerCase();
    if (clean) bigrams.add(clean);
  }
  const trigramsRaw = Array.isArray(rawJson.trigrams)
    ? rawJson.trigrams
    : String(rawJson.trigrams || '').split(/\r?\n/);
  const trigrams = new Set<string>();
  for (const t of trigramsRaw) {
    const clean = t.normalize('NFC').trim().toLowerCase();
    if (clean) trigrams.add(clean);
  }
  const enLex = new Set<string>(CORE_EN_WORDS);
  for (const e of rawJson.enLex || []) {
    const clean = String(e || '').trim().toLowerCase();
    if (clean) enLex.add(clean);
  }
  const confusionMap = new Map<string, Array<{ to: string; cost: number }>>();
  const pairs = rawJson.confusionPairs && rawJson.confusionPairs.length ? rawJson.confusionPairs : DEFAULT_CONFUSION_PAIRS;
  for (const [from, to, cost] of pairs) {
    const arr = confusionMap.get(from) || [];
    arr.push({ to, cost });
    confusionMap.set(from, arr);
  }
  return { syllables, bigrams, trigrams, enLex, confusionMap };
}

function stripPunct(tok: string): { lead: string; core: string; trail: string } | null {
  const m = /^([("'“‘\[{<]*)(.+?)([.,;:!?)"'”’\]}>…]*)$/.exec(tok);
  if (!m) return null;
  return { lead: m[1], core: m[2], trail: m[3] };
}

export function countDistilledPhraseMatches(text: string, lm: DistilledLM): number {
  const words = normText(text)
    .toLowerCase()
    .split(/\s+/)
    .map((w) => w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, ''));
  const seenBg = new Set<string>();
  const seenTg = new Set<string>();
  let hits = 0;
  for (let i = 0; i < words.length; i++) {
    if (!words[i]) continue;
    if (i + 1 < words.length && words[i + 1]) {
      const bg = `${words[i]} ${words[i + 1]}`;
      if (!seenBg.has(bg) && lm.bigrams.has(bg)) {
        seenBg.add(bg);
        hits += 1;
      }
    }
    if (i + 2 < words.length && words[i + 1] && words[i + 2]) {
      const tg = `${words[i]} ${words[i + 1]} ${words[i + 2]}`;
      if (!seenTg.has(tg) && lm.trigrams.has(tg)) {
        seenTg.add(tg);
        hits += 1.5;
      }
    }
  }
  return hits;
}

export function rescoreAltsWithDistilledLM(
  alts: DecoderAlt[],
  lm: DistilledLM,
  opts?: { lenPen?: number; lmWeight?: number }
): DecoderAlt[] {
  if (!alts.length) return [];
  const lenPen = opts?.lenPen ?? 0.72;
  const lmWeight = opts?.lmWeight ?? 0.045;
  return alts
    .map((a) => {
      const len = Math.max(1, Array.from(a.text).length);
      const base = a.score / Math.pow(len, lenPen);
      const hits = countDistilledPhraseMatches(a.text, lm);
      const rescored = base + lmWeight * hits;
      return { ...a, _rescored: rescored };
    })
    .sort((a, b) => b._rescored - a._rescored)
    .map(({ _rescored: _, ...rest }) => rest);
}

const VI_SHAPES_NFD = ['\u0302', '\u0306', '\u031B'];
const VI_TONES_NFD = ['\u0300', '\u0301', '\u0303', '\u0309', '\u0323'];

export function generateConfusionNeighbors(
  lowNfc: string,
  lm: DistilledLM
): Array<{ word: string; cost: number }> {
  const out = new Map<string, number>();
  const add = (raw: string, cost: number) => {
    const norm = raw.normalize('NFC').toLowerCase();
    if (norm === lowNfc || !lm.syllables.has(norm)) return;
    const prev = out.get(norm);
    if (prev == null || cost < prev) out.set(norm, cost);
  };

  // 1) NFC direct character confusion replacements (h<->l, m<->n, ư<->ơ, ớ<->ứ, etc.)
  const nfcChars = Array.from(lowNfc);
  for (let i = 0; i < nfcChars.length; i++) {
    const reps = lm.confusionMap.get(nfcChars[i]);
    if (!reps) continue;
    for (const r of reps) {
      const copy = nfcChars.slice();
      copy[i] = r.to;
      add(copy.join(''), r.cost);
    }
  }

  // 2) NFD shape/tone swaps & base vowel confusion (a->â in cản->cẩn, o->u in vớt->vứt)
  const nfd = Array.from(lowNfc.normalize('NFD'));
  for (let i = 0; i < nfd.length; i++) {
    const ch = nfd[i];
    const reps = lm.confusionMap.get(ch);
    if (reps) {
      for (const r of reps) {
        const copy = nfd.slice();
        copy[i] = r.to;
        add(copy.join(''), r.cost);
      }
    }
    if (ch === 'o' || ch === 'u' || ch === 'a' || ch === 'e') {
      const opp = ch === 'o' ? 'u' : ch === 'u' ? 'o' : null;
      if (opp) {
        const copy = nfd.slice();
        copy[i] = opp;
        add(copy.join(''), 0.34);
      }
      for (const sh of VI_SHAPES_NFD) {
        const copy = nfd.slice();
        copy.splice(i + 1, 0, sh);
        add(copy.join(''), 0.34);
      }
    }
    if (VI_SHAPES_NFD.includes(ch)) {
      const rm = nfd.slice();
      rm.splice(i, 1);
      add(rm.join(''), 0.34);
      for (const sh of VI_SHAPES_NFD) {
        if (sh !== ch) {
          const sw = nfd.slice();
          sw[i] = sh;
          add(sw.join(''), 0.28);
        }
      }
    }
    if (VI_TONES_NFD.includes(ch)) {
      const rm = nfd.slice();
      rm.splice(i, 1);
      add(rm.join(''), 0.32);
      for (const tn of VI_TONES_NFD) {
        if (tn !== ch) {
          const sw = nfd.slice();
          sw[i] = tn;
          add(sw.join(''), 0.28);
        }
      }
    }
  }

  return Array.from(out.entries())
    .map(([word, cost]) => ({ word, cost }))
    .sort((a, b) => a.cost - b.cost);
}

export function contextualCorrectLine(
  lineStr: string,
  lm: DistilledLM,
  opts?: { conf?: number; altTokens?: Set<string> }
): { text: string; changes: Array<{ from: string; to: string; reason: string }> } {
  const parts = lineStr.normalize('NFC').split(/(\s+)/);
  const metaList = parts.map((p) => {
    if (!p || /^\s+$/.test(p)) return null;
    return stripPunct(p);
  });
  const altTokens = opts?.altTokens;
  const conf = opts?.conf ?? 0.7;
  const veryHighConf = conf >= 0.94;
  const changes: Array<{ from: string; to: string; reason: string }> = [];

  for (let pi = 0; pi < parts.length; pi++) {
    const info = metaList[pi];
    if (!info) continue;
    const { lead, core, trail } = info;
    if (core.length < 2 || /[^A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/.test(core)) continue;
    if (isProtectedToken(core)) continue;
    const low = core.toLowerCase();
    const isAsciiEn = /^[A-Za-z]+$/.test(core) && lm.enLex.has(low);
    if (isAsciiEn) continue;

    // Respect hard punctuation boundaries when reading neighbors
    const prevInfo = pi >= 2 ? metaList[pi - 2] : null;
    const prevW = prevInfo && !/[.,;:!?]$/.test(prevInfo.trail) ? prevInfo.core.toLowerCase() : '';
    const nextInfo = !/[.,;:!?]/.test(trail) && pi + 2 < metaList.length ? metaList[pi + 2] : null;
    const nextW = nextInfo ? nextInfo.core.toLowerCase() : '';

    const inDict = lm.syllables.has(low);
    const currLeft = prevW && lm.bigrams.has(`${prevW} ${low}`) ? 1 : 0;
    const currRight = nextW && lm.bigrams.has(`${low} ${nextW}`) ? 1 : 0;
    const currBg = currLeft + currRight;

    // For valid dictionary words that already match a phrase bigram or appear at very high confidence, skip
    if (inDict && (currBg > 0 || veryHighConf)) continue;

    const cands = generateConfusionNeighbors(low, lm);
    let bestWord: string | null = null;
    let bestGain = -Infinity;
    let bestReason = 'lm-confusion';

    for (const c of cands) {
      if (c.cost > 0.45 && !(altTokens && altTokens.has(c.word))) continue;
      const bgL = prevW && lm.bigrams.has(`${prevW} ${c.word}`) ? 1 : 0;
      const bgR = nextW && lm.bigrams.has(`${c.word} ${nextW}`) ? 1 : 0;
      const candBg = bgL + bgR;
      const inAlts = altTokens && altTokens.has(c.word) ? 1 : 0;

      if (inDict) {
        // In-vocab contextual fix ONLY when candidate unlocks real bigram context (or beam n-best alt)
        if (candBg <= currBg) continue;
        const score = candBg * 1.0 + inAlts * 0.45 - c.cost;
        if (score > 0.45 && score > bestGain) {
          bestGain = score;
          bestWord = c.word;
          bestReason = inAlts ? 'nbest-bigram' : 'distilled-bigram';
        }
      } else {
        const score = candBg * 1.0 + inAlts * 0.45 - c.cost * 0.8;
        if (score > bestGain) {
          bestGain = score;
          bestWord = c.word;
          bestReason = candBg > 0 ? 'distilled-oov' : 'dict-confusion';
        }
      }
    }

    if (bestWord && bestWord !== low) {
      let cased = bestWord;
      if (core === core.toUpperCase() && core !== core.toLowerCase()) cased = bestWord.toUpperCase();
      else if (core[0] === core[0].toUpperCase() && core.slice(1) === core.slice(1).toLowerCase()) {
        cased = bestWord[0].toUpperCase() + bestWord.slice(1);
      }
      parts[pi] = lead + cased + trail;
      if (metaList[pi]) metaList[pi] = { lead, core: cased, trail };
      changes.push({ from: core, to: cased, reason: bestReason });
    }
  }

  return { text: parts.join(''), changes };
}

export interface EngineLineCandidate {
  text: string;
  conf: number;
  box?: RegionBox | null;
  charConf?: number[];
  alts?: DecoderAlt[];
  via?: string;
  cropUrl?: string | null;
  lang?: string;
  pageIndex?: number;
}

function normConf01(c: unknown): number {
  const n = Number(c);
  if (!Number.isFinite(n)) return 0.7;
  return n > 1 ? Math.max(0, Math.min(1, n / 100)) : Math.max(0, Math.min(1, n));
}

export function scoreOcrLineWithDistilledLM(
  lineStr: string,
  conf: number,
  lm: DistilledLM
): number {
  const norm = normText(lineStr);
  if (!norm) return -999;

  const toks = norm.split(/\s+/);
  let viDiacritic = 0;
  let viPlain = 0;
  let enWords = 0;
  let sciOrNum = 0;
  let oov = 0;
  let junk = 0;
  let chemErr = 0;

  const seenCores = new Set<string>();

  for (const tok of toks) {
    if (tok === '[?]') {
      junk += 2;
      continue;
    }
    const info = stripPunct(tok);
    if (!info || !info.core) {
      if (/[|~^_`\\{}\[\]]/.test(tok)) junk++;
      continue;
    }
    const core = info.core;
    const low = core.toLowerCase();

    if (/[|~^_`\\]/.test(core)) {
      junk++;
      continue;
    }

    const chemFixed = tryChemMathFix(core);
    if (chemFixed && chemFixed !== core) {
      chemErr++;
    }

    if (/^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(core)) {
      if (!seenCores.has(low)) {
        seenCores.add(low);
        sciOrNum++;
      }
      continue;
    }

    if (isProtectedToken(core)) {
      if (!seenCores.has(low)) {
        seenCores.add(low);
        sciOrNum++;
      }
      continue;
    }

    if (core.length === 1) {
      if (!/[0-9aAiIyYoOàáảãạơớờởỡợưứừửữựÀÁẢÃẠ]/i.test(core)) junk++;
      else if (!seenCores.has(low)) {
        seenCores.add(low);
        viPlain += 0.3;
      }
      continue;
    }

    const isAlpha = /^[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+$/.test(core);
    if (!isAlpha) {
      if (/[A-Za-zÀ-ỹ]/.test(core) && /\d/.test(core)) {
        if (!seenCores.has(low)) {
          seenCores.add(low);
          sciOrNum++;
        }
      } else junk += 0.8;
      continue;
    }

    const isDup = seenCores.has(low);
    seenCores.add(low);
    if (VI_SPECIFIC_CHAR_RE.test(core)) {
      if (lm.syllables.has(low)) {
        if (!isDup) viDiacritic++;
      } else oov++;
    } else if (lm.enLex.has(low)) {
      if (!isDup) enWords++;
    } else if (lm.syllables.has(low)) {
      if (!isDup) viPlain++;
    } else {
      oov++;
    }
  }

  const stutters = countLineStutters(norm);
  const phraseHits = countDistilledPhraseMatches(norm, lm);
  const c01 = normConf01(conf);
  return (
    viDiacritic * 2.2 +
    viPlain * 0.9 +
    enWords * 1.6 +
    sciOrNum * 1.6 +
    phraseHits * 2.6 +
    (c01 - 0.55) * 4.2 -
    oov * 2.2 -
    chemErr * 1.8 -
    junk * 2.5 -
    stutters * 3.8
  );
}

export function countLineStutters(normLine: string): number {
  const words = normText(normLine)
    .toLowerCase()
    .split(/\s+/)
    .map((w) => w.replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, ''))
    .filter(Boolean);
  if (words.length < 2) return 0;
  let stutters = 0;
  // 1) Immediate repeated tokens or 2-gram / 3-gram stutters ("tâm ... tâm ...", "giá trị ... giá trị")
  for (let i = 1; i < words.length; i++) {
    if (words[i].length >= 2 && words[i] === words[i - 1] && !/^\d+$/.test(words[i])) {
      stutters += 1;
    }
  }
  const seenBigrams = new Map<string, number>();
  for (let i = 0; i + 1 < words.length; i++) {
    const bg = `${words[i]} ${words[i + 1]}`;
    const prevIdx = seenBigrams.get(bg);
    if (prevIdx != null && i - prevIdx <= 4 && !/^\d/.test(words[i])) {
      stutters += 1.2;
    }
    seenBigrams.set(bg, i);
  }
  // 2) Detached prefix-fragment stutter inside short line ("tâm cáp tâm trương", "khi tinh trên khi tim")
  if (words.length <= 12) {
    const seenIdx = new Map<string, number>();
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (w.length < 3 || /^\d+$/.test(w)) continue;
      const p = seenIdx.get(w);
      if (p != null && i - p >= 2 && i - p <= 4) {
        stutters += 0.85;
      }
      seenIdx.set(w, i);
    }
  }
  return stutters;
}

function foldStitchTok(s: string): string {
  return stripViDiacritics(String(s || '').toLowerCase()).replace(/^[("'“‘\[{<]+|[.,;:!?)"'”’\]}>…]+$/g, '');
}

function isOneEdit(a: string, b: string): boolean {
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
  if (a.length >= 2 && b.length >= 2 && isOneEdit(a, b)) return true;
  return false;
}

export function stitchGroupTexts(chunks: string[]): string {
  const clean = chunks.map((c) => normText(c)).filter(Boolean);
  if (!clean.length) return '';
  let acc = clean[0];
  for (let i = 1; i < clean.length; i++) {
    const nxt = clean[i];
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

    // 2) Stem/prefix match when seam breaks a geometry identifier (e.g. "ABC" vs "ABC.A'B'C'", "S.AB" + noise + "S.ABCD")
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
      acc = keptHead.concat(nw.slice(skipNxt + ow)).join(' ');
    } else {
      const tailChars = acc.slice(-14).toLowerCase();
      let oc = 0;
      for (let k = Math.min(tailChars.length, nxt.length); k >= 3; k--) {
        if (tailChars.endsWith(nxt.slice(0, k).toLowerCase())) {
          oc = k;
          break;
        }
      }
      acc = oc > 0 ? acc + nxt.slice(oc) : acc + ' ' + nxt;
    }
  }
  return normText(acc);
}

const MATH_OP_RE = /(?:\/\/|<=|>=|!=|[<>≤≥≠±=×÷∈∉⊂⊃∪∩∠⊥∥°πΔ])/;

function hasCleanMathOrGeomSyntax(tok: string): boolean {
  if (MATH_OP_RE.test(tok)) return true;
  if (/^[A-Z](?:\.[A-Z'0-9]{2,8}|[A-Z'0-9]{1,7})$/.test(tok)) return true;
  return false;
}

function looksCorruptedMathCollapse(tok: string, altTok: string): boolean {
  if (/^[A-Z]{2}[IL|\/\\][A-Z]{2}$/.test(tok) && MATH_OP_RE.test(altTok)) return true;
  if (/^[A-Z]{4,8}$/.test(tok) && /[<>≤≥≠=]|\/\//.test(altTok)) return true;
  return false;
}

function pickAlignedTokenPair(
  tokA: string,
  tokB: string,
  prevW: string,
  nextWA: string,
  nextWB: string,
  confA: number,
  confB: number,
  lm: DistilledLM
): string {
  if (tokA === tokB) return tokA;
  const pa = stripPunct(tokA);
  const pb = stripPunct(tokB);
  if (!pa || !pb) {
    if (MATH_OP_RE.test(tokA) && !MATH_OP_RE.test(tokB)) return tokA;
    if (MATH_OP_RE.test(tokB) && !MATH_OP_RE.test(tokA)) return tokB;
    return confA >= confB ? tokA : tokB;
  }

  const coreA = tryChemMathFix(pa.core) || pa.core;
  const coreB = tryChemMathFix(pb.core) || pb.core;
  const lowA = coreA.toLowerCase();
  const lowB = coreB.toLowerCase();
  const outA = pa.lead + coreA + pa.trail;
  const outB = pb.lead + coreB + pb.trail;

  if (looksCorruptedMathCollapse(coreB, tokA) || (hasCleanMathOrGeomSyntax(tokA) && !hasCleanMathOrGeomSyntax(tokB) && !lm.syllables.has(lowB))) {
    return outA;
  }
  if (looksCorruptedMathCollapse(coreA, tokB) || (hasCleanMathOrGeomSyntax(tokB) && !hasCleanMathOrGeomSyntax(tokA) && !lm.syllables.has(lowA))) {
    return outB;
  }

  const sciA = isProtectedToken(coreA) || /^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(coreA);
  const sciB = isProtectedToken(coreB) || /^[-+]?\d+(?:[.,:/-]\d+)*%?$/.test(coreB);
  if (sciA && !sciB) return outA;
  if (sciB && !sciA) return outB;

  const enA = /^[A-Za-z]+$/.test(coreA) && lm.enLex.has(lowA);
  const enB = /^[A-Za-z]+$/.test(coreB) && lm.enLex.has(lowB);
  if (enA && !enB) return outA;
  if (enB && !enA) return outB;

  const baseSame = stripViDiacritics(lowA) === stripViDiacritics(lowB);
  const viDiaA = VI_SPECIFIC_CHAR_RE.test(coreA) && lm.syllables.has(lowA);
  const viDiaB = VI_SPECIFIC_CHAR_RE.test(coreB) && lm.syllables.has(lowB);
  if (baseSame) {
    if (viDiaB && !viDiaA && !enA) return outB;
    if (viDiaA && !viDiaB && !enB) return outA;
  }

  let sA = (confA - 0.5) * 1.2;
  let sB = (confB - 0.5) * 1.2;
  if (lm.syllables.has(lowA) || enA || sciA) sA += 1.5;
  else sA -= 1.2;
  if (lm.syllables.has(lowB) || enB || sciB) sB += 1.5;
  else sB -= 1.2;
  if (viDiaA) sA += 0.35;
  if (viDiaB) sB += 0.35;

  if (prevW && lm.bigrams.has(`${prevW} ${lowA}`)) sA += 1.8;
  if (prevW && lm.bigrams.has(`${prevW} ${lowB}`)) sB += 1.8;
  if (nextWA && lm.bigrams.has(`${lowA} ${nextWA}`)) sA += 1.4;
  if (nextWB && lm.bigrams.has(`${lowB} ${nextWB}`)) sB += 1.4;

  return sB > sA + 0.05 ? outB : outA;
}

export function fuseTwoAlignedLines(
  candA: EngineLineCandidate,
  candB: EngineLineCandidate,
  lm: DistilledLM
): { text: string; conf: number; via: string; fusedByTokens: boolean } {
  const txtA = normText(candA.text);
  const txtB = normText(candB.text);
  const confA = normConf01(candA.conf);
  const confB = normConf01(candB.conf);

  if (!txtA && !txtB) return { text: '', conf: 0, via: 'empty', fusedByTokens: false };
  if (!txtA) {
    const fixB = contextualCorrectLine(txtB, lm, { conf: confB });
    return { text: fixB.text, conf: confB, via: candB.via || 'distilled', fusedByTokens: false };
  }
  if (!txtB) {
    const fixA = contextualCorrectLine(txtA, lm, { conf: confA });
    return { text: fixA.text, conf: confA, via: candA.via || 'v3', fusedByTokens: false };
  }

  const scoreA = scoreOcrLineWithDistilledLM(txtA, confA, lm);
  const scoreB = scoreOcrLineWithDistilledLM(txtB, confB, lm);
  const wordsA = txtA.split(/\s+/);
  const wordsB = txtB.split(/\s+/);
  const stutA = countLineStutters(txtA);
  const stutB = countLineStutters(txtB);
  const exA = wordsA.length >= 3 && wordsB.length >= 3 ? Math.max(0, wordsA.length - wordsB.length - 1) : 0;
  const exB = wordsA.length >= 3 && wordsB.length >= 3 ? Math.max(0, wordsB.length - wordsA.length - 1) : 0;
  const yrsA = txtA.match(/\b19[6-9]\d\b/g) || [];
  const yrsB = txtB.match(/\b19[6-9]\d\b/g) || [];
  const phYrA = yrsA.filter((y) => !txtB.includes(y)).length;
  const phYrB = yrsB.filter((y) => !txtA.includes(y)).length;
  const adjScoreA = scoreA - exA * 1.9 - phYrA * 6.5 - (stutA > 0 ? 4.5 * stutA : 0);
  const adjScoreB = scoreB - exB * 1.9 - phYrB * 6.5 - (stutB > 0 ? 4.5 * stutB : 0);

  let bestText = adjScoreB > adjScoreA ? txtB : txtA;
  let bestConf = adjScoreB > adjScoreA ? confB : confA;
  let bestVia = adjScoreB > adjScoreA ? (candB.via || 'distilled') : (candA.via || 'v3');
  let bestScore = Math.max(adjScoreA, adjScoreB);
  let fusedByTokens = false;

  const baseSim = cer(stripViDiacritics(txtA.toLowerCase()), stripViDiacritics(txtB.toLowerCase()));

  if (wordsA.length === wordsB.length && wordsA.length >= 2 && baseSim <= 0.42) {
    const merged: string[] = [];
    for (let i = 0; i < wordsA.length; i++) {
      const prevInfo = i > 0 ? stripPunct(merged[i - 1]) : null;
      const prevW = prevInfo && !/[.,;:!?]$/.test(prevInfo.trail) ? prevInfo.core.toLowerCase() : '';
      const nextAInfo = i + 1 < wordsA.length ? stripPunct(wordsA[i + 1]) : null;
      const nextBInfo = i + 1 < wordsB.length ? stripPunct(wordsB[i + 1]) : null;
      const picked = pickAlignedTokenPair(
        wordsA[i],
        wordsB[i],
        prevW,
        nextAInfo ? nextAInfo.core.toLowerCase() : '',
        nextBInfo ? nextBInfo.core.toLowerCase() : '',
        confA,
        confB,
        lm
      );
      merged.push(picked);
    }
    const mergedStr = normText(merged.join(' '));
    const mergedScore = scoreOcrLineWithDistilledLM(mergedStr, Math.max(confA, confB), lm);
    if (mergedStr && mergedScore >= bestScore - 0.05) {
      bestText = mergedStr;
      bestConf = Math.min(0.99, Math.max(confA, confB) + (mergedStr !== txtA && mergedStr !== txtB ? 0.03 : 0));
      bestVia = 'combined-token';
      bestScore = mergedScore;
      fusedByTokens = true;
    }
  }

  const altTokens = new Set<string>();
  for (const src of [txtA, txtB]) {
    for (const w of src.toLowerCase().split(/\s+/)) {
      const p = stripPunct(w);
      if (p && p.core) altTokens.add(p.core);
    }
  }
  for (const a of (candA.alts || []).concat(candB.alts || [])) {
    for (const w of String(a.text || '').toLowerCase().split(/\s+/)) {
      const p = stripPunct(w);
      if (p && p.core) altTokens.add(p.core);
    }
  }

  const repaired = contextualCorrectLine(bestText, lm, { conf: bestConf, altTokens });
  return {
    text: repaired.text || bestText,
    conf: bestConf,
    via: bestVia,
    fusedByTokens,
  };
}

function hasValidBox(b?: RegionBox | null): b is RegionBox {
  return Boolean(b && b.w > 0 && b.h > 0);
}

function boxesLineMatch(a: EngineLineCandidate, b: EngineLineCandidate): boolean {
  if (hasValidBox(a.box) && hasValidBox(b.box)) {
    const ba = a.box;
    const bb = b.box;
    const yOv = Math.min(ba.y + ba.h, bb.y + bb.h) - Math.max(ba.y, bb.y);
    const minH = Math.max(1, Math.min(ba.h, bb.h));
    const cyDiff = Math.abs(ba.y + ba.h / 2 - (bb.y + bb.h / 2));
    if (yOv < minH * 0.25 && cyDiff > Math.max(10, minH * 0.72)) return false;
    const xOv = Math.min(ba.x + ba.w, bb.x + bb.w) - Math.max(ba.x, bb.x);
    return xOv > -4;
  }
  const wa = new Set(normText(stripViDiacritics(a.text.toLowerCase())).split(/\s+/).filter(Boolean));
  const wb = new Set(normText(stripViDiacritics(b.text.toLowerCase())).split(/\s+/).filter(Boolean));
  if (!wa.size || !wb.size) return false;
  let common = 0;
  for (const w of wa) if (wb.has(w)) common++;
  return common / Math.max(wa.size, wb.size) >= 0.4;
}

function overlapsExistingLine(cand: EngineLineCandidate, emitted: EngineLineCandidate[]): boolean {
  if (!hasValidBox(cand.box)) return false;
  const cb = cand.box;
  for (const e of emitted) {
    if (!hasValidBox(e.box)) continue;
    const eb = e.box;
    const yOv = Math.min(cb.y + cb.h, eb.y + eb.h) - Math.max(cb.y, eb.y);
    const xOv = Math.min(cb.x + cb.w, eb.x + eb.w) - Math.max(cb.x, eb.x);
    if (yOv <= 0 || xOv <= 0) continue;
    const minH = Math.max(1, Math.min(cb.h, eb.h));
    const minW = Math.max(1, Math.min(cb.w, eb.w));
    if (yOv >= minH * 0.45 && xOv >= minW * 0.45) return true;
  }
  return false;
}

export function mergeGroupLines(group: EngineLineCandidate[], defaultVia: string): EngineLineCandidate {
  const sortedRaw = group.slice().sort((a, b) => (a.box?.x || 0) - (b.box?.x || 0));
  // Drop horizontally subsumed OR lexically duplicate overlapping boxes on the same row
  const sorted: EngineLineCandidate[] = [];
  for (const cand of sortedRaw) {
    let subsumed = false;
    const candNorm = stripViDiacritics(normText(cand.text).toLowerCase());
    for (let k = 0; k < sorted.length; k++) {
      const kept = sorted[k];
      if (!hasValidBox(cand.box) || !hasValidBox(kept.box)) continue;
      const yOv = Math.min(cand.box.y + cand.box.h, kept.box.y + kept.box.h) - Math.max(cand.box.y, kept.box.y);
      const xOv = Math.min(cand.box.x + cand.box.w, kept.box.x + kept.box.w) - Math.max(cand.box.x, kept.box.x);
      const minH = Math.min(cand.box.h, kept.box.h);
      const minW = Math.min(cand.box.w, kept.box.w);
      const sameRow = yOv >= minH * 0.42;
      const keptNorm = stripViDiacritics(normText(kept.text).toLowerCase());
      const lexContained = candNorm.length >= 4 && keptNorm.length >= 4 &&
        (keptNorm.includes(candNorm) || candNorm.includes(keptNorm));
      if (sameRow && (xOv >= minW * 0.30 || (lexContained && xOv >= -12))) {
        const candScore = normText(cand.text).length * (normConf01(cand.conf) + 0.1);
        const keptScore = normText(kept.text).length * (normConf01(kept.conf) + 0.1);
        if (candScore > keptScore && (cand.box.w >= kept.box.w * 0.80 || candNorm.includes(keptNorm))) {
          sorted[k] = cand;
        }
        subsumed = true;
        break;
      }
    }
    if (!subsumed) sorted.push(cand);
  }
  const text = stitchGroupTexts(sorted.map((x) => x.text).filter(Boolean));
  const conf = sorted.reduce((s, x) => s + normConf01(x.conf), 0) / Math.max(1, sorted.length);
  let unionBox: RegionBox | null = null;
  for (const x of sorted) {
    if (!hasValidBox(x.box)) continue;
    if (!unionBox) unionBox = { ...x.box };
    else {
      const x0 = Math.min(unionBox.x, x.box.x);
      const y0 = Math.min(unionBox.y, x.box.y);
      const x1 = Math.max(unionBox.x + unionBox.w, x.box.x + x.box.w);
      const y1 = Math.max(unionBox.y + unionBox.h, x.box.y + x.box.h);
      unionBox = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    }
  }
  const alts: DecoderAlt[] = [];
  for (const x of sorted) {
    if (Array.isArray(x.alts)) alts.push(...x.alts);
  }
  return {
    text,
    conf,
    box: unionBox,
    alts: alts.slice(0, 6),
    via: sorted[0]?.via || defaultVia,
    cropUrl: sorted[0]?.cropUrl || null,
    lang: sorted[0]?.lang,
    pageIndex: sorted[0]?.pageIndex,
  };
}

function isWorthKeepingUnpaired(cand: EngineLineCandidate, lm: DistilledLM): boolean {
  const t = normText(cand.text);
  if (!t || t.length < 2) return false;
  const sc = scoreOcrLineWithDistilledLM(t, cand.conf, lm);
  if (sc >= -0.6) return true;
  return normConf01(cand.conf) >= 0.78 && /[A-Za-zÀ-ỹ0-9]{2,}/.test(t);
}

export function fuseEngineOutputs(
  v3Lines: EngineLineCandidate[],
  distLines: EngineLineCandidate[],
  lm: DistilledLM
): {
  text: string;
  lines: EngineLineCandidate[];
  stats: { matched: number; fromV3Only: number; fromDistOnly: number; fusedTokens: number };
} {
  const cleanV3 = (v3Lines || []).filter((l) => normText(l.text).length > 0);
  const cleanDist = (distLines || []).filter((l) => normText(l.text).length > 0);

  if (!cleanV3.length && !cleanDist.length) {
    return { text: '', lines: [], stats: { matched: 0, fromV3Only: 0, fromDistOnly: 0, fusedTokens: 0 } };
  }

  // Bipartite connected-component matching across Engine A (v3) and Engine B (distilled)
  const usedV3 = new Uint8Array(cleanV3.length);
  const usedDist = new Uint8Array(cleanDist.length);
  const out: EngineLineCandidate[] = [];
  let matched = 0;
  let fromV3Only = 0;
  let fromDistOnly = 0;
  let fusedTokens = 0;

  for (let i = 0; i < cleanV3.length; i++) {
    if (usedV3[i]) continue;
    const gV3 = [i];
    const gDist: number[] = [];
    usedV3[i] = 1;

    let expanded = true;
    while (expanded) {
      expanded = false;
      for (const vi of gV3) {
        for (let dj = 0; dj < cleanDist.length; dj++) {
          if (!usedDist[dj] && boxesLineMatch(cleanV3[vi], cleanDist[dj])) {
            usedDist[dj] = 1;
            gDist.push(dj);
            expanded = true;
          }
        }
      }
      for (const dj of gDist) {
        for (let vi = 0; vi < cleanV3.length; vi++) {
          if (!usedV3[vi] && boxesLineMatch(cleanV3[vi], cleanDist[dj])) {
            usedV3[vi] = 1;
            gV3.push(vi);
            expanded = true;
          }
        }
      }
    }

    if (gDist.length > 0) {
      const mV3 = mergeGroupLines(gV3.map((idx) => cleanV3[idx]), 'v3');
      const mDist = mergeGroupLines(gDist.map((idx) => cleanDist[idx]), 'distilled');
      const fused = fuseTwoAlignedLines(mV3, mDist, lm);
      matched++;
      if (fused.fusedByTokens) fusedTokens++;
      if (fused.text) {
        out.push({
          text: fused.text,
          conf: fused.conf,
          box: mDist.box || mV3.box,
          alts: (mDist.alts || []).concat(mV3.alts || []).slice(0, 4),
          via: fused.via,
          cropUrl: mDist.cropUrl || mV3.cropUrl || null,
          lang: mV3.lang || mDist.lang,
          pageIndex: mV3.pageIndex ?? mDist.pageIndex,
        });
      }
    } else {
      const cand = cleanV3[i];
      if (!overlapsExistingLine(cand, out) && isWorthKeepingUnpaired(cand, lm)) {
        const rep = contextualCorrectLine(normText(cand.text), lm, { conf: normConf01(cand.conf) });
        fromV3Only++;
        out.push({
          ...cand,
          text: rep.text || normText(cand.text),
          conf: normConf01(cand.conf),
          via: cand.via || 'v3-only',
        });
      }
    }
  }

  for (let dj = 0; dj < cleanDist.length; dj++) {
    if (usedDist[dj]) continue;
    const cand = cleanDist[dj];
    if (!overlapsExistingLine(cand, out) && isWorthKeepingUnpaired(cand, lm)) {
      const rep = contextualCorrectLine(normText(cand.text), lm, { conf: normConf01(cand.conf) });
      fromDistOnly++;
      out.push({
        ...cand,
        text: rep.text || normText(cand.text),
        conf: normConf01(cand.conf),
        via: cand.via || 'distilled-only',
      });
    }
  }

  // Reading order: pageIndex, then top-to-bottom Y bands, then left-to-right X
  out.sort((a, b) => {
    const pa = a.pageIndex ?? 0;
    const pb = b.pageIndex ?? 0;
    if (pa !== pb) return pa - pb;
    if (hasValidBox(a.box) && hasValidBox(b.box)) {
      const minH = Math.max(1, Math.min(a.box.h, b.box.h));
      const cyA = a.box.y + a.box.h / 2;
      const cyB = b.box.y + b.box.h / 2;
      if (Math.abs(cyA - cyB) > minH * 0.55) return cyA - cyB;
      return a.box.x - b.box.x;
    }
    return 0;
  });

  return {
    text: out.map((l) => l.text).filter(Boolean).join('\n').trim(),
    lines: out,
    stats: { matched, fromV3Only, fromDistOnly, fusedTokens },
  };
}

export interface LayoutClassMetrics {
  w: number;
  h: number;
  x: number;
  y: number;
  pageW: number;
  pageH: number;
  medCharH: number;
  compCount: number;
  smallCompCount: number;
  largeSkeletonCount: number;
  maxCompH: number;
  maxArea: number;
  totalArea: number;
  isRuledPaper: boolean;
  hasMidFractionBar: boolean;
  topInkRatio: number;
  botInkRatio: number;
  hasVertBimodality: boolean;
  runsPerRowAvg: number;
  longCursiveCount: number;
  longCursiveRatio: number;
  heightSpread: number;
  baselineJitter: number;
  hasAxisPair: boolean;
  hasWaveCurve: boolean;
  inMarginTop: boolean;
  inMarginBot: boolean;
  isShortStrip: boolean;
}

export function classifyRegionStructure(m: LayoutClassMetrics): {
  type: RegionType;
  conf: number;
  reason: string;
} {
  const isWideProseTopOrBot = m.w >= m.pageW * 0.44 && (m.compCount >= 22 || m.h >= Math.max(24, m.medCharH * 2.4));
  if (m.inMarginTop && !m.isShortStrip && !isWideProseTopOrBot) return { type: 'header', conf: 0.78, reason: 'top-margin' };
  if (m.inMarginBot && !m.isShortStrip && !isWideProseTopOrBot) return { type: 'footer', conf: 0.78, reason: 'bottom-margin' };

  const aspect = m.w / Math.max(1, m.h);
  const isFullPageBlob = m.h > m.pageH * 0.55 && m.compCount > 45;

  // 1) True Figures / Coordinate Charts / Wave Diagrams (never misclassify ruled handwriting!)
  const cursiveLike = m.isRuledPaper && m.runsPerRowAvg >= 4.2 && m.longCursiveRatio >= 0.04;
  if (!isFullPageBlob && !cursiveLike) {
    if (m.hasAxisPair && m.h >= m.pageH * 0.08 && m.w >= m.pageW * 0.06) {
      return { type: 'figure', conf: 0.91, reason: 'axis-chart' };
    }
    if (m.hasWaveCurve && m.runsPerRowAvg <= 4.3 && m.h >= Math.max(18, m.pageH * 0.055)) {
      return { type: 'figure', conf: 0.88, reason: 'wave-diagram' };
    }
    if (
      m.largeSkeletonCount >= 1 &&
      m.h >= m.pageH * 0.085 &&
      aspect < 3.6 &&
      m.runsPerRowAvg <= 4.2 &&
      (m.compCount <= 36 || m.maxArea / Math.max(1, m.totalArea) >= 0.34)
    ) {
      return { type: 'figure', conf: 0.86, reason: 'chart-or-geometry-skeleton' };
    }
  }

  // 2) True 2D Mathematical Formulas (strictly require numerator+bar+denominator or real 2D super/sub bimodality)
  const centered = Math.abs(m.x + m.w / 2 - m.pageW / 2) < m.pageW * 0.24 && m.w < m.pageW * 0.72;
  const trueStackedFraction =
    m.hasMidFractionBar && m.topInkRatio >= 0.14 && m.botInkRatio >= 0.14 && m.h >= Math.max(16, m.medCharH * 1.65);
  const trueEquationCluster =
    centered &&
    m.hasVertBimodality &&
    m.h >= Math.max(20, m.medCharH * 2.05) &&
    m.h <= m.pageH * 0.20 &&
    m.smallCompCount >= 3 &&
    m.compCount <= 48;

  if (trueStackedFraction || trueEquationCluster) {
    return {
      type: 'formula',
      conf: trueStackedFraction ? 0.84 : 0.77,
      reason: trueStackedFraction ? 'stacked-fraction' : 'math-2d-cluster',
    };
  }

  // 3) Handwriting vs Printed text
  if (
    (m.longCursiveCount >= 2 && (m.longCursiveRatio >= 0.03 || m.heightSpread >= 0.85 || m.baselineJitter >= 0.21)) ||
    (m.baselineJitter >= 0.23 && m.heightSpread >= 0.65) ||
    (m.heightSpread >= 1.05 && m.longCursiveCount >= 1)
  ) {
    return {
      type: 'handwriting',
      conf: 0.80,
      reason: m.baselineJitter >= 0.23 ? 'baseline-jitter' : 'cursive-stroke',
    };
  }

  return { type: 'text', conf: 0.84, reason: 'dense-text-band' };
}

export function resolveLayoutRegionOverlaps(
  regions: RegionItem[],
  pageW: number,
  pageH: number
): RegionItem[] {
  if (!regions.length) return [];
  const pageArea = Math.max(1, pageW * pageH);
  const boxArea = (b: RegionBox) => Math.max(0, b.w) * Math.max(0, b.h);
  const interArea = (a: RegionBox, b: RegionBox) => {
    const x0 = Math.max(a.x, b.x);
    const y0 = Math.max(a.y, b.y);
    const x1 = Math.min(a.x + a.w, b.x + b.w);
    const y1 = Math.min(a.y + a.h, b.y + b.h);
    return x1 > x0 && y1 > y0 ? (x1 - x0) * (y1 - y0) : 0;
  };
  const unionBox = (a: RegionBox, b: RegionBox): RegionBox => {
    const x0 = Math.min(a.x, b.x);
    const y0 = Math.min(a.y, b.y);
    const x1 = Math.max(a.x + a.w, b.x + b.w);
    const y1 = Math.max(a.y + a.h, b.y + b.h);
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  };

  let cur = regions
    .filter((r) => r && r.box && r.box.w >= 4 && r.box.h >= 4)
    .map((r) => ({ ...r, box: { ...r.box } }));

  // Step 1: Drop bloated container blobs (area > 22% of page) that wrap >= 2 tighter sub-regions inside them
  cur = cur.filter((outer, idx) => {
    const oa = boxArea(outer.box);
    if (oa < pageArea * 0.22 || outer.type === 'table' || outer.type === 'figure') return true;
    let wrapped = 0;
    for (let j = 0; j < cur.length; j++) {
      if (j === idx) continue;
      const inner = cur[j];
      const ia = boxArea(inner.box);
      if (ia >= oa * 0.85) continue;
      if (interArea(outer.box, inner.box) >= ia * 0.65) wrapped++;
    }
    return wrapped < 2;
  });

  // Step 2: Resolve nested & heavily overlapping pairs
  let changed = true;
  let guard = 0;
  while (changed && guard < 12) {
    changed = false;
    guard++;
    // Sort larger structural containers first (tables & figures priority, then bigger prose)
    cur.sort((a, b) => boxArea(b.box) - boxArea(a.box));
    for (let i = 0; i < cur.length && !changed; i++) {
      const a = cur[i];
      const aa = boxArea(a.box);
      for (let j = i + 1; j < cur.length; j++) {
        const b = cur[j];
        const ba = boxArea(b.box);
        const inter = interArea(a.box, b.box);
        if (inter <= 0) continue;
        const ovRatioSmall = inter / Math.max(1, Math.min(aa, ba));

        const sameTextFamily =
          (a.type === 'text' || a.type === 'handwriting') && (b.type === 'text' || b.type === 'handwriting');

        if (a.type === 'table' || a.type === 'figure') {
          // Drop tiny false sub-fragments trapped inside a figure/table
          if (ovRatioSmall >= 0.50 && b.type !== 'table') {
            cur.splice(j, 1);
            changed = true;
            break;
          }
        } else if (sameTextFamily && ovRatioSmall >= 0.42) {
          // Merge heavily overlapping text/handwriting pair only if union isn't bloated
          const u = unionBox(a.box, b.box);
          if (boxArea(u) <= Math.max(aa, ba) * 1.48 && boxArea(u) < pageArea * 0.45) {
            a.box = u;
            a.type = a.type === 'handwriting' || b.type === 'handwriting' ? 'handwriting' : a.type;
            cur.splice(j, 1);
            changed = true;
            break;
          } else if (inter >= ba * 0.65) {
            cur.splice(j, 1);
            changed = true;
            break;
          }
        } else if ((a.type === 'formula' || b.type === 'formula') && ovRatioSmall >= 0.50) {
          if (a.type === 'formula' && b.type === 'formula') {
            const u = unionBox(a.box, b.box);
            if (u.h <= Math.max(a.box.h, b.box.h) * 1.55 && boxArea(u) < pageArea * 0.25) {
              a.box = u;
              cur.splice(j, 1);
              changed = true;
              break;
            }
          } else if (a.type === 'formula' && ba < aa * 0.65) {
            cur.splice(j, 1);
            changed = true;
            break;
          }
        } else if (ovRatioSmall >= 0.62 && a.type === b.type) {
          cur.splice(j, 1);
          changed = true;
          break;
        }
      }
    }
  }

  return cur;
}

export type DetailedFigureSubType =
  | 'axis-plot'
  | 'wave-diagram'
  | 'bar-chart'
  | 'hbar-chart'
  | 'pie-chart'
  | 'line-chart'
  | 'geometry'
  | 'diagram';

export interface FigureMetricsInput {
  sw: number;
  sh: number;
  hLines: Array<{ x0: number; x1: number; y: number }>;
  vLines: Array<{ x: number; y0: number; y1: number }>;
  diagCount?: number;
  barCount?: number;
  hBarCount?: number;
  pieScore?: number;
  lineCurveCount?: number;
  hasWaveCurve?: boolean;
}

export function classifyFigureSubtypeDetailed(input: FigureMetricsInput): {
  figureType: 'chart' | 'geometry' | 'diagram';
  subType: DetailedFigureSubType;
} {
  const sw = Math.max(1, input.sw);
  const sh = Math.max(1, input.sh);
  const hAxes = input.hLines.filter((h) => h.x1 - h.x0 >= sw * 0.25);
  const vAxes = input.vLines.filter((v) => v.y1 - v.y0 >= sh * 0.25);
  const hasAxisPair =
    hAxes.some((h) => h.y >= sh * 0.35 && h.y <= sh * 0.94) &&
    vAxes.some((v) => v.x >= sw * 0.04 && v.x <= sw * 0.65);

  const pieScore = input.pieScore || 0;
  if (pieScore >= 0.60 && !hasAxisPair) {
    return { figureType: 'chart', subType: 'pie-chart' };
  }
  const barCount = input.barCount || 0;
  if (hasAxisPair && barCount >= 3) {
    return { figureType: 'chart', subType: 'bar-chart' };
  }
  const hBarCount = input.hBarCount || 0;
  if (hasAxisPair && hBarCount >= 3) {
    return { figureType: 'chart', subType: 'hbar-chart' };
  }
  if (input.hasWaveCurve) {
    return { figureType: 'chart', subType: 'wave-diagram' };
  }
  if (hasAxisPair && (input.lineCurveCount || 0) >= 1) {
    return { figureType: 'chart', subType: 'line-chart' };
  }
  if (hasAxisPair) {
    return { figureType: 'chart', subType: 'axis-plot' };
  }
  const diagCount = input.diagCount || 0;
  if (diagCount >= 2 || (input.hLines.length >= 1 && diagCount >= 1) || (vAxes.length === 0 && hAxes.length >= 1)) {
    return { figureType: 'geometry', subType: 'geometry' };
  }
  return { figureType: 'diagram', subType: 'diagram' };
}

export function filterEdgeGridInkRun(
  darkRatioByOffset: number[],
  maxStripDepth = 5,
  minLineCoverage = 0.64
): number {
  let strip = 0;
  const limit = Math.min(maxStripDepth, darkRatioByOffset.length);
  for (let i = 0; i < limit; i++) {
    if (darkRatioByOffset[i] >= minLineCoverage) {
      strip = i + 1;
    } else if (i === 0) {
      // Allow 1px white margin followed by residual rule line at offset 1
      continue;
    } else {
      break;
    }
  }
  return strip;
}

/**
 * Splits large horizontal-rule intervals inside open academic tables by finding whitespace valleys
 * in the row ink projection `rProj` (0..sh-1). Preserves original rule boundaries cleanly.
 */
export function splitIntervalRowsByProjection(
  ys: number[],
  rProj: ArrayLike<number>,
  scY: number,
  inkThreshold = 0.018
): number[] {
  if (ys.length < 2 || !rProj || !rProj.length) return ys.slice();
  const sh = rProj.length;
  const out: number[] = [ys[0]];
  for (let i = 0; i < ys.length - 1; i++) {
    const yTopOrig = ys[i];
    const yBotOrig = ys[i + 1];
    const sy0 = Math.max(0, Math.min(sh - 1, Math.round(yTopOrig / Math.max(1e-6, scY)) + 2));
    const sy1 = Math.max(sy0, Math.min(sh, Math.round(yBotOrig / Math.max(1e-6, scY)) - 2));
    const bands: Array<[number, number]> = [];
    let inBand = false;
    let bStart = 0;
    for (let y = sy0; y < sy1; y++) {
      const ink = rProj[y] > inkThreshold && rProj[y] < 0.44;
      if (ink && !inBand) {
        inBand = true;
        bStart = y;
      } else if (!ink && inBand) {
        inBand = false;
        if (y - bStart >= 4) bands.push([bStart, y]);
      }
    }
    if (inBand && sy1 - bStart >= 4) bands.push([bStart, sy1]);

    if (bands.length >= 2) {
      for (let b = 0; b < bands.length - 1; b++) {
        const gapMid = Math.round(((bands[b][1] + bands[b + 1][0]) / 2) * scY);
        if (gapMid > out[out.length - 1] + 4 && gapMid < yBotOrig - 4) {
          out.push(gapMid);
        }
      }
    }
    out.push(yBotOrig);
  }
  return out;
}

export interface OpenTableDetectionResult {
  detected: boolean;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  gutterCount: number;
  rowBandCount: number;
}

/**
 * Pure detector for booktabs / academic open horizontal-rule tables (horizontal rules + vertical white gutters, 0 vertical border lines).
 */
export function detectOpenHorizontalTableMetrics(input: {
  hLines: Array<{ x0: number; x1: number; y: number }>;
  vLines: Array<{ x: number; y0: number; y1: number }>;
  sw: number;
  sh: number;
  rowProj: ArrayLike<number>;
  colProjBody: ArrayLike<number>;
  minRowBands?: number;
}): OpenTableDetectionResult {
  const empty: OpenTableDetectionResult = { detected: false, x0: 0, y0: 0, x1: 0, y1: 0, gutterCount: 0, rowBandCount: 0 };
  const sw = Math.max(1, input.sw);
  const sh = Math.max(1, input.sh);
  const wideRules = input.hLines
    .filter((h) => h.x1 - h.x0 + 1 >= sw * 0.36)
    .sort((a, b) => a.y - b.y);
  if (wideRules.length < 2) return empty;

  // Pick largest consecutive cluster of similarly X-aligned horizontal rules
  let bestGroup: Array<{ x0: number; x1: number; y: number }> = [];
  for (let i = 0; i < wideRules.length; i++) {
    const grp = [wideRules[i]];
    for (let j = i + 1; j < wideRules.length; j++) {
      const prev = grp[grp.length - 1];
      const cur = wideRules[j];
      const ov = Math.min(prev.x1, cur.x1) - Math.max(prev.x0, cur.x0);
      const minW = Math.min(prev.x1 - prev.x0, cur.x1 - cur.x0);
      if (ov >= minW * 0.68 && cur.y - prev.y >= 10 && cur.y - grp[0].y <= sh * 0.94) {
        grp.push(cur);
      }
    }
    if (grp.length > bestGroup.length) bestGroup = grp;
  }
  if (bestGroup.length < 2 || bestGroup.length > 14) return empty;

  const x0 = Math.min(...bestGroup.map((r) => r.x0));
  const x1 = Math.max(...bestGroup.map((r) => r.x1));
  const y0 = bestGroup[0].y;
  const y1 = bestGroup[bestGroup.length - 1].y;
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < sw * 0.36 || bh < 24 || bh > sh * 0.94) return empty;

  // Reject if a single vertical divider or ruled-notebook lines dominate
  const innerVerts = input.vLines.filter((v) => v.x >= x0 + 6 && v.x <= x1 - 6 && v.y1 - v.y0 >= bh * 0.55);
  if (innerVerts.length >= 2) return empty;

  // Count distinct text row bands inside [y0..y1]
  let rowBandCount = 0;
  let inRow = false;
  let rLen = 0;
  for (let y = Math.max(0, y0 + 2); y <= Math.min(sh - 1, y1 - 2); y++) {
    const val = input.rowProj[y] || 0;
    const isTextRow = val > 0.015 && val < 0.42;
    if (isTextRow && !inRow) {
      inRow = true;
      rLen = 1;
    } else if (isTextRow && inRow) {
      rLen++;
    } else if (!isTextRow && inRow) {
      inRow = false;
      if (rLen >= 4) rowBandCount++;
    }
  }
  if (inRow && rLen >= 4) rowBandCount++;
  const needRows = input.minRowBands ?? 2;
  if (rowBandCount < needRows) return empty;

  // Count persistent blank vertical gutters across body rows inside [x0..x1]
  const minGutW = Math.max(10, Math.round(bw * 0.032));
  let gutterCount = 0;
  let inGut = false;
  let gStart = 0;
  for (let x = Math.max(0, x0 + 6); x <= Math.min(sw - 1, x1 - 6); x++) {
    const density = input.colProjBody[x] || 0;
    if (density <= 0.018 && !inGut) {
      inGut = true;
      gStart = x;
    } else if ((density > 0.018 || x === Math.min(sw - 1, x1 - 6)) && inGut) {
      inGut = false;
      if (x - gStart >= minGutW) gutterCount++;
    }
  }
  if (gutterCount < 1) return empty;

  return { detected: true, x0, y0, x1, y1, gutterCount, rowBandCount };
}

/**
 * Matches bar/pillar geometry from a chart against OCR'd label items `(text, nx, ny)`
 * to produce structured `chartSeries` entries for Markdown export & UI display.
 */
export function matchChartLabelsToSeries(
  bars: Array<{ index: number; nx: number; ny: number; relSize: number }>,
  labelItems: FigureLabelItem[],
  axis: 'vertical' | 'horizontal' = 'vertical'
): ChartSeriesPoint[] {
  if (!bars.length) return [];
  const totalSize = bars.reduce((s, b) => s + Math.max(0, b.relSize), 0);
  const usedLabels = new Set<number>();

  return bars.map((bar, idx) => {
    let bestCatIdx = -1;
    let bestCatDist = Infinity;
    let bestValIdx = -1;
    let bestValDist = Infinity;

    for (let li = 0; li < labelItems.length; li++) {
      if (usedLabels.has(li)) continue;
      const item = labelItems[li];
      const txt = item.text.trim();
      if (!txt) continue;
      const isNumLike = /^[~≈]?\d+(?:[.,]\d+)?\s*%?$/.test(txt);

      if (axis === 'vertical') {
        const dx = Math.abs(item.nx - bar.nx);
        if (dx > 0.14) continue;
        // Category labels lie below the baseline (ny > bar.ny or near bottom); numeric value labels lie near/above bar top (ny <= bar.ny + 0.08)
        if (isNumLike && item.ny <= bar.ny + 0.10) {
          const d = dx * 2 + Math.abs(item.ny - bar.ny);
          if (d < bestValDist) {
            bestValDist = d;
            bestValIdx = li;
          }
        } else if (!isNumLike && item.ny > bar.ny) {
          const d = dx * 2 + Math.abs(item.ny - 0.88) * 0.5;
          if (d < bestCatDist) {
            bestCatDist = d;
            bestCatIdx = li;
          }
        }
      } else {
        const dy = Math.abs(item.ny - bar.ny);
        if (dy > 0.14) continue;
        if (isNumLike && item.nx >= bar.nx - 0.08) {
          const d = dy * 2 + Math.abs(item.nx - bar.nx);
          if (d < bestValDist) {
            bestValDist = d;
            bestValIdx = li;
          }
        } else if (!isNumLike && item.nx < bar.nx) {
          const d = dy * 2 + Math.abs(item.nx - 0.10) * 0.5;
          if (d < bestCatDist) {
            bestCatDist = d;
            bestCatIdx = li;
          }
        }
      }
    }

    if (bestCatIdx >= 0) usedLabels.add(bestCatIdx);
    if (bestValIdx >= 0) usedLabels.add(bestValIdx);

    const label = bestCatIdx >= 0 ? labelItems[bestCatIdx].text : `Cột #${idx + 1}`;
    const rawValText = bestValIdx >= 0 ? labelItems[bestValIdx].text : undefined;
    const pct = totalSize > 0 ? Math.round((bar.relSize / totalSize) * 1000) / 10 : undefined;
    const relPctStr = `${Math.round(bar.relSize * 100)}% chiều ${axis === 'vertical' ? 'cao' : 'dài'} trục`;

    return {
      label,
      value: rawValText ?? relPctStr,
      pct,
    };
  });
}
