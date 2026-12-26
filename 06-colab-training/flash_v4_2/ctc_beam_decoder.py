#!/usr/bin/env python3
"""
Bộ giải mã CTC Prefix Beam Search + Vietnamese Language Model (am_tiet_vi.txt + vi-distilled.json).
Hoạt động thuần Python/NumPy, không cần biên dịch KenLM C++, dễ port 1-1 sang TypeScript (localOcr.ts).
Giúp giảm thêm lỗi sai dấu thanh và từ viết tay mà không cần thay đổi trọng số model.
"""

import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


REPO_ROOT = Path("/home/antigravity/tung116201013/sieu-ocr-v3-tron-bo")
DEFAULT_SYLLABLES = REPO_ROOT / "04-du-lieu/am_tiet_vi.txt"
DEFAULT_DISTILLED = REPO_ROOT / "04-du-lieu/vi-distilled.json"


class VietnameseDistilledLM:
    def __init__(
        self,
        syllables_path: Path = DEFAULT_SYLLABLES,
        distilled_path: Path = DEFAULT_DISTILLED,
    ):
        self.syllables: Set[str] = set()
        if syllables_path.exists():
            for line in syllables_path.read_text(encoding="utf-8").splitlines():
                w = unicodedata.normalize("NFC", line).strip().lower()
                if w:
                    self.syllables.add(w)

        self.unigrams: Dict[str, float] = {}
        self.bigrams: Dict[str, float] = {}
        if distilled_path.exists():
            try:
                data = json.loads(distilled_path.read_text(encoding="utf-8"))
                u = data.get("unigrams") or data.get("uni") or {}
                b = data.get("bigrams") or data.get("bi") or {}
                if isinstance(u, dict):
                    self.unigrams = {unicodedata.normalize("NFC", k).lower(): float(v) for k, v in u.items()}
                if isinstance(b, dict):
                    self.bigrams = {unicodedata.normalize("NFC", k).lower(): float(v) for k, v in b.items()}
            except Exception:
                pass

    def score_word(self, word: str, prev_word: str = "") -> float:
        w = unicodedata.normalize("NFC", word).strip(".,;:!?()[]{}\"'").lower()
        if not w or not any(ch.isalpha() for ch in w):
            return 0.0
        bonus = 0.0
        if w in self.syllables:
            bonus += 0.55
        else:
            # Penalize invalid Vietnamese syllable slightly
            bonus -= 0.35
        if w in self.unigrams:
            bonus += min(0.35, 0.05 * math.log1p(max(0.0, self.unigrams[w])))
        if prev_word:
            pw = unicodedata.normalize("NFC", prev_word).strip(".,;:!?()[]{}\"'").lower()
            key = f"{pw} {w}"
            if key in self.bigrams:
                bonus += min(0.65, 0.12 * math.log1p(max(0.0, self.bigrams[key])))
        return bonus


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search(
    logits_tc: np.ndarray,
    vocab: Sequence[str],
    lm: Optional[VietnameseDistilledLM] = None,
    beam_width: int = 8,
    top_k: int = 6,
    lm_weight: float = 0.35,
) -> Tuple[str, float]:
    """
    Fast CTC Prefix Beam Search with optional Vietnamese syllable/bigram rescoring.
    logits_tc: [T, C] raw logits (blank = 0).
    """
    # Log-softmax
    m = logits_tc.max(axis=-1, keepdims=True)
    log_probs = logits_tc - m - np.log(np.sum(np.exp(logits_tc - m), axis=-1, keepdims=True) + 1e-12)
    T, C = log_probs.shape

    # prefix (tuple of char strings) -> (p_blank, p_non_blank, lm_score)
    beams: Dict[str, Tuple[float, float, float]] = {"": (0.0, -math.inf, 0.0)}

    for t in range(T):
        lp = log_probs[t]
        # Prune vocabulary to top_k + blank for speed
        top_ids = np.argpartition(lp, -min(top_k, C - 1))[-min(top_k, C - 1) :]
        if 0 not in top_ids:
            top_ids = np.append(top_ids, 0)

        next_beams: Dict[str, List[float]] = {}

        def _upd(pref: str, pb: float, pnb: float, lms: float):
            if pref not in next_beams:
                next_beams[pref] = [pb, pnb, lms]
            else:
                next_beams[pref][0] = _log_add(next_beams[pref][0], pb)
                next_beams[pref][1] = _log_add(next_beams[pref][1], pnb)
                next_beams[pref][2] = max(next_beams[pref][2], lms)

        for pref, (pb, pnb, lms) in beams.items():
            p_tot = _log_add(pb, pnb)
            for idx in top_ids:
                idx = int(idx)
                p = float(lp[idx])
                if idx == 0:
                    _upd(pref, p_tot + p, -math.inf, lms)
                    continue

                ch = vocab[idx] if idx < len(vocab) else ""
                if not ch or ch == "<blank>":
                    continue
                new_pref = pref + ch
                new_lms = lms
                # Trigger LM word score on space boundary
                if lm is not None and ch == " " and pref.strip():
                    parts = pref.strip().split()
                    cur_w = parts[-1]
                    prev_w = parts[-2] if len(parts) >= 2 else ""
                    new_lms = lms + lm_weight * lm.score_word(cur_w, prev_w)

                if pref and pref[-1] == ch:
                    # Same char: can extend from blank only for new_pref, or collapse from non-blank for pref
                    _upd(new_pref, -math.inf, pb + p, new_lms)
                    _upd(pref, -math.inf, pnb + p, lms)
                else:
                    _upd(new_pref, -math.inf, p_tot + p, new_lms)

        # Keep top beam_width beams
        scored = sorted(
            next_beams.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]) + kv[1][2],
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1], v[2]) for k, v in scored}

    # Final word LM score for last token
    best_text = ""
    best_score = -math.inf
    for pref, (pb, pnb, lms) in beams.items():
        tot = _log_add(pb, pnb) + lms
        if lm is not None and pref.strip() and not pref.endswith(" "):
            parts = pref.strip().split()
            cur_w = parts[-1]
            prev_w = parts[-2] if len(parts) >= 2 else ""
            tot += lm_weight * lm.score_word(cur_w, prev_w)
        if tot > best_score:
            best_score = tot
            best_text = pref

    return best_text.strip(), float(best_score)
