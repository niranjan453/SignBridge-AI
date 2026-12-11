"""Task D: English Text-to-ISL linguistic conversion & skeletal prototype generation.

Converts English text into ISL gloss sequences (SOV reordering, WH-final,
negation-final, copula/article dropping, non-manual markers), explicitly flags
unsupported vocabulary, and attaches real Amrita train-split 24-bin landmark
prototypes where available.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

ARTICLES_AND_AUX = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could",
    "has", "have", "had", "to", "of",
}
WH_WORDS = {"what", "where", "when", "who", "why", "how", "which"}
NEGATIONS = {"not", "no", "never", "none", "nothing", "dont", "don't", "doesnt", "doesn't"}
LEMMA_MAP = {
    "cooks": "cook", "cooking": "cook", "cooked": "cook",
    "eats": "eat", "eating": "eat", "ate": "eat",
    "drinks": "drink", "drinking": "drink",
    "goes": "go", "going": "go", "went": "go",
    "comes": "come", "coming": "come", "came": "come",
    "works": "work", "working": "work", "worked": "work",
    "helps": "help", "helping": "help", "helped": "help",
    "needs": "need", "needed": "need",
    "wants": "want", "wanted": "want",
    "sleeps": "sleep", "sleeping": "sleep",
    "repeats": "repeat", "repeating": "repeat",
    "your": "you", "my": "i", "his": "he", "her": "she",
}
KNOWN_VERBS = {
    "cook", "eat", "drink", "go", "come", "work", "help", "need", "want",
    "sleep", "repeat", "read", "write", "see", "watch", "love", "like",
    "give", "take", "make", "play", "learn", "teach", "comb", "clean", "wash",
}


class GeneratedSignToken(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    gloss: str
    supported_in_lexicon: bool
    has_pose_prototype: bool
    prototype_source: Literal["amrita_train_centroid", "none"]
    duration_ms: int = Field(ge=0)
    non_manual_marker: Literal["neutral", "wh_question", "polar_question", "negation"]
    fingerspell_fallback: list[str] | None = None


class TextToISLOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_text: str
    isl_gloss_sequence: list[str]
    isl_gloss_string: str
    non_manual_marker: Literal["neutral", "wh_question", "polar_question", "negation"]
    tokens: list[GeneratedSignToken]
    unsupported_vocabulary: list[str]
    lexicon_coverage_ratio: float = Field(ge=0.0, le=1.0)
    prototype_coverage_ratio: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)


class SignPrototypeLibrary:
    """Stores 24-bin mean wrist/pose landmark prototypes per supported gloss."""

    def __init__(self, labels: list[str], prototypes: np.ndarray) -> None:
        # prototypes: (K, 24, 106)
        self._map: dict[str, np.ndarray] = {
            str(lbl).lower(): prototypes[i] for i, lbl in enumerate(labels)
        }

    @classmethod
    def from_amrita_train(cls, temporal_npz: Path, face_npz: Path) -> "SignPrototypeLibrary":
        t = np.load(temporal_npz, allow_pickle=False)
        f = np.load(face_npz, allow_pickle=False)
        tr = t["splits"] == "train"
        vals = np.concatenate((t["sequence_values"][tr], f["values"][tr]), axis=2)
        masks = np.concatenate((t["sequence_mask"][tr], f["masks"][tr]), axis=2)
        labels = t["labels"][tr]
        uniq = sorted({str(x) for x in labels})
        protos = np.full((len(uniq), 24, 106), np.nan, dtype=np.float32)
        for idx, lbl in enumerate(uniq):
            sel = labels == lbl
            v_sub = vals[sel]
            m_sub = masks[sel]
            for b in range(24):
                for c in range(106):
                    obs = v_sub[:, b, c][m_sub[:, b, c]]
                    if len(obs):
                        protos[idx, b, c] = float(np.mean(obs))
        return cls(uniq, protos)

    def save(self, path: Path) -> None:
        keys = sorted(self._map.keys())
        arr = np.stack([self._map[k] for k in keys], axis=0) if keys else np.zeros((0, 24, 106), dtype=np.float32)
        np.savez_compressed(path, labels=np.array(keys), prototypes=arr)

    @classmethod
    def load(cls, path: Path) -> "SignPrototypeLibrary":
        with np.load(path, allow_pickle=False) as d:
            return cls(d["labels"].tolist(), d["prototypes"].copy())

    def has(self, gloss: str) -> bool:
        return gloss.lower() in self._map

    def get(self, gloss: str) -> np.ndarray | None:
        return self._map.get(gloss.lower())


def load_isl_lexicon(
    *,
    csltr_words: Path | None = None,
    csltr_sentences: Path | None = None,
    islvt_index: Path | None = None,
    amrita_labels: list[str] | None = None,
) -> set[str]:
    lex: set[str] = {w.lower() for w in (amrita_labels or [])}
    if csltr_words is not None and csltr_words.is_file():
        with csltr_words.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                w = (row.get("normalized_label") or row.get("original_label") or "").strip().lower()
                if w:
                    lex.add(w)
    if csltr_sentences is not None and csltr_sentences.is_file():
        with csltr_sentences.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                for tok in (row.get("gloss") or "").split():
                    if tok.strip():
                        lex.add(tok.strip().lower())
    if islvt_index is not None and islvt_index.is_file():
        with islvt_index.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                for tok in (row.get("isl_gloss") or "").split():
                    cleaned = re.sub(r"[^\w]", "", tok.lower())
                    if cleaned:
                        lex.add(cleaned)
    return lex


class EnglishToISLGenerator:
    """Converts English sentences into ISL gloss sequences and visual prototypes."""

    def __init__(
        self,
        lexicon: set[str] | None = None,
        prototypes: SignPrototypeLibrary | None = None,
    ) -> None:
        self.lexicon = {w.lower() for w in (lexicon or set())}
        self.prototypes = prototypes

    def generate(self, english_text: str) -> TextToISLOutput:
        raw = " ".join(english_text.strip().split())
        if not raw:
            raise ValueError("Input English text must not be empty")

        is_question_mark = raw.endswith("?")
        clean = re.sub(r"[^\w\s']", " ", raw.lower())
        raw_tokens = [t for t in clean.split() if t]

        has_wh = any(t in WH_WORDS for t in raw_tokens)
        has_neg = any(t in NEGATIONS for t in raw_tokens)
        is_polar = (is_question_mark and not has_wh) or (
            len(raw_tokens) > 1 and raw_tokens[0] in {"do", "does", "did", "is", "are", "am", "can", "will"}
        )

        if has_wh:
            nms: Literal["neutral", "wh_question", "polar_question", "negation"] = "wh_question"
        elif has_neg:
            nms = "negation"
        elif is_polar:
            nms = "polar_question"
        else:
            nms = "neutral"

        wh_kept: list[str] = []
        neg_kept: list[str] = []
        content: list[str] = []
        for tok in raw_tokens:
            if tok in NEGATIONS:
                neg_kept.append("not")
                continue
            if tok in WH_WORDS:
                wh_kept.append(tok)
                continue
            if tok in ARTICLES_AND_AUX:
                continue
            lemma = LEMMA_MAP.get(tok, tok)
            content.append(lemma)

        # SVO -> SOV reordering for simple declarative clauses [SUBJ, VERB, OBJ...]
        if not has_wh and len(content) >= 3 and content[1] in KNOWN_VERBS:
            subj = content[0]
            verb = content[1]
            obj = content[2:]
            ordered = [subj, *obj, verb]
        else:
            ordered = content

        ordered = [*ordered, *neg_kept, *wh_kept]
        if not ordered and raw_tokens:
            ordered = [LEMMA_MAP.get(t, t) for t in raw_tokens]

        gloss_seq = [t.upper() for t in ordered]
        tokens: list[GeneratedSignToken] = []
        unsupported: list[str] = []
        proto_hits = 0
        lex_hits = 0

        for idx, g in enumerate(gloss_seq):
            low = g.lower()
            in_lex = (low in self.lexicon) if self.lexicon else True
            has_proto = self.prototypes.has(low) if self.prototypes is not None else False
            if in_lex:
                lex_hits += 1
            else:
                unsupported.append(g)
            if has_proto:
                proto_hits += 1
            tokens.append(
                GeneratedSignToken(
                    index=idx,
                    gloss=g,
                    supported_in_lexicon=in_lex,
                    has_pose_prototype=has_proto,
                    prototype_source="amrita_train_centroid" if has_proto else "none",
                    duration_ms=1000 if has_proto else 800,
                    non_manual_marker=nms,
                    fingerspell_fallback=list(g) if not in_lex else None,
                )
            )

        n_tok = max(len(gloss_seq), 1)
        warnings: list[str] = []
        if unsupported:
            warnings.append(
                f"Unsupported ISL vocabulary ({len(unsupported)} token(s)): {', '.join(unsupported)}; "
                "fingerspelling fallback provided."
            )
        if proto_hits < len(gloss_seq):
            warnings.append(
                f"{len(gloss_seq) - proto_hits}/{len(gloss_seq)} gloss(es) lack 24-bin skeletal motion prototypes."
            )

        return TextToISLOutput(
            input_text=raw,
            isl_gloss_sequence=gloss_seq,
            isl_gloss_string=" ".join(gloss_seq),
            non_manual_marker=nms,
            tokens=tokens,
            unsupported_vocabulary=unsupported,
            lexicon_coverage_ratio=round(lex_hits / n_tok, 4),
            prototype_coverage_ratio=round(proto_hits / n_tok, 4),
            warnings=warnings,
        )

    def render_preview_frames(
        self, output: TextToISLOutput, *, width: int = 320, height: int = 240
    ) -> list[np.ndarray]:
        """Render 2D skeletal keyframe preview images (BGR uint8) for supported prototypes."""
        frames: list[np.ndarray] = []
        for tok in output.tokens:
            proto = self.prototypes.get(tok.gloss) if self.prototypes is not None else None
            if proto is None:
                continue
            # Render 3 representative temporal bins (start, mid, end) per sign
            for b in (0, 12, 23):
                canvas = np.full((height, width, 3), 245, dtype=np.uint8)
                # Draw pose wrist / shoulder anchor if finite in channels 88..99 (or hand wrist 0,1)
                row = proto[b]
                for slot_offset, color in ((0, (11, 110, 117)), (44, (39, 67, 156))):
                    pts = []
                    for lm in range(21):
                        x_v = row[slot_offset + 2 * lm]
                        y_v = row[slot_offset + 2 * lm + 1]
                        if np.isfinite(x_v) and np.isfinite(y_v):
                            px = int(np.clip(x_v * width, 10, width - 10))
                            py = int(np.clip(y_v * height, 10, height - 10))
                            pts.append((px, py))
                    for px, py in pts:
                        cv2.circle(canvas, (px, py), 3, color, -1)
                cv2.putText(
                    canvas,
                    f"{tok.gloss} [{tok.non_manual_marker}]",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (16, 33, 43),
                    1,
                    cv2.LINE_AA,
                )
                frames.append(canvas)
        return frames
