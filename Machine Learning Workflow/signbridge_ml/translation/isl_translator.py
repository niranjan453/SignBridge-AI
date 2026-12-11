"""Task C: Uncertainty-preserving ISL-to-English linguistic translator.

Separates recognition confidence from translation confidence, preserves
unknown/missing tokens without hallucination, and reconstructs English SVO
syntax from ISL SOV, WH-final, and negation-final structures.
"""
from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from signbridge_ml.translation.linguistic_processing import RecognitionSequence, canonical_gloss

PRONOUNS = {"i", "you", "he", "she", "we", "they", "it", "this", "that", "my", "your", "his", "her"}
WH_WORDS = {"what", "where", "when", "who", "why", "how", "which"}
NEGATIONS = {"no", "not", "never", "none", "nothing", "dont", "don't"}
COPULA_ADJECTIVES = {
    "beautiful", "good", "bad", "happy", "sad", "hungry", "thirsty", "tired",
    "ready", "free", "busy", "big", "small", "hot", "cold", "fine", "sick",
}
TRANSITIVE_VERBS = {
    "eat", "drink", "cook", "read", "write", "buy", "sell", "see", "watch",
    "help", "love", "like", "want", "need", "have", "take", "give", "make",
    "open", "close", "clean", "wash", "learn", "teach", "know", "play",
}
INTRANSITIVE_VERBS = {"go", "come", "sleep", "sit", "stand", "walk", "run", "work", "cry", "laugh", "wait"}
PREPOSITIONS = {"in", "into", "on", "at", "to", "from", "with", "for", "near", "under"}


class NonManualSignals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_polar: bool = False
    question_wh: bool = False
    negation: bool = False


class ISLTranslationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_id: str
    translation_method: Literal[
        "verified_catalogue_match",
        "linguistic_sov_reconstruction",
        "partial_uncertainty_preserved",
        "empty_input",
    ]
    english_text: str | None
    literal_gloss_sequence: str
    recognition_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    translation_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_preserved: bool
    unknown_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)


def _tokenize_gloss(text: str) -> list[str]:
    return [t for t in re.split(r"\s+", canonical_gloss(text)) if t]


def _conjugate_present(verb: str, subject: str) -> str:
    if subject in {"he", "she", "it", "this", "that", "mother", "father", "teacher"}:
        if verb == "have":
            return "has"
        if verb.endswith(("s", "sh", "ch", "x", "o")):
            return f"{verb}es"
        return f"{verb}s"
    return verb


def _copula_for(subject: str) -> str:
    if subject == "i":
        return "am"
    if subject in {"you", "we", "they"}:
        return "are"
    return "is"


def _capitalize_sentence(text: str, is_question: bool = False) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        return cleaned
    cleaned = cleaned[0].upper() + cleaned[1:]
    if is_question and not cleaned.endswith("?"):
        cleaned += "?"
    elif not is_question and not cleaned.endswith((".", "?", "!")):
        cleaned += "."
    return cleaned


class ISLToEnglishTranslator:
    """Translates ordered ISL gloss sequences into English while preserving uncertainty."""

    def __init__(self, parallel_pairs: dict[str, str] | None = None) -> None:
        self._catalogue: dict[str, str] = {
            canonical_gloss(k): v for k, v in (parallel_pairs or {}).items()
        }

    @classmethod
    def from_datasets(
        cls,
        *,
        isl_csltr_mapping: Path | None = None,
        islvt_index: Path | None = None,
        allowed_csltr_keys: set[str] | None = None,
    ) -> "ISLToEnglishTranslator":
        pairs: dict[str, str] = {}
        if islvt_index is not None and islvt_index.is_file():
            with islvt_index.open(encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    g = canonical_gloss(row.get("isl_gloss", ""))
                    en = (row.get("english_text") or "").strip()
                    if g and en and g not in pairs:
                        pairs[g] = en
        if isl_csltr_mapping is not None and isl_csltr_mapping.is_file():
            with isl_csltr_mapping.open(encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    g = canonical_gloss(row.get("gloss", ""))
                    en = (row.get("original_label") or "").strip()
                    if g and en and (allowed_csltr_keys is None or g in allowed_csltr_keys):
                        pairs.setdefault(g, en)
        return cls(pairs)

    def translate(
        self,
        sequence: RecognitionSequence,
        *,
        non_manual: NonManualSignals | None = None,
    ) -> ISLTranslationOutput:
        if not sequence.observations:
            return ISLTranslationOutput(
                sequence_id=sequence.sequence_id,
                translation_method="empty_input",
                english_text=None,
                literal_gloss_sequence="",
                recognition_confidence=None,
                translation_confidence=None,
                uncertainty_preserved=True,
                unknown_count=0,
                missing_count=0,
                warnings=["No sign observations provided."],
            )

        tokens: list[str] = []
        confs: list[float] = []
        unknown_count = 0
        missing_count = 0
        for obs in sequence.observations:
            if obs.status == "recognized" and obs.candidates:
                top = obs.candidates[0]
                tokens.append(top.token)
                if top.confidence is not None:
                    confs.append(float(top.confidence))
            elif obs.status == "unknown":
                unknown_count += 1
                tokens.append("[UNKNOWN]")
            else:
                missing_count += 1
                tokens.append("[MISSING]")

        literal = " ".join(tokens)
        rec_conf = round(sum(confs) / len(confs), 4) if confs else None

        # Guard: Never hallucinate a fluent sentence when signs are unknown or missing.
        if unknown_count > 0 or missing_count > 0:
            return ISLTranslationOutput(
                sequence_id=sequence.sequence_id,
                translation_method="partial_uncertainty_preserved",
                english_text=f"Partial signing sequence (unverified segments preserved): {literal}",
                literal_gloss_sequence=literal,
                recognition_confidence=rec_conf,
                translation_confidence=round((rec_conf or 0.3) * 0.4, 4),
                uncertainty_preserved=True,
                unknown_count=unknown_count,
                missing_count=missing_count,
                warnings=[
                    f"Sequence contains {unknown_count} unknown and {missing_count} missing sign(s); "
                    "sentence reconstruction withheld to avoid hallucination."
                ],
            )

        norm_key = canonical_gloss(literal)
        if norm_key in self._catalogue:
            return ISLTranslationOutput(
                sequence_id=sequence.sequence_id,
                translation_method="verified_catalogue_match",
                english_text=_capitalize_sentence(self._catalogue[norm_key], is_question=False),
                literal_gloss_sequence=literal,
                recognition_confidence=rec_conf,
                translation_confidence=0.92,
                uncertainty_preserved=False,
                unknown_count=0,
                missing_count=0,
            )

        # Rule-based ISL -> English syntactic reconstruction
        words = _tokenize_gloss(literal)
        is_wh = (non_manual.question_wh if non_manual else False) or any(w in WH_WORDS for w in words)
        is_polar = non_manual.question_polar if non_manual else False
        has_neg = (non_manual.negation if non_manual else False) or (len(words) > 1 and words[-1] in NEGATIONS)

        core = list(words)
        neg_word = None
        if len(core) > 1 and core[-1] in NEGATIONS:
            neg_word = core.pop()

        wh_word = None
        if len(core) > 1 and core[-1] in WH_WORDS:
            wh_word = core.pop()

        reconstructed: list[str]
        if len(core) == 3 and core[2] in TRANSITIVE_VERBS and core[1] not in PREPOSITIONS:
            # SOV -> SVO: [SUBJ, OBJ, VERB] -> [SUBJ, VERB, OBJ]
            subj, obj, verb = core
            if has_neg:
                aux = "does not" if subj not in {"i", "you", "we", "they"} else "do not"
                reconstructed = [subj, aux, verb, obj]
            else:
                reconstructed = [subj, _conjugate_present(verb, subj), obj]
        elif len(core) >= 2 and core[-1] in COPULA_ADJECTIVES:
            if len(core) >= 3 and core[0] in {"this", "that", "my", "your", "his", "her"}:
                subj_tokens = core[:2]
                rest = core[2:]
                cop = "is"
            else:
                subj_tokens = [core[0]]
                rest = core[1:]
                cop = _copula_for(core[0])
            if has_neg:
                reconstructed = [*subj_tokens, cop, "not", *rest]
            else:
                reconstructed = [*subj_tokens, cop, *rest]
        elif len(core) >= 2 and core[1] in (TRANSITIVE_VERBS | INTRANSITIVE_VERBS):
            subj = core[0]
            verb = core[1]
            rest = core[2:]
            if has_neg:
                aux = "does not" if subj not in {"i", "you", "we", "they"} else "do not"
                reconstructed = [subj, aux, verb, *rest]
            else:
                reconstructed = [subj, _conjugate_present(verb, subj), *rest]
        else:
            reconstructed = core + ([neg_word] if neg_word else [])

        if wh_word is not None:
            if len(reconstructed) >= 1 and reconstructed[0] in PRONOUNS and len(reconstructed) == 1:
                reconstructed = [wh_word, _copula_for(reconstructed[0]), reconstructed[0]]
            else:
                reconstructed = [wh_word, *reconstructed]

        if is_polar and not is_wh and len(reconstructed) >= 2:
            if reconstructed[1] in {"is", "are", "am"}:
                reconstructed = [reconstructed[1], reconstructed[0], *reconstructed[2:]]
            else:
                aux = "does" if reconstructed[0] not in {"i", "you", "we", "they"} else "do"
                reconstructed = [aux, *reconstructed]

        sentence = _capitalize_sentence(" ".join(reconstructed), is_question=(is_wh or is_polar))
        return ISLTranslationOutput(
            sequence_id=sequence.sequence_id,
            translation_method="linguistic_sov_reconstruction",
            english_text=sentence,
            literal_gloss_sequence=literal,
            recognition_confidence=rec_conf,
            translation_confidence=0.68,
            uncertainty_preserved=True,
            unknown_count=0,
            missing_count=0,
            warnings=["Constructed via syntactic SOV-to-SVO rules; requires ISL expert review for idiomatic nuance."],
        )


def compute_bleu1(references: list[str], hypotheses: list[str]) -> float:
    total_match = 0
    total_hyp = 0
    total_ref = 0
    for ref, hyp in zip(references, hypotheses):
        r_toks = _tokenize_gloss(re.sub(r"[^\w\s]", "", ref))
        h_toks = _tokenize_gloss(re.sub(r"[^\w\s]", "", hyp))
        r_cnt = Counter(r_toks)
        h_cnt = Counter(h_toks)
        total_match += sum(min(h_cnt[w], r_cnt[w]) for w in h_cnt)
        total_hyp += len(h_toks)
        total_ref += len(r_toks)
    if total_hyp == 0:
        return 0.0
    prec = total_match / total_hyp
    bp = 1.0 if total_hyp >= total_ref else math.exp(1.0 - total_ref / max(total_hyp, 1))
    return round(bp * prec, 4)


def compute_chrf(references: list[str], hypotheses: list[str], n: int = 4, beta: float = 2.0) -> float:
    scores = []
    for ref, hyp in zip(references, hypotheses):
        r = ref.lower().strip()
        h = hyp.lower().strip()
        if not r or not h:
            scores.append(0.0)
            continue
        p_sum = r_sum = 0.0
        for k in range(1, n + 1):
            r_ng = Counter(r[i : i + k] for i in range(max(len(r) - k + 1, 0)))
            h_ng = Counter(h[i : i + k] for i in range(max(len(h) - k + 1, 0)))
            overlap = sum(min(r_ng[g], h_ng[g]) for g in h_ng)
            p_sum += overlap / max(sum(h_ng.values()), 1)
            r_sum += overlap / max(sum(r_ng.values()), 1)
        p = p_sum / n
        rec = r_sum / n
        denom = (beta ** 2) * p + rec
        scores.append(((1 + beta ** 2) * p * rec / denom) if denom > 0 else 0.0)
    return round(sum(scores) / max(len(scores), 1), 4)
