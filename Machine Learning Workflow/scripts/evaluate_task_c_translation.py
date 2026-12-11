#!/usr/bin/env python3
"""Evaluate Task C ISL-to-English translator on held-out ISL-CSLTR pairs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.recognition.isl_translator import ISLToEnglishTranslator, compute_bleu1, compute_chrf
from app.recognition.linguistic_processing import (
    RecognitionSequence,
    SignCandidate,
    SignObservation,
    canonical_gloss,
)

CSLTR_MAPPING = Path("/home/akpod/datasets/signbridge/prepared/isl_csltr/sentence_label_mapping.csv")
OUT_DIR = Path("reports/final_ml_completion")


def main() -> int:
    rows = list(csv.DictReader(CSLTR_MAPPING.open(encoding="utf-8-sig")))
    # Deterministic 70/30 split so held-out sentences are never in the lookup index
    train_keys = {canonical_gloss(r["gloss"]) for i, r in enumerate(rows) if i % 10 < 7}
    heldout = [r for i, r in enumerate(rows) if i % 10 >= 7]

    translator = ISLToEnglishTranslator.from_datasets(
        isl_csltr_mapping=CSLTR_MAPPING,
        allowed_csltr_keys=train_keys,
    )

    refs: list[str] = []
    hyps: list[str] = []
    examples = []
    for idx, r in enumerate(heldout):
        gloss_tokens = r["gloss"].split()
        obs = [
            SignObservation(index=j, status="recognized", candidates=[SignCandidate(token=tok, confidence=0.9)])
            for j, tok in enumerate(gloss_tokens)
        ]
        seq = RecognitionSequence(sequence_id=f"csltr-heldout-{idx}", target_language="en-IN", observations=obs)
        res = translator.translate(seq)
        refs.append(r["original_label"])
        hyps.append(res.english_text or "")
        if idx < 8:
            examples.append({
                "gloss": r["gloss"],
                "reference": r["original_label"],
                "hypothesis": res.english_text,
                "method": res.translation_method,
            })

    metrics = {
        "dataset": "isl_csltr/sentence_label_mapping.csv",
        "train_catalogue_size": len(train_keys),
        "heldout_eval_size": len(heldout),
        "heldout_bleu1": compute_bleu1(refs, hyps),
        "heldout_chrf": compute_chrf(refs, hyps),
        "sample_outputs": examples,
    }
    (OUT_DIR / "task_c_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
