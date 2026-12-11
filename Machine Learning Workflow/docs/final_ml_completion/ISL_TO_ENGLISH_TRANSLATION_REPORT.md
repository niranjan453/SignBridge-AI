# Task C — Natural ISL-to-English Translation Report

**Status:** **COMPLETE WITH LIMITATIONS** (uncertainty-preserving gloss-to-English translator implemented and evaluated on held-out `isl_csltr` pairs; real expert human evaluation and continuous end-to-end video-to-sentence evaluation remain blocked by lack of aligned continuous recordings).
**Module:** [isl_translator.py](../../signbridge_ml/translation/isl_translator.py)
**Evaluation Script:** [evaluate_task_c_translation.py](../../scripts/evaluate_task_c_translation.py)
**Metrics:** [task_c_metrics.json](../../evaluation/task_c_metrics.json)
**Tests:** [test_task_c_translation.py](../../tests/test_consolidated_ml.py)

---

## 1. Architecture & Uncertainty Contract

`ISLToEnglishTranslator` accepts Task A's `RecognitionSequence` and optional `NonManualSignals`:
1. **Separate Confidences:** Keeps `recognition_confidence` strictly distinct from `translation_confidence`.
2. **Incomplete/Unknown Guard:** If any segment is `unknown` or `missing`, withholds fluent sentence generation (`partial_uncertainty_preserved`), retains `[UNKNOWN]`/`[MISSING]` placeholders, and sets `uncertainty_preserved=True`.
3. **Verified Parallel Retrieval:** Uses `islvt/retrieval_index.csv` (`78` pairs) and `isl_csltr/sentence_label_mapping.csv` (`72` train pairs) only for exact canonical gloss matches.
4. **ISL-to-English Linguistic Reconstruction:** Reconstructs SVO from ISL SOV (`MOTHER FOOD COOK` → `Mother cooks food.`), inserts copulas (`THIS PLACE BEAUTIFUL` → `This place is beautiful.`), and handles WH-final and negation-final structures.

---

## 2. Held-Out Evaluation (`isl_csltr`, `N=30` unseen sentences)

| Metric | Value |
|---|---:|
| Train Catalogue Size | `72` |
| Held-Out Evaluation Size | `30` |
| Held-Out BLEU-1 | `0.7727` |
| Held-Out chrF | `0.7988` |

---

## 3. ISL Expert Evaluation Protocol (Required Before Production)

1. Sample 30+ continuous ISL videos across >=3 adult signers.
2. Blind-rate translator outputs on a 1–5 scale for: (a) meaning preservation, (b) grammaticality, (c) non-manual cue fidelity, and (d) absence of hallucinated content on ambiguous segments.
3. Require >= 4.0 mean adequacy and 0% unflagged hallucinations before production promotion.
