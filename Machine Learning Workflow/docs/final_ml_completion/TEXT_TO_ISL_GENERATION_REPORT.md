# Task D — English Text-to-ISL Generation Report

**Status:** **COMPLETE WITH LIMITATIONS** (English-to-ISL grammatical conversion, 363-word lexicon verification, 49-class 24-bin skeletal landmark prototypes, and 2D preview rendering implemented and tested; human ISL expert evaluation of generated sign motion remains pending).
**Module:** [text_to_isl.py](../../signbridge_ml/generation/text_to_isl.py)
**Prototypes Artifact:** [task_d_sign_prototypes.npz](../../models/task_d_sign_prototypes.npz)
**Metrics:** [task_d_e_metrics.json](../../evaluation/task_d_e_metrics.json)
**Tests:** [test_task_d_e_generation.py](../../tests/test_consolidated_ml.py)

---

## 1. Architecture

1. **Linguistic Conversion (`EnglishToISLGenerator`):**
   - Drops English-only articles/copulas/auxiliaries (`a`, `an`, `the`, `is`, `are`, `am`, `do`, `does`, etc.) and lemmatizes common inflections.
   - Reorders declarative SVO clauses to ISL SOV (`Mother cooks food` → `MOTHER FOOD COOK`).
   - Moves WH-words and negations to sentence-final position and assigns `non_manual_marker` (`wh_question`, `polar_question`, `negation`, `neutral`).
2. **Lexicon & Unsupported Vocabulary:**
   - Checks generated glosses against a `363`-word lexicon built from `amrita_slr`, `isl_csltr`, and `islvt`.
   - Unsupported words are explicitly returned in `unsupported_vocabulary` with fingerspelling fallback metadata (`fingerspell_fallback`).
3. **Visual Sign Representation (`SignPrototypeLibrary` + `render_preview_frames`):**
   - Stores `49` data-driven 24-bin landmark prototypes computed from Amrita `train` only (`task_d_sign_prototypes.npz`) and renders 2D skeletal keyframe previews via OpenCV.

---

## 2. Held-Out Evaluation (`isl_csltr`, `N=30` unseen sentences)

| Metric | Value |
|---|---:|
| Lexicon Size | `363` |
| Amrita Prototype Classes | `49` |
| Held-Out Gloss BLEU-1 | `0.8824` |
| Held-Out Gloss chrF | `0.8321` |
