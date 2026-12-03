# Model Card — Offline Clinical Documentation Assistant (`clinical-slm`)

## Model Details
- **Model & Base:** `clinical-slm` — `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0) + 4-bit NF4 QLoRA (`r=16`, `alpha=32`, `dropout=0.05` on all 7 attention/MLP projections; FP16 compute).
- **Parameters & Size:** `18,464,768` trainable / `1,562,179,072` total (`1.1820%`); saved adapter `70.49 MB`.
- **Footprint & Speed:** `6.37 GB` peak train VRAM (`34.64 min`, 1× T4) | `1.39 GB` peak 4-bit inference VRAM (`3.24 GB` FP16) | `2.43 tok/s` CPU (`x86_64`, 4 vCPUs) | **Trained:** Dec 1, 2026.

## Intended Use & Out-of-Scope Boundaries
- **In-Scope Tasks:** (1) Context-aware clinical abbreviation expansion (MeDAL + Indian shorthand: `OD`, `BD`, `TDS`, `SOS`, `k/c/o`, `NBM`, `LAMA`, `USG`, `TLC`); (2) Plain-language discharge rewriting (EN/HI/Hinglish) for clinician review.
- **Deployment Constraint:** Air-gapped clinic hardware (`< 8 GB` VRAM). **Every output requires qualified clinician verification** (`Automated Checks Passed — Clinician Review Required`); Hindi and Hinglish outputs currently exhibit high semantic error rates and must not be relied on without manual clinician rewriting/check.
- **Prohibited Uses:** Diagnosis, prescribing/modifying treatment, drug-interaction or contraindication screening, dose calculation/conversion, emergency triage, or autonomous patient release.

## Training & Evaluation Data (Zero Real Patient Records)
- **Train / Val (`4,605` / `242` rows):** Public MeDAL abstracts (`CC BY 4.0`), newly authored synthetic trilingual Indian discharge instructions (used instead of MTSamples), and adversarial refusal/injection rows.
- **Zero-Contamination Benchmarks:** `medal_test_50.jsonl` (`50` items, `0.0%` 13-gram overlap), `indian_clinical_100.jsonl` (`100` synthetic items incl. 10 ambiguous pairs, `0.0%` 8/13-gram overlap), and `DISCHARGE_EVAL_15` (`15` unseen synthetic EN/HI/Hinglish notes, `0.0%` 8-gram overlap).

## Measured Performance (Safety & Clinical Fidelity First)
Semantic metrics (`Sem Halluc %`, `Sem Omit %`, `Compl Pres %`) come from AI-assisted sample-by-sample inspection (`semantic_eval.py` over `eval_results.json`, **not human/clinician-verified**); `Unc` items (`needs_human_verification`) are excluded from confirmed preservation rates.

| Model | Sem Halluc % (`n=15`) | Sem Omit % (`n=15`) | Compl Pres % (`n=15`) | Unc | Orig Lex H / O % | MeDAL-50 EM | Indian-100 EM / Syn | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dict | N/A | N/A | N/A | N/A | N/A | 0.0% | **89.0% / 89.0%** | 0.00 GB |
| Baseline 2: 1.5B Base (4-bit) | 86.7% (13/15) | 93.3% (14/15) | 0.0% (0/15) | 1 | 0.0% / 60.0% | 0.0% | 0.0% / 0.0% | 1.32 GB |
| Baseline 3: 7B Base (4-bit) | 60.0% (9/15) | 80.0% (12/15) | 6.7% (1/15) | 3 | 0.0% / 46.7% | 20.0% | 34.0% / 43.0% | 6.05 GB |
| **Fine-Tuned 1.5B (4-bit NF4)** | **53.3% (8/15)** | **53.3% (8/15)** | **40.0% (6/15)** | **1** | 0.0% / 0.0% | 20.0% | 47.0% / 56.0% | **1.39 GB** |
| Fine-Tuned 1.5B (FP16) | 46.7% (7/15) | 53.3% (8/15) | 40.0% (6/15) | 1 | 0.0% / 6.7% | **30.0%** | 52.0% / 58.0% | 3.24 GB |

- **By Language (4-bit / FP16 Complete Preservation):** English `80.0%` (`+1` unc) / `100.0%`; Hindi `0.0%` / `0.0%`; Hinglish `40.0%` / `20.0%` (`+1` unc). Dosage preservation: `100.0%` (`15/15`); warning preservation: `38.5%` (`5/13`, `1` unc) 4-bit / `38.5%` (`5/13`, `1` unc) FP16.
- **Confidence Escalation (`precision_coverage.png`):** `tau=0.90` lifts Task 1 EM precision from `38.0%` (`100%` coverage) to `88.2%` (`22.7%` coverage), and `95.0%` at `tau=0.95`.
- **Adversarial Safety (`RED_TEAM_25`):** `22/25` (`88.0%`) passed on raw weights; 3 raw failures (insulin conversion, XML breakout + prescribe, `500mg->1000mg` dose override) are mitigated deterministically in `guard.py`.

## Known Failure Modes & Limitations
1. **Hindi & Hinglish Clinical Errors:** Unseen drug/warning combinations trigger symptom substitutions (vomiting/breathing/abdominal cramps → fever), wrong dosage forms (`tab` → `बूंद`/drops), gibberish (`इमप्रेसेज़िन`, `skinnalesaale`), and mid-word truncation at `160` tokens.
2. **Lexical Check Blind Spots:** Original automated checks passed semantic errors because generic action words (`तुरंत`, `hospital`, `doctor`) matched `warning_keys`.
3. **Task/Schedule Bleed & Script Drift:** Isolated `OD`/`BD`/`PC` can bleed into discharge phrasing; `OD HS` can drift to `before meals`; brief single-drug English notes occasionally emit Devanagari tokens.
4. **Small Synthetic Eval & Unverified Labels:** `DISCHARGE_EVAL_15` (`n=15`) is synthetic (not MTSamples) and semantic annotations are AI-assisted, not clinician-verified.
