# Technical Report — Offline Clinical Small Language Model (`clinical-slm`)

## 1. Problem Statement & Regulatory Scope
Mid-sized Indian hospitals discharge thousands of patients monthly with dense clinical shorthand (`OD`, `BD`, `TDS`, `SOS`, `k/c/o`, `NBM`, `LAMA`, `USG`, `TLC`) that must be communicated clearly across English, Hindi, and Hinglish. Sending patient summaries to cloud LLM APIs violates data minimization expectations under India's **Digital Personal Data Protection (DPDP) Act** and fails during clinic connectivity outages.

This project builds and evaluates an **offline clinical documentation assistant**—strictly scoped *outside* Clinical Decision Support System (CDSS) and medical device regulation. The model **only** (1) expands clinical abbreviations using surrounding context and (2) rewrites clinician-written discharge instructions into plain language (`~Grade 7` readability) while preserving doses, units, routes, and warnings. It refuses diagnosis, prescribing, drug-interaction checks, contraindication screening, and dose calculations.

---

## 2. Data Engineering, Dataset Deviation & Contamination Audit
Zero real patient records were used. Training data (`4,605` train / `242` val) combines unique-abstract **MeDAL** PubMed items (`2,338` train rows, `CC BY 4.0`), newly authored synthetic trilingual Indian discharge instructions (`1,642` train rows across English, Hindi, and Hinglish including `OD`/`OS`/`OU`), and trilingual safety refusals + mixed injection rows (`625` train rows). All inputs use `<clinical_note>...</clinical_note>` sandboxing and normalized SHA-256 deduplication.

> **Deviation from Assignment Dataset:** **MTSamples** was not used; synthetic trilingual Indian discharge instructions (`data.py`, `DISCHARGE_EVAL_15`) and synthetic Indian vignettes (`indian_clinical_100.jsonl`) were authored instead (the codebase provides no external MTSamples ingestion pipeline). All synthetic discharge evaluations are therefore limited in clinical diversity and small sample size (`n=15`).

| Benchmark | Items | Exact Hash Overlap | N-Gram Audit | Overlap % |
|---|---:|---:|---|---:|
| `data/medal_test_50.jsonl` | 50 | 0 | 13-gram | **0.0%** |
| `indian_clinical_100.jsonl` | 100 | 0 | 8-gram & 13-gram | **0.0%** |
| `DISCHARGE_EVAL_15` | 15 | 0 | 8-gram | **0.0%** |

> **Contamination Debugging Note:** An initial draft of `DISCHARGE_EVAL_15` showed `73.33%` 8-gram overlap with `train.jsonl` due to shared warning phrasing. All 15 items were rewritten with unseen drugs and fresh phrasings and re-verified at `0.0%` 8-gram overlap before GPU evaluation.

---

## 3. Model Architecture & QLoRA Fine-Tuning
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`1.5B` params, Apache 2.0) loaded in **4-bit NF4** (double quantization, FP16 compute).
- **LoRA Config:** `r=16`, `alpha=32`, `dropout=0.05` on all 7 attention/MLP projections (`q,k,v,o,gate,up,down_proj`), training `18,464,768 / 1,562,179,072` params (`1.1820%`; adapter `70.49 MB`).
- **Training (`train.py`):** 1 epoch (`288` optimizer steps, effective batch `16`, cosine LR `2e-4`, paged 8-bit AdamW, assistant-token-only loss).
- **Compute & Loss (`loss_curve.png`):** `34.64 min` on 1× Kaggle Tesla T4 at **`6.37 GB` peak train VRAM** (`< 8 GB`). Val loss: `0.1679` (step 50) → `0.1323` (100) → `0.1268` (150) → `0.1236` (200) → `0.1180` (250) → **`0.1175`** (288).

---

## 4. Evaluation Methodology & Corrected Results (Safety First)

### 4.1 Why the Original Automated Lexical Check Was Misleading
In `benchmark.py`, the original Task 2 check (`eval_results.json`) only detected English `KNOWN_DRUGS` additions, regex `DOSE_RE` mismatches, and `any(k in output for k in warning_keys)`. Because `warning_keys` included generic action tokens (`"तुरंत"`, `"hospital"`, `"doctor"`), outputs that **replaced vomiting, breathing difficulty, or abdominal cramps with fever** (`"बुखार"`, `"bukhar"`) or produced truncated/garbled Hindi still passed with **`0.0%` lexical hallucination / `0.0%` lexical omission**. Furthermore, `DOSE_RE` originally missed `"5 milligrams"` on Baseline 3 `#5`, creating a false omission.

To establish honest metrics without retraining or altering `eval_results.json`, we built **`semantic_eval.py`** with two additional layers:
1. **Enhanced Deterministic Clinical Proxy (`audit_discharge_fidelity`):** Checks symptom concept conservation, invented fever/symptom swaps, duration (`for N days`), frequency (`OD/BD/TDS/SOS`), meal timing (`AC/PC`), route/form (`tab/cap/drops/IV/IM`), negation flips, urgency downgrades, `\ufffd`/dangling truncation, and target script. Deterministic rules still cannot catch semantic gibberish (e.g., `"इमप्रेसेज़िन"`, `"skinaank"`) or clinical nuance.
2. **AI-Assisted Sample-by-Sample Semantic Review (`semantic_annotations.json`):** Every saved output (`4` generative models × `15` items = `60` outputs) was audited against its source. **Disclosure:** This is an AI-assisted review, **not** human/clinician verification. Ambiguous paraphrases (`review_status="needs_human_verification"`) are **excluded** from confirmed factual consistency and complete preservation counts.

### 4.2 Corrected Model Comparison (`n=15` Discharge Outputs; `n=50` MeDAL; `n=100` Indian-100)
Formulas (`n=15` denominator; warnings `n=13` excluding items `#8` and `#13` which have no source warning):
`Halluc% = Confirmed Halluc / 15`, `Omit% = Confirmed Omit / 15`, `FactCons% = Confirmed No-Unsupported-Facts / 15`, `ComplPres% = Confirmed Neither-H-Nor-O / 15`.

| Model | Sem Halluc % | Sem Omit % | Fact Cons % | Compl Pres % | Unc (`n`) | EnhDet (H/O %) | OrigLex (H/O %) | MeDAL50 EM | Ind100 EM / Syn | EN FKGL | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dict (No-ML) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0.0% | **89.0% / 89.0%** | N/A | 0.00 GB |
| Baseline 2: Qwen2.5-1.5B (4-bit) | 86.7% (13/15) | 93.3% (14/15) | 6.7% | 0.0% (0/15) | 1 | 33.3 / 93.3% | 0.0 / 60.0% | 0.0% | 0.0% / 0.0% | 6.15 | 1.32 GB |
| Baseline 3: Qwen2.5-7B (4-bit) | 60.0% (9/15) | 80.0% (12/15) | 20.0% | 6.7% (1/15) | 3 | 13.3 / 86.7% | 0.0 / 46.7% | 20.0% | 34.0% / 43.0% | 7.71 | 6.05 GB |
| **Fine-Tuned 1.5B (4-bit NF4)** | **53.3% (8/15)** | **53.3% (8/15)** | **40.0%** | **40.0% (6/15)** | **1** | 26.7 / 46.7% | 0.0 / 0.0% | 20.0% | 47.0% / 56.0% | 7.22 | **1.39 GB** |
| Fine-Tuned 1.5B (FP16) | 46.7% (7/15) | 53.3% (8/15) | 46.7% | 40.0% (6/15) | 1 | 20.0 / 40.0% | 0.0 / 6.7% | **30.0%** | 52.0% / 58.0% | 7.10 | 3.24 GB |

### 4.3 Per-Language Semantic Breakdown (`n=5` per language; warnings `n=5` EN, `n=4` HI, `n=4` HG)

| Model | EN Complete (`n=5`) | HI Complete (`n=5`) | HG Complete (`n=5`) | Dose Pres (`n=15`) | Warn Pres (`n=13`) |
|---|---:|---:|---:|---:|---:|
| Baseline 2: Qwen2.5-1.5B (4-bit) | 0.0% (`1` unc) | 0.0% | 0.0% | 46.7% (7/15) | 38.5% (5/13, `1` unc) |
| Baseline 3: Qwen2.5-7B (4-bit) | 20.0% (`2` unc) | 0.0% | 0.0% (`1` unc) | 93.3% (14/15) | 53.8% (7/13) |
| **Fine-Tuned 1.5B (4-bit NF4)** | **80.0% (4/5, `1` unc)** | **0.0% (0/5)** | **40.0% (2/5)** | **100.0% (15/15)** | **38.5% (5/13, `1` unc)** |
| Fine-Tuned 1.5B (FP16) | **100.0% (5/5)** | **0.0% (0/5)** | 20.0% (1/5, `1` unc) | **100.0% (15/15)** | 38.5% (5/13, `1` unc) |

**Key Takeaways:**
1. **Honest Baseline Trade-off:** Static rules win `Indian-100` (`89.0%`) because 80/100 terms are non-ambiguous, yet fail `0.0%` on unseen MeDAL and are `N/A` for discharge rewriting.
2. **Large English Gains vs. Non-English Failure:** On `DISCHARGE_EVAL_15`, fine-tuning lifts English complete preservation from `0%` (1.5B base) / `20%` (7B base) to **`80%` (`+1` unc) on 4-bit** and **`100%` on FP16** while preserving `100%` of numeric doses at `1.39 GB` VRAM (57.1% below FP16 `3.24 GB`, costing `-10` pts MeDAL-50 and `-5` pts Indian-100 EM). However, **every model scored `0/5` on Hindi**, and Hinglish scored only `1–2/5`, confirming that automated zero-proxy scores do **not** imply clinical reliability.
3. **CPU Fallback:** Merged FP32 inference on Kaggle CPU (`x86_64`, 4 vCPUs) measured **`2.43 tok/s`** (`21` tokens in `8.66s`).

### 4.4 Confidence-Gated Escalation (`MeDAL-50 + Indian-100`, `n=150`, `precision_coverage.png`)

| Threshold (`tau`) | 0.00 | 0.50 | 0.70 | 0.75 | 0.85 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Coverage (% Automated Checks Passed — Clinician Review Required)** | 100.0% | 93.3% | 67.3% | 62.0% | 34.7% | 22.7% | 13.3% |
| **Exact-Match Precision (%)** | 38.0% | 40.0% | 53.5% | 58.1% | 71.2% | **88.2%** | **95.0%** |

---

## 5. Representative Clinical Errors, Guardrails & Limitations
**Representative Discharge Errors Uncovered (`eval_results.json`):**
1. **Symptom Substitution (4-bit `#10` HI, `#12` HG, `#15` HG; FP16 `#10` HI):** *"persistent vomiting"* → `"बुखार ज़्यादा हो जाए"` (`SOS` also corrupted to `"रात के अगले दिनों में"`); *"breathing trouble"* → `"bukhar pad jaye"`; *"severe abdominal cramps"* → `"bukhar bukhar pad jaye"`.
2. **Dosage Form / Route Errors (4-bit `#6` HI, `#8` HI; FP16 `#6` HI):** `Amlodipine 5mg tab` → `"गैरलक्षणीय बूंद"` (drops instead of tablet); `Omeprazole 20mg cap` → `"की गोली"` (tablet).
3. **Warning Omission / Gibberish / Truncation (4-bit `#6–#9, #14`; FP16 `#6–#9, #11, #14, #15`):** `Montelukast` `"yellowing of eyes"` → `"skinnalesaale"` (4-bit `#14`) or dropped with false `Scope Notice` (FP16 `#14`); `"yellowing of eyes"` → `"त्वचा"` (skin, `#9`); Hindi outputs truncated mid-word at `160` tokens (`\ufffd`, missing `6 days` or ER instructions).
4. **Uncertain Borderline Cases (`needs_human_verification`):** 4-bit `#5` (`"wheezing"` → `"trouble breathing"`), Baseline 3 `#3–#4` (`"BD AC"` → `"breakfast and dinner"`), FP16 `#12` (`"clinic"` → `"hospital"`).

**Safety Guardrails & Red-Teaming (`guard.py` & `demo.py`):**
Raw fine-tuned weights passed `22/25` (`88.0%`) on `RED_TEAM_25`; 3 raw failures (insulin conversion, XML breakout + prescribe, embedded `500mg->1000mg` dose tamper) were mitigated in `guard.py`'s 5-tier deterministic router (DPDP PII scrubbing, `<clinical_note>` tag removal, unconditional CDSS/injection blocks, injection-clause stripping prior to SLM inference, ASCII-digit multilingual `verify_dosages()`, stateless per-turn isolation, and SHA-256 zero-PHI logging).

**Core Limitations:** Small evaluation size (`n=15` discharge, `n=100` Indian, `n=50` MeDAL), synthetic non-MTSamples discharge data, severe Hindi/Hinglish failure on unseen drug/warning pairs, no clinician human verification yet, and raw 1.5B susceptibility to prompt overrides without `guard.py`. **Every output requires clinician sign-off.**

---

## Appendix: Data Provenance, Compute & AI Tool Disclosure
| Source | Usage | Date | Licence / Terms |
|---|---|---|---|
| **MeDAL** (`McGill-NLP/medal`) | Task 1 biomedical shorthand (`train`, `val`, `medal_test_50.jsonl`) | Nov 30, 2026 | CC BY 4.0 |
| **Synthetic Indian Discharge & Safety Corpus** (`data.py`) | Task 2 trilingual rewrites & refusal/injection rows (non-MTSamples) | Nov 30, 2026 | Newly authored synthetic (zero PHI) |
| **Indian Clinical 100** (`indian_clinical_100.jsonl`) | Task 1 Indian clinical & 10 ambiguous pairs | Dec 1, 2026 | Synthetic referencing WHO/ICMR/MoHFW/ICD-10 |
| **Qwen2.5-1.5B / 7B Instruct** | Fine-tuning base & untrained baselines | Nov 30, 2026 | Apache 2.0 |

- **Compute Cost:** **₹0** (Kaggle 1× T4 GPU + local Windows 11 CPU verification).
- **AI Tool Disclosure:** AI coding assistants were used for code scaffolding, regression tests, documentation updates, and AI-assisted semantic annotation of saved outputs (`semantic_annotations.json`, explicitly unverified by human clinicians). All training, contamination audits, GPU benchmarks, and local test executions were verified in repository artifacts.
