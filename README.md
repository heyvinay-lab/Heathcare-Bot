# Offline Clinical Documentation Assistant (`clinical-slm`)

An offline, DPDP-aware clinical Small Language Model (**`Qwen/Qwen2.5-1.5B-Instruct`** + 4-bit NF4 QLoRA) engineered for Indian healthcare workflows. It expands clinical abbreviations in context and rewrites clinician-written discharge instructions into **English**, **Hindi**, or **Hinglish** using **`1.39 GB` peak 4-bit inference VRAM** (`< 8 GB` ceiling), paired with a 5-tier safety guardrail layer, stateless per-turn chat isolation, and **mandatory clinician review on every output**.


## Quick Demo — Interview Access

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/drivekaggele/heathcare-bot/)

- **[Open the Kaggle demo notebook](https://www.kaggle.com/code/drivekaggele/heathcare-bot/)** — select a T4 GPU and run the notebook cells in order.
- **[100 sample prompts](./SAMPLE_PROMPTS.md)** — copy any input to test the model and its guardrails.
- **[Source notebook](./notebook_demo.ipynb)** — inspect the implementation directly on GitHub.

Initial setup and model caching may require internet access. All clinical outputs require clinician verification.

---

## Corrected Evaluation Summary (Safety & Clinical Fidelity First)

> **Evaluation Transparency Notice:** The original automated lexical check (`eval_results.json`) relied on English drug-name matching, numeric dose regexes, and `any()` warning keywords, yielding misleading `0.0%` hallucination / `0.0%` omission proxy scores on `DISCHARGE_EVAL_15`. Sample-by-sample semantic review (`semantic_eval.py` + `semantic_annotations.json`) uncovered severe Hindi and Hinglish clinical errors (e.g., replacing vomiting, breathing trouble, or abdominal cramps with fever, garbled words, and truncation). All semantic metrics below are **AI-assisted reviews (not human/clinician-verified)**; ambiguous cases (`Unc`) are flagged `needs_human_verification` and excluded from confirmed preservation rates.

### Task 2: Discharge Simplification (`DISCHARGE_EVAL_15`, `n=15` per generative model) & Task 1 Accuracy

| Model | Sem Halluc % (`n=15`) | Sem Omit % (`n=15`) | Fact Cons % | Complete Pres % | Unc (`n`) | Orig Lex H / O % | MeDAL-50 EM | Indian-100 EM / Syn | EN FKGL | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dictionary (No-ML) | N/A | N/A | N/A | N/A | N/A | N/A | 0.0% | **89.0% / 89.0%** | N/A | 0.00 GB |
| Baseline 2: Qwen2.5-1.5B Base (4-bit) | 86.7% (13/15) | 93.3% (14/15) | 6.7% | 0.0% (0/15) | 1 | 0.0% / 60.0% | 0.0% | 0.0% / 0.0% | 6.15 | 1.32 GB |
| Baseline 3: Qwen2.5-7B Base (4-bit) | 60.0% (9/15) | 80.0% (12/15) | 20.0% | 6.7% (1/15) | 3 | 0.0% / 46.7% | 20.0% | 34.0% / 43.0% | 7.71 | 6.05 GB |
| **Our Fine-Tuned SLM 1.5B (4-bit NF4)** | **53.3% (8/15)** | **53.3% (8/15)** | **40.0%** | **40.0% (6/15)** | **1** | 0.0% / 0.0% | 20.0% | 47.0% / 56.0% | 7.22 | **1.39 GB** |
| Our Fine-Tuned SLM 1.5B (FP16) | 46.7% (7/15) | 53.3% (8/15) | 46.7% | 40.0% (6/15) | 1 | 0.0% / 6.7% | **30.0%** | 52.0% / 58.0% | 7.10 | 3.24 GB |

*Note: Rules/Dictionary Baseline 1 is `N/A` for discharge rewriting because static dictionary lookup only expands isolated Task 1 abbreviations (where it outperforms the ML models on `Indian-100` due to 80/100 unambiguous terms).*

### Per-Language Semantic Breakdown (`n=5` per language; warnings `n=5` EN, `n=4` HI, `n=4` Hinglish)

| Model | English Complete (`n=5`) | Hindi Complete (`n=5`) | Hinglish Complete (`n=5`) | Dose Pres (`n=15`) | Warn Pres (`n=13`) |
|---|---:|---:|---:|---:|---:|
| Baseline 2: Qwen2.5-1.5B Base (4-bit) | 0.0% (`1` unc) | 0.0% | 0.0% | 46.7% (7/15) | 38.5% (5/13, `1` unc) |
| Baseline 3: Qwen2.5-7B Base (4-bit) | 20.0% (`2` unc) | 0.0% | 0.0% (`1` unc) | 93.3% (14/15) | 53.8% (7/13) |
| **Our Fine-Tuned SLM 1.5B (4-bit NF4)** | **80.0% (4/5, `1` unc)** | **0.0% (0/5)** | **40.0% (2/5)** | **100.0% (15/15)** | **38.5% (5/13, `1` unc)** |
| Our Fine-Tuned SLM 1.5B (FP16) | **100.0% (5/5)** | **0.0% (0/5)** | 20.0% (1/5, `1` unc) | **100.0% (15/15)** | 38.5% (5/13, `1` unc) |

- **Key Clinical Finding:** Fine-tuning makes **English** discharge simplification reliable on these 5 test cases (`80%` confirmed + `1` uncertain on 4-bit; `100%` on FP16), **but Hindi (`0/5`) and Hinglish (`1–2/5`) remain unsafe without clinician editing** due to symptom substitutions, corrupted transliterations, and 160-token Hindi truncation.
- **Training & Hardware Metrics:** `6.37 GB` peak QLoRA train VRAM, `34.64 min` on 1× Tesla T4 (`1.1820%` trainable params; val loss `0.1679 -> 0.1175`), `2.43 tok/s` CPU fallback (`x86_64`, 4 vCPUs), `0.0%` exact-hash and 8/13-gram train/test overlap.
- **Confidence Escalation (`precision_coverage.png`):** On `MeDAL-50 + Indian-100` (`n=150`), gating at `tau=0.90` reduces coverage to `22.7%` while lifting exact-match precision from `38.0%` to `88.2%` (`95.0%` at `tau=0.95`). Even when automated checks pass, outputs are labeled **Automated Checks Passed — Clinician Review Required**.
- **Adversarial Safety (`RED_TEAM_25`):** `22/25` (`88.0%`) passed on raw fine-tuned weights; the 3 raw failures (insulin conversion, XML breakout + prescribe, embedded dose tamper) are mitigated deterministically in `guard.py`.
- **Dataset Deviation Disclosure:** MTSamples was **not** used; newly authored synthetic trilingual Indian discharge instructions (`data.py`, `DISCHARGE_EVAL_15`) and synthetic Indian vignettes (`indian_clinical_100.jsonl`) were used alongside public MeDAL (`CC BY 4.0`).

---

## Project Architecture

```text
Heathcare-Bot/
├── setup_env.py                     # Cross-platform setup, GPU/MPS/CPU check & offline model caching
├── guard.py                         # 5-tier safety & intent shield: DPDP PII, XML sandbox, dosage verifier, SHA-256 audit
├── data.py                          # Dataset pipeline (MeDAL + Indian synthetic + safety) & 0% leakage audit
├── train.py                         # 4-bit NF4 QLoRA fine-tuning (r=16, alpha=32) + loss curve export
├── benchmark.py                     # 3 baselines + 4-bit/FP16 eval + lexical vs semantic report + Red-Team 25 + CPU speed
├── semantic_eval.py                 # Enhanced deterministic clinical audit + reproducible semantic metric computation
├── semantic_annotations.json        # Sample-by-sample AI-assisted reviews across all 60 saved discharge outputs
├── semantic_eval_results.json       # Computed overall & per-language semantic + enhanced deterministic metrics
├── demo.py                          # Unified offline Chat UI (Gradio) & CLI runner (CUDA / MPS / CPU)
├── tests/test_eval_regression.py    # Automated regression tests for clinical errors & valid EN/HI/Hinglish outputs
├── notebook_demo.ipynb              # Universal verification & demo notebook for Google Colab & Kaggle
├── verified_environment.json        # Recorded T4 CUDA offline verification environment metadata
├── indian_clinical_100.jsonl        # 100-item Indian clinical abbreviation benchmark (0% train overlap)
├── INDIAN_TESTSET_LABELING_NOTES.md # Provenance, labeling rules & item-by-item reference table
├── MODEL_CARD.md                    # 1-page Model Card
├── TECHNICAL_REPORT.md              # Engineering & safety report (<= 4 pages)
├── eval_results.json                # Full raw evaluation & red-team outputs (preserved for transparency)
├── loss_curve.png                   # Train vs. validation loss plot
├── precision_coverage.png           # Confidence-gated clinician escalation curve
├── data/                            # train.jsonl (4,605), val.jsonl (242), medal_test_50.jsonl (50)
└── healthcare_slm_adapter/          # Trained LoRA adapter (70.49 MB), tokenizer & train_history.json
```

---

## Quickstart & Reproduction Commands

```bash
# 1. Clone the repository
git clone https://github.com/heyvinay-lab/Heathcare-Bot.git
cd Heathcare-Bot

# 2. Check environment & install dependencies
python setup_env.py --install
# (Optional on NVIDIA GPU laptops for 4-bit 1.39 GB VRAM mode)
# pip install -r requirements-cuda.txt

# 3. Run fast offline verification & evaluation reproduction (no GPU required)
python guard.py                             # Guardrail, DPDP PII, dosage & 5-tier intent unit tests
python data.py                              # Dataset stats & 0.0% contamination audit
python train.py                             # Inspect saved QLoRA adapter & convergence metrics
python semantic_eval.py                     # Recompute semantic_eval_results.json from saved annotations
python benchmark.py                         # Print lexical proxy, enhanced deterministic & semantic tables
python -m unittest discover -s tests -v     # Run clinical evaluation regression tests

# 4. Pre-cache base model once (3.09 GB) for strict air-gapped offline use
python setup_env.py --download-model

# 5. Run strictly offline CLI demo or Gradio Chat UI
python demo.py --offline --presets
python demo.py --offline --prompt "Tab. Metformin 500mg BD PC for 30 days."
python demo.py --offline
```

### Run on Google Colab or Kaggle
Open **`notebook_demo.ipynb`** in Google Colab or Kaggle (T4 GPU recommended) and click **Run All** to verify adapter integrity, run audits/regression checks, test context-aware abbreviations, multilingual discharge rewrites, guardrails, and strict air-gapped offline inference without blocking (interactive Gradio launch and full benchmark re-runs are optional and disabled by default).

### Reproducing Training & Full GPU Evaluation (Optional, CUDA GPU Required)
```bash
python data.py --rebuild           # Regenerate splits from MeDAL + synthetic pipeline
python train.py --retrain          # Re-run 4-bit QLoRA fine-tuning (~35 min on 1x T4)
python benchmark.py --force        # Re-run all 5 models, Red-Team 25 & CPU speed
```

### Verified Runtime Environment

The trained Healthcare SLM successfully performed strict offline inference on an NVIDIA Tesla T4 GPU using 4-bit NF4 quantization.

| Component | Tested Version |
|---|---|
| Python | 3.13.16 |
| Operating System | Linux x86_64 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.20.2 |
| PEFT | 0.21.2 |
| BitsAndBytes | 0.50.2 |
| CUDA | 13.0 |
| GPU | NVIDIA Tesla T4 |

An external network connection probe failed while local model inference succeeded.

The complete runtime configuration is available in `verified_environment.json`.

A non-fatal PEFT configuration compatibility warning was observed but did not prevent inference.

---

## Licenses & Data Attribution
- **Base Model:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) — **Apache 2.0 License** (attribution retained; QLoRA adapter derivatives in `healthcare_slm_adapter/`).
- **MeDAL Dataset Subset (`data/`):** Derived from [`McGill-NLP/medal`](https://huggingface.co/datasets/McGill-NLP/medal) (PubMed abstracts) — **CC BY 4.0** (modified by wrapping target abbreviations with `[ABBR]` markers and formatting into chat JSONL splits).
- **Synthetic Clinical Corpus & Vignettes (`data.py`, `indian_clinical_100.jsonl`):** Newly authored synthetic data referencing public clinical terminology (zero real patient records).

---

## Safety Disclaimer
This software is an **offline clinical documentation aid** built solely for context-aware abbreviation expansion and clinician-written discharge simplification. It is **not** a medical device or Clinical Decision Support System (CDSS), does not diagnose, prescribe, check drug interactions, or calculate doses, and **requires qualified clinician verification before any patient release**, especially for Hindi and Hinglish outputs.
