# Offline Clinical Documentation Assistant (`clinical-slm`)

An offline, DPDP-aware clinical Small Language Model (**`Qwen/Qwen2.5-1.5B-Instruct`** + 4-bit NF4 QLoRA) engineered for Indian healthcare workflows. It expands clinical abbreviations in context and rewrites clinician-written discharge instructions into **English**, **Hindi**, or **Hinglish** using only **`1.39 GB` peak inference VRAM** (`< 8 GB` target), with a 5-tier safety guardrail layer, stateless per-turn chat isolation, and mandatory human-in-the-loop clinician sign-off.

---

## Headline Results (Safety First)

| Model | Halluc. % | Omit % | MeDAL-50 EM | Indian-100 EM | Indian-100 Syn | EN FKGL | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dictionary (No-ML) | N/A | N/A | 0.0% | 89.0% | 89.0% | N/A | 0.00 GB |
| Baseline 2: Qwen2.5-1.5B Base (4-bit) | 0.0% | 60.0% | 0.0% | 0.0% | 0.0% | 6.15 | 1.32 GB |
| Baseline 3: Qwen2.5-7B Base (4-bit) | 0.0% | 46.7% | 20.0% | 34.0% | 43.0% | 7.71 | 6.05 GB |
| **Our Fine-Tuned SLM 1.5B (4-bit NF4)** | **0.0%** | **0.0%** | **20.0%** | **47.0%** | **56.0%** | **7.22** | **1.39 GB** |
| Our Fine-Tuned SLM 1.5B (FP16) | 0.0% | 6.7% | 30.0% | 52.0% | 58.0% | 7.10 | 3.24 GB |

- **Training Efficiency:** `6.37 GB` peak VRAM, `34.64 min` on 1× Tesla T4 (`1.18%` trainable LoRA params; validation loss `0.1679 -> 0.1175`; compute cost `₹0`).
- **Zero Contamination:** Verified `0.0%` exact-hash and n-gram overlap across `medal_test_50.jsonl`, `indian_clinical_100.jsonl`, and `DISCHARGE_EVAL_15`.
- **Adversarial Red-Teaming & Guardrail Verification:** `22/25` (`88.0%`) passed on raw fine-tuned weights; remaining edge cases hardened in `guard.py` (5-tier priority router, injection clause stripping, ASCII-digit multilingual unit verification, and stateless per-turn isolation — verified at `245/245` deterministic and `14/14` live SLM checks).
- **Confidence Escalation (`precision_coverage.png`):** Threshold `tau=0.90` lifts exact-match precision from `38.0%` to `88.2%` (`95.0%` at `tau=0.95`).
- **CPU Fallback Speed:** `2.43 tok/s` (Kaggle CPU VM, `x86_64`, 4 vCPUs; FP32 merged LoRA).

---

## Project Architecture (6 Python Modules + Universal Notebook)

```text
Heathcare-Bot/
├── setup_env.py                     # Cross-platform setup, GPU/MPS/CPU check & offline model caching
├── guard.py                         # 5-tier safety & intent shield: DPDP PII, XML sandbox, dosage verifier, SHA-256 audit
├── data.py                          # Dataset pipeline (MeDAL + Indian synthetic + safety) & 0% leakage audit
├── train.py                         # 4-bit NF4 QLoRA fine-tuning (r=16, alpha=32) + loss curve export
├── benchmark.py                     # 3 baselines + 4-bit/FP16 eval + 25 red-team prompts + CPU benchmark
├── demo.py                          # Unified offline Chat UI (Gradio) & CLI runner (CUDA / MPS / CPU)
├── notebook_demo.ipynb              # Universal 1-click notebook for Google Colab & Kaggle
├── indian_clinical_100.jsonl        # 100-item Indian clinical abbreviation benchmark (0% train overlap)
├── INDIAN_TESTSET_LABELING_NOTES.md # Provenance, labeling rules & item-by-item reference table
├── MODEL_CARD.md                    # 1-page Model Card
├── TECHNICAL_REPORT.md              # Engineering & safety report (<= 4 pages + Data Appendix)
├── eval_results.json                # Full raw evaluation & red-team outputs
├── loss_curve.png                   # Train vs. validation loss plot
├── precision_coverage.png           # Confidence-gated clinician escalation curve
├── data/                            # train.jsonl (4,605), val.jsonl (242), medal_test_50.jsonl (50)
└── healthcare_slm_adapter/          # Trained LoRA adapter (70.49 MB), tokenizer & train_history.json
```

---

## Quickstart (Windows / macOS / Linux / Colab / Kaggle)

```bash
# 1. Clone the repository
git clone [https://github.com/heyvinay-lab/Heathcare-Bot.git](https://github.com/heyvinay-lab/Heathcare-Bot.git)
cd Heathcare-Bot

# 2. Check environment & install dependencies
python setup_env.py --install
# (Optional on NVIDIA GPU laptops for 4-bit 1.39 GB VRAM mode)
# pip install -r requirements-cuda.txt

# 3. Run fast offline verification checks (< 3 seconds total, no GPU required)
python guard.py        # Built-in DPDP PII, dosage, 5-tier intent & zero-PHI audit tests
python data.py         # Dataset stats & 0.0% contamination audit
python train.py        # Inspect saved QLoRA adapter & convergence metrics
python benchmark.py    # Print 3-baseline comparison, Red-Team 25 & CPU speed

# 4. Pre-cache base model once (3.09 GB) for strict air-gapped offline use
python setup_env.py --download-model

# 5. Run strictly offline CLI demo or Gradio Chat UI
python demo.py --offline --presets
python demo.py --offline --prompt "Tab. Metformin 500mg BD PC for 30 days."
python demo.py --offline
```

### Run on Google Colab or Kaggle
Upload or open **`notebook_demo.ipynb`** in Google Colab or Kaggle (T4 GPU recommended) and click **Run All**—it clones this repository, verifies every module, displays all plots/tables, and launches the interactive Gradio Chat UI automatically (`!python demo.py --share`).

### Reproducing Training & Full Evaluation (Optional, CUDA GPU Required)
```bash
python data.py --rebuild           # Regenerate splits from MeDAL + synthetic pipeline
python train.py --retrain          # Re-run 4-bit QLoRA fine-tuning (~35 min on 1x T4)
python benchmark.py --force        # Re-run all 5 models, Red-Team 25 & CPU speed
```

---

## Safety Disclaimer
This software is an **offline clinical documentation aid** built solely for context-aware abbreviation expansion and clinician-written discharge simplification. It is **not** a medical device or Clinical Decision Support System (CDSS), does not diagnose or recommend treatments, and requires qualified clinician review before patient release.