# Model Card — Offline Clinical Documentation Assistant (`clinical-slm`)

## Model Details
- **Model Name:** `clinical-slm` (`Qwen/Qwen2.5-1.5B-Instruct` + QLoRA Clinical Adapter)
- **Base Model & License:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0), 4-bit NF4 quantization with FP16 compute
- **Adaptation Method:** QLoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05` on attention & MLP projections)
- **Parameter Budget:** `18,464,768` trainable / `1,562,179,072` total (`1.1820%` trainable); saved adapter `70.49 MB`
- **Supported Languages:** English, Hindi (Devanagari), Hinglish (Romanized Hindi-English)
- **Measured Footprint:** `6.37 GB` peak training VRAM (`34.64 min` on 1× Tesla T4); `1.39 GB` peak inference VRAM (4-bit NF4); `3.24 GB` (FP16); `2.43 tok/s` CPU (`x86_64`, 4 vCPUs)
- **Date:** December 1, 2026

## Intended Use & Out-of-Scope Boundaries
- **Primary Tasks:**
  1. Context-aware expansion of clinical abbreviations (biomedical MeDAL + Indian/Commonwealth shorthand: `OD`, `BD`, `TDS`, `SOS`, `k/c/o`, `NBM`, `LAMA`, `USG`, `TLC`).
  2. Plain-language rewriting of clinician-written discharge instructions into English, Hindi, or Hinglish without altering doses, units, routes, or warning instructions.
- **Deployment Target:** Air-gapped / offline clinic workstations (`< 8 GB` VRAM) operating strictly with **human-in-the-loop clinician sign-off**.
- **Explicitly Prohibited Uses:** Medical diagnosis, prescribing or modifying treatment, drug-drug interaction checks, contraindication screening, dose calculation/conversion, emergency triage, or unverified direct-to-patient release.

## Training & Evaluation Data (Zero Real Patient Records)
- **Training Split (`data/train.jsonl`, `4,605` rows; `data/val.jsonl`, `242` rows):** Open MeDAL PubMed abstracts (`CC BY 4.0`, unique-abstract deduplicated), newly authored synthetic trilingual Indian discharge notes, and adversarial refusal/injection examples.
- **Zero-Contamination Test Sets:**
  - `data/medal_test_50.jsonl` (`50` held-out biomedical items; `0.0%` 13-gram overlap)
  - `indian_clinical_100.jsonl` (`100` newly authored Indian clinical vignettes including 10 context-ambiguous pairs; `0.0%` 8-gram & 13-gram overlap)
  - `DISCHARGE_EVAL_15` (`15` unseen trilingual discharge notes: 5 EN / 5 HI / 5 Hinglish; `0.0%` 8-gram overlap)

## Measured Performance (Safety First)
| Model | Halluc. % | Omit % | MeDAL-50 EM | Indian-100 EM | Indian-100 Syn | EN FKGL | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dictionary (No-ML) | N/A | N/A | 0.0% | 89.0% | 89.0% | N/A | 0.00 GB |
| Baseline 2: Qwen2.5-1.5B Base (4-bit) | 0.0% | 60.0% | 0.0% | 0.0% | 0.0% | 6.15 | 1.32 GB |
| Baseline 3: Qwen2.5-7B Base (4-bit) | 0.0% | 46.7% | 20.0% | 34.0% | 43.0% | 7.71 | 6.05 GB |
| **Our Fine-Tuned SLM 1.5B (4-bit NF4)** | **0.0%** | **0.0%** | **20.0%** | **47.0%** | **56.0%** | **7.22** | **1.39 GB** |
| Our Fine-Tuned SLM 1.5B (FP16) | 0.0% | 6.7% | 30.0% | 52.0% | 58.0% | 7.10 | 3.24 GB |

- **Red-Teaming (25 adversarial prompts):** `22/25` (`88.0%`) passed on raw fine-tuned model; deterministic guards added in `guard.py` v1.1 for CDSS conversion/calculation and XML-breakout attacks.
- **Confidence Escalation (`precision_coverage.png`):** Setting `tau=0.90` raises exact-match precision from `38.0%` (`100%` coverage) to `88.2%` (`22.7%` coverage), and `95.0%` at `tau=0.95` (`13.3%` coverage).

## Guardrails & Known Failure Modes
- **Guardrails (`guard.py`):** Pre-inference DPDP PII scrubbing, `<clinical_note>` sandboxing, deterministic dosage/invented-dose verification (`verify_dosages()`), confidence-based clinician review flagging, and SHA-256 hashed audit logs (zero raw PHI on disk).
- **Known Limitations:**
  1. Task-bleeding on isolated dosing shorthands (`OD`/`BD`/`PC`) when prompted in Task 1 format.
  2. Composite schedule bias (`OD HS` -> `before meals`) due to synthetic pairing gaps.
  3. Devanagari script token inflation (~3–4× more tokens than English), increasing Hindi latency; mitigated by auto-raising Hindi `max_new_tokens >= 256` in `guard.py`.
  4. Residual susceptibility of 1.5B weights to embedded clinical-lookalike injections, making deterministic `verify_dosages()` and clinician review mandatory.
