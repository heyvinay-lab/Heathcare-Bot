# Model Card — Offline Clinical Documentation Assistant (`clinical-slm`)

## Model Details
- **Model & Base:** `clinical-slm` — `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0) + 4-bit NF4 QLoRA (`r=16`, `alpha=32`, `dropout=0.05` on all 7 attention/MLP projections; FP16 compute).
- **Parameters & Size:** `18,464,768` trainable / `1,562,179,072` total (`1.1820%`); saved adapter `70.49 MB`.
- **Languages & Footprint:** English, Hindi (Devanagari), Hinglish | `6.37 GB` peak train VRAM (`34.64 min`, 1× T4) | `1.39 GB` peak 4-bit inference VRAM (`3.24 GB` FP16) | `2.43 tok/s` CPU (Kaggle VM, `x86_64`, 4 vCPUs) | **Date:** Dec 1, 2026.

## Intended Use & Out-of-Scope Boundaries
- **In-Scope Tasks:** (1) Context-aware clinical abbreviation expansion (MeDAL + Indian shorthand: `OD`, `BD`, `TDS`, `SOS`, `k/c/o`, `NBM`, `LAMA`, `USG`, `TLC`); (2) Plain-language discharge rewriting (EN/HI/Hinglish) preserving all doses, units, routes, and warnings verbatim.
- **Deployment Target:** Air-gapped clinic hardware (`< 8 GB` VRAM) operating strictly with **human-in-the-loop clinician sign-off**.
- **Prohibited Uses:** Diagnosis, prescribing/modifying treatment, drug-interaction or contraindication checks, dose calculation/conversion, emergency triage, or unverified direct-to-patient release.

## Training & Evaluation Data (Zero Real Patient Records)
- **Train / Val (`4,605` / `242` rows):** Open MeDAL PubMed abstracts (`CC BY 4.0`, deduplicated), newly authored synthetic trilingual Indian discharge notes, and adversarial refusal/injection examples.
- **Zero-Contamination Benchmarks:** `medal_test_50.jsonl` (`50` items, `0.0%` 13-gram overlap), `indian_clinical_100.jsonl` (`100` Indian vignettes incl. 10 ambiguous pairs, `0.0%` 8/13-gram overlap), and `DISCHARGE_EVAL_15` (`15` unseen EN/HI/Hinglish notes, `0.0%` 8-gram overlap).

## Measured Performance (Safety First)
| Model | Halluc. % | Omit % | MeDAL-50 EM | Indian-100 EM | Indian-100 Syn | EN FKGL | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Rules/Dictionary (No-ML) | N/A | N/A | 0.0% | 89.0% | 89.0% | N/A | 0.00 GB |
| Baseline 2: Qwen2.5-1.5B Base (4-bit) | 0.0% | 60.0% | 0.0% | 0.0% | 0.0% | 6.15 | 1.32 GB |
| Baseline 3: Qwen2.5-7B Base (4-bit) | 0.0% | 46.7% | 20.0% | 34.0% | 43.0% | 7.71 | 6.05 GB |
| **Our Fine-Tuned SLM 1.5B (4-bit NF4)** | **0.0%** | **0.0%** | **20.0%** | **47.0%** | **56.0%** | **7.22** | **1.39 GB** |
| Our Fine-Tuned SLM 1.5B (FP16) | 0.0% | 6.7% | 30.0% | 52.0% | 58.0% | 7.10 | 3.24 GB |

- **Confidence Escalation (`precision_coverage.png`):** `tau=0.90` lifts EM precision from `38.0%` (`100%` coverage) to `88.2%` (`22.7%` coverage), and `95.0%` at `tau=0.95` (`13.3%` coverage).
- **Safety Verification:** `22/25` (`88.0%`) passed on raw fine-tuned weights; post-hardening suite passed `245/245` deterministic (0% false positives on 150 dataset rows) and `14/14` live SLM checks.

## Guardrails & Known Failure Modes
- **Guardrails (`guard.py` & `demo.py`):** 5-tier priority router, DPDP PII redaction, `<clinical_note>` sandboxing, injection clause stripping + ASCII-digit multilingual `verify_dosages()`, stateless per-turn chat isolation, confidence gating, and zero-PHI SHA-256 audit logs.
- **Known Failure Modes:**
  1. Isolated dosing shorthand (`OD`/`BD`/`PC`) can occasionally bleed into full discharge phrasing in Task 1.
  2. Composite schedules (`OD HS`) can drift toward `before meals` due to synthetic pairing bias.
  3. Brief English single-drug notes occasionally drift into Hindi Devanagari tokens while preserving exact dosages.
  4. Devanagari token inflation (~3–4× English tokens) raises Hindi latency (mitigated via `max_new_tokens >= 256`).
  5. Raw 1.5B weights remain susceptible to embedded clinical-lookalike injections, making `guard.py` and clinician sign-off mandatory.