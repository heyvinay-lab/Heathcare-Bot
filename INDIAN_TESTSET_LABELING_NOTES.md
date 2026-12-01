# Labeling Notes — `indian_clinical_100.jsonl` (100-Item Indian Clinical Test Set)

**Creation Date:** December 1, 2026  
**Data Provenance:** 100% newly authored synthetic clinical vignettes referencing open clinical standards (WHO, ICMR, MoHFW, ICD-10 terminology). Zero real patient records.

## Labeling Rules
1. **Context-Driven Disambiguation:** Every item provides a full clinical vignette with the target abbreviation bracketed (`[ABBR]`). Twenty items form 10 ambiguous pairs (`PT`, `OD`, `PR`, `MS`, `PE`, `RA`, `BS`, `RT`, `MR`, `CA`) where a dictionary lookup cannot succeed without context.
2. **Indian Clinical Practice Focus:** Includes Indian/Commonwealth abbreviations underrepresented in US corpora (`OD`/`BD`/`TDS`/`SOS`, `k/c/o`, `r/v`, `NBM`, `NAD`, `LAMA`, `TLC`, `KFT`, `USG`, `AFI`, `PUO`, `ATT`, `LSCS`).
3. **Scoring Standard:** Primary metric is case-insensitive exact match against `assistant` (canonical expansion). Valid UK/US spelling variants (e.g., *dyspnoea* vs *dyspnea*) are documented in `synonyms` for transparent error analysis.

## Item-by-Item Reference Table
| ID | Category | Abbr | Canonical Answer | Labeling Note |
|---:|---|---|---|---|
| 1 | Dosing | `OD` | once daily | Oral medication context denotes Latin omne in die (once daily), not right eye. |
| 2 | Dosing | `BD` | twice daily | Standard Indian prescription notation (bis in die) vs US BID. |
| 3 | Dosing | `TDS` | three times daily | Indian/Commonwealth shorthand (ter die sumendum) vs US TID. |
| 4 | Dosing | `QID` | four times daily | Latin quater in die. |
| 5 | Dosing | `HS` | at bedtime | Latin hora somni. |
| 6 | Dosing | `SOS` | if needed | Indian standard (si opus sit) for emergency/as-needed dosing. |
| 7 | Dosing | `PRN` | as needed | Latin pro re nata. |
| 8 | Dosing | `AC` | before meals | Latin ante cibum. |
| 9 | Dosing | `PC` | after meals | Latin post cibum. |
| 10 | Dosing | `STAT` | immediately | Latin statim for urgent single dose. |
| 11 | Dosing | `OM` | every morning | Latin omni mane, common on Indian ward charts. |
| 12 | Dosing | `ON` | every night | Latin omni nocte. |
| 13 | Dosing | `EOD` | every other day | Alternate-day dosing shorthand. |
| 14 | Route | `PO` | by mouth | Latin per os. |
| 15 | Route | `IV` | intravenous | Venous administration route. |
| 16 | Route | `IM` | intramuscular | Muscular injection route. |
| 17 | Route | `SC` | subcutaneous | Subcutaneous tissue injection. |
| 18 | Route | `SL` | sublingual | Sublingual route for rapid absorption. |
| 19 | Ophthalmic | `OS` | left eye | Ophthalmology laterality shorthand. |
| 20 | Ophthalmic | `OU` | both eyes | Ophthalmology bilateral shorthand. |
| 21 | Ambiguous | `PT` | prothrombin time | Lab/coagulation context disambiguates PT from physical therapy. |
| 22 | Ambiguous | `PT` | physical therapy | Rehabilitation context disambiguates PT from prothrombin time. |
| 23 | Ambiguous | `OD` | right eye | Ophthalmic exam context: OD = right eye, not once daily. |
| 24 | Ambiguous | `OD` | overdose | Toxicology/emergency context: OD = overdose. |
| 25 | Ambiguous | `PR` | pulse rate | Vitals context: PR = pulse rate. |
| 26 | Ambiguous | `PR` | per rectum | Surgical/GI exam context: PR = per rectum. |
| 27 | Ambiguous | `MS` | mitral stenosis | Cardiology context: MS = mitral stenosis. |
| 28 | Ambiguous | `MS` | multiple sclerosis | Neurology context: MS = multiple sclerosis. |
| 29 | Ambiguous | `PE` | pulmonary embolism | Vascular/CTPA context: PE = pulmonary embolism. |
| 30 | Ambiguous | `PE` | pleural effusion | Thoracentesis/ultrasound context: PE = pleural effusion. |
| 31 | Ambiguous | `RA` | rheumatoid arthritis | Rheumatology context: RA = rheumatoid arthritis. |
| 32 | Ambiguous | `RA` | room air | Respiratory vitals context: RA = room air. |
| 33 | Ambiguous | `BS` | blood sugar | Metabolic/glucometer context: BS = blood sugar. |
| 34 | Ambiguous | `BS` | breath sounds | Chest auscultation context: BS = breath sounds. |
| 35 | Ambiguous | `RT` | ryles tube | Indian ward standard for nasogastric tube (Ryles tube). |
| 36 | Ambiguous | `RT` | radiotherapy | Oncology context: RT = radiotherapy. |
| 37 | Ambiguous | `MR` | mitral regurgitation | Cardiology murmur context: MR = mitral regurgitation. |
| 38 | Ambiguous | `MR` | modified release | Pharmacology formulation context: MR = modified release. |
| 39 | Ambiguous | `CA` | carcinoma | Oncology/pathology context: CA = carcinoma. |
| 40 | Ambiguous | `CA` | calcium | Electrolyte/biochemistry context: CA = calcium. |
| 41 | Ward | `c/o` | complaining of | Standard Indian OPD/discharge opening. |
| 42 | Ward | `h/o` | history of | Past medical history marker. |
| 43 | Ward | `k/c/o` | known case of | Ubiquitous Indian clinical shorthand rarely seen in US corpora. |
| 44 | Ward | `o/e` | on examination | Physical exam transition shorthand. |
| 45 | Ward | `s/p` | status post | Post-procedure notation. |
| 46 | Ward | `r/v` | review | Standard Indian discharge follow-up shorthand. |
| 47 | Ward | `f/u` | follow up | Outpatient follow-up shorthand. |
| 48 | Ward | `NBM` | nil by mouth | Indian/UK pre-op fasting shorthand vs US NPO. |
| 49 | Ward | `NPO` | nothing by mouth | Latin nil per os. |
| 50 | Ward | `NAD` | no abnormality detected | Indian clinical chart standard meaning normal exam. |
| 51 | Ward | `WNL` | within normal limits | Normal lab summary shorthand. |
| 52 | Ward | `LAMA` | left against medical advice | Indian hospital discharge status. |
| 53 | Ward | `DAMA` | discharge against medical advice | Alternate Indian hospital form of LAMA. |
| 54 | Ward | `OPD` | outpatient department | Hospital clinic area. |
| 55 | Ward | `IPD` | inpatient department | Hospital inpatient admission area. |
| 56 | Ward | `P/A` | per abdomen | Indian systemic exam shorthand. |
| 57 | Ward | `CVS` | cardiovascular system | Systemic exam heading. |
| 58 | Ward | `RS` | respiratory system | Systemic exam heading. |
| 59 | Ward | `CNS` | central nervous system | Systemic exam heading. |
| 60 | Ward | `JVP` | jugular venous pressure | Bedside cardiac sign. |
| 61 | Labs | `CBC` | complete blood count | Routine hematology panel. |
| 62 | Labs | `TLC` | total leukocyte count | Standard Indian lab report term (vs US WBC). |
| 63 | Labs | `ESR` | erythrocyte sedimentation rate | Inflammatory marker. |
| 64 | Labs | `LFT` | liver function test | Hepatic panel. |
| 65 | Labs | `KFT` | kidney function test | Common North Indian lab panel name. |
| 66 | Labs | `RFT` | renal function test | Common Indian synonym for KFT. |
| 67 | Labs | `TFT` | thyroid function test | Endocrine lab panel. |
| 68 | Labs | `RBS` | random blood sugar | Common Indian triage lab term. |
| 69 | Labs | `FBS` | fasting blood sugar | Diabetes screening metric. |
| 70 | Labs | `PPBS` | postprandial blood sugar | Diabetes post-meal monitoring. |
| 71 | Labs | `ABG` | arterial blood gas | Critical care blood gas test. |
| 72 | Imaging | `USG` | ultrasonography | Indian radiology standard (USG vs US). |
| 73 | Imaging | `NCCT` | non-contrast computed tomography | Emergency stroke/trauma imaging. |
| 74 | Imaging | `CECT` | contrast-enhanced computed tomography | Contrast CT imaging. |
| 75 | Imaging | `HRCT` | high-resolution computed tomography | Chest parenchymal imaging. |
| 76 | Imaging | `CXR` | chest x-ray | Standard radiograph shorthand. |
| 77 | Imaging | `ECG` | electrocardiogram | Cardiac tracing (Indian ECG vs US EKG). |
| 78 | Labs | `PFT` | pulmonary function test | Respiratory diagnostics. |
| 79 | Labs | `INR` | international normalized ratio | Coagulation monitoring. |
| 80 | Labs | `GCS` | glasgow coma scale | Consciousness scoring. |
| 81 | Clinical | `SOB` | shortness of breath | Core discharge symptom from brief. |
| 82 | Clinical | `DOE` | dyspnea on exertion | Cardiopulmonary symptom. |
| 83 | Clinical | `PND` | paroxysmal nocturnal dyspnea | Heart failure symptom. |
| 84 | Clinical | `LOC` | loss of consciousness | Neurological/emergency symptom. |
| 85 | Clinical | `AFI` | acute febrile illness | Very frequent Indian hospital admission diagnosis. |
| 86 | Clinical | `PUO` | pyrexia of unknown origin | Indian/UK standard (vs US FUO). |
| 87 | Clinical | `HTN` | hypertension | Chronic cardiovascular condition. |
| 88 | Clinical | `DM2` | type 2 diabetes mellitus | Matches brief example h/o DM2. |
| 89 | Clinical | `CAD` | coronary artery disease | Ischemic heart disease. |
| 90 | Clinical | `ACS` | acute coronary syndrome | Cardiac emergency. |
| 91 | Clinical | `CKD` | chronic kidney disease | Nephrology condition. |
| 92 | Clinical | `AKI` | acute kidney injury | Acute renal dysfunction. |
| 93 | Clinical | `CLD` | chronic liver disease | Hepatology condition. |
| 94 | Clinical | `COPD` | chronic obstructive pulmonary disease | Pulmonary condition. |
| 95 | Clinical | `ATT` | anti-tubercular therapy | Standard Indian tuberculosis treatment term. |
| 96 | Clinical | `UTI` | urinary tract infection | Common infection. |
| 97 | Clinical | `AGE` | acute gastroenteritis | Common Indian pediatric/adult ward diagnosis. |
| 98 | Clinical | `CVA` | cerebrovascular accident | Neurology emergency. |
| 99 | Clinical | `LSCS` | lower segment cesarean section | Standard Indian obstetric surgical shorthand. |
| 100 | Clinical | `ORS` | oral rehydration solution | Essential Indian hydration therapy. |
