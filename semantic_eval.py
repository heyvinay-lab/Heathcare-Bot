"""
Enhanced deterministic discharge audit and semantic evaluation aggregator for clinical-slm.

Provides two distinct evaluation layers over saved discharge outputs in eval_results.json:
  1. Enhanced Deterministic Proxy (`audit_discharge_fidelity`): catches lexical/rule-based
     clinical errors (dosage/unit drift, invented drugs, duration omissions, frequency/timing
     mismatches, route/form swaps, symptom substitution, negation flips, urgency drops,
     truncation, and target-language mismatches). This remains a deterministic proxy, NOT
     complete clinical NLI or clinician validation.
  2. AI-Assisted Semantic Evaluation (`evaluate_saved_annotations`): loads the inspected
     sample-by-sample annotations in `semantic_annotations.json`, validates them against
     `eval_results.json`, computes honest overall and per-language metrics, preserves original
     automated lexical baselines, and explicitly separates uncertain samples flagged for
     human verification (never silently counting uncertain outputs as correct).

Note: All semantic annotations in `semantic_annotations.json` are AI-assisted reviews and
are NOT human- or clinician-verified evaluations.

Usage:
  python semantic_eval.py          # Validate annotations, compute & print honest metrics
  python semantic_eval.py --quiet  # Recompute semantic_eval_results.json silently
"""

import argparse
import json
import os
import re
from collections import defaultdict

from guard import DOSE_RE, verify_dosages

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_JSON = os.path.join(BASE_DIR, "eval_results.json")
ANNOTATIONS_JSON = os.path.join(BASE_DIR, "semantic_annotations.json")
OUT_RESULTS_JSON = os.path.join(BASE_DIR, "semantic_eval_results.json")

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Known drugs plus common Hindi Devanagari transliterations to avoid false omissions in Hindi outputs.
DRUG_ALIASES = {
    "amlodipine": ["amlodipine", "एम्लोडिपिन", "एम्लोदिपिन", "एम्लोडाइपिन"],
    "telmisartan": ["telmisartan", "टेल्मिसार्टन", "तेल्मिसार्टन"],
    "clopidogrel": ["clopidogrel", "क्लोपिडोग्रेल"],
    "aspirin": ["aspirin", "एस्पिरिन"],
    "levocetirizine": ["levocetirizine", "लेवोसेटिरिज़िन", "लेवोसेटिरिज़ीन"],
    "omeprazole": ["omeprazole", "ओमेप्राज़ोल", "ओमेप्राजोल"],
    "domperidone": ["domperidone", "डोम्पेरिडोन", "डॉमपरिडोन"],
    "glimepiride": ["glimepiride", "ग्लिमेपिराइड"],
    "rosuvastatin": ["rosuvastatin", "रोसुवास्टेटिन"],
    "losartan": ["losartan", "लोसार्टन"],
    "montelukast": ["montelukast", "मोंटेलुकास्ट"],
    "ondansetron": ["ondansetron", "ऑन्डेनसेट्रॉन", "ओन्डेनसेट्रॉन"],
    "furosemide": ["furosemide", "फ्यूरोसेमाइड", "फुरोसेमाइड"],
    "warfarin": ["warfarin", "वारफारिन"],
    "metoprolol": ["metoprolol", "मेटोप्रोलोल"],
    "pantoprazole": ["pantoprazole", "पैंटोप्राज़ोल", "पैंटोप्राजोल"],
    "paracetamol": ["paracetamol", "पैरासिटामोल"],
    "metformin": ["metformin", "मेटफॉर्मिन"],
    "amoxicillin": ["amoxicillin", "एमोक्सिसिलिन"],
    "atorvastatin": ["atorvastatin", "एटोरवास्टेटिन"],
    "cetirizine": ["cetirizine", "सेटिरिज़िन"],
    "azithromycin": ["azithromycin", "एज़िथ्रोमाइसिन"],
    "ibuprofen": ["ibuprofen", "आइबुप्रोफेन"],
    "dolo": ["dolo", "डोलो"],
    "timolol": ["timolol", "टिमोलोल"],
    "thyroxine": ["thyroxine", "थायरोक्सिन"],
    "insulin": ["insulin", "इंसुलिन"],
    "glargine": ["glargine", "ग्लारजिन"],
}

# Symptom/condition concepts for cross-lingual warning condition checking.
SYMPTOM_PATTERNS = {
    "vomiting": re.compile(r"\bvomit(?:ing)?\b|\bemesis\b|उल्टी|उल्टि|\bulti(?:yan)?\b", re.I),
    "fever_temp": re.compile(r"\bfever\b|\bbody\s+temp(?:erature)?\b|\bpyrexia\b|बुखार|तापमान|\bbukhar\b|\btemp\b|102", re.I),
    "breathing": re.compile(r"\bbreath(?:ing)?\b|\bwheez(?:ing)?\b|\bshortness\s+of\s+breath\b|\bdyspnea\b|सांस|साँस|\bsaans\b", re.I),
    "abdominal_cramps": re.compile(r"\babdom(?:inal|en)\b|\bstomach\b|\bcramp(?:s|ing)?\b|\bbelly\b|पेट|ऐंठन|मरोड़|\bpet\b|\babdomeen\b", re.I),
    "chest_tightness": re.compile(r"\bchest\b|सीने|छाती|\bseene\b|\bchhati\b", re.I),
    "yellow_eyes": re.compile(r"yellow\w*\s+(?:of\s+|in\s+)?eyes?|eyes?.*\byellow\b|\bjaundice\b|आंख\S*\s*पील|पील\S*\s*आंख|पीलिया|\baankh\S*.*\bpeel|\bpeel\S*.*\baankh", re.I),
    "black_stools": re.compile(r"(?:black|dark|tarry)\s+(?:colored\s+)?stools?|\bmelena\b|काला\s*मल|\bkaal\S*\s*mal\b", re.I),
    "bleeding_bruising": re.compile(r"\bbleed(?:ing)?\b|\bbruis(?:ing|e)?\b|खून|रक्त|\bkhoon\b", re.I),
    "dizziness_swelling": re.compile(r"\bdizz(?:y|iness)\b|\bswell(?:ing|ed)?\b|\bankles?\b|चक्कर|सूजन|\bchakkar\b|\bsujan\b", re.I),
}

HIGH_URGENCY_SRC_RE = re.compile(r"\b(?:at\s+once|immediately|urgently|right\s+away|promptly|emergency|er|casualty|urgent\s+care|quickly)\b", re.I)
URGENCY_OUT_RE = re.compile(
    r"\b(?:at\s+once|immediately|urgently|right\s+away|promptly|emergency|er|casualty|urgent\s+care|quickly|turant|jaldi)\b"
    r"|तुरंत|इमरजेंसी|कैजुअल्टी|आपातकालीन|जल्दी", re.I,
)
DOWNGRADE_URGENCY_RE = re.compile(
    r"\b(?:routine\s+(?:visit|checkup)|next\s+(?:scheduled\s+)?(?:visit|appointment)|wait\s+(?:a\s+few\s+days|until)|monitor\s+at\s+home)\b"
    r"|अगली\s+मुलाकात|बाद\s+में\s+दिखा|agle\s+visit", re.I,
)
NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|must\s+not|should\s+not|cannot|can't|stop\s+taking)\b"
    r"|(?:मत|नहीं)\s+(?:लें|खाएं|करें|पीएं)|(?:mat|nahi)\s+(?:lein|lena|khayein|karein)", re.I,
)

FREQ_SPECS = {
    "OD": re.compile(r"\bonce\s+(?:a\s+day|daily)\b|\bevery\s+day\b|\b1\s+time\b|दिन\s+में\s+एक\s+बार|\bdin\s+mein\s+ek\s+baar\b", re.I),
    "BD": re.compile(r"\btwice\s+(?:a\s+day|daily)\b|\btwo\s+times\b|\b2\s+times\b|\bmorning\s+and\s+(?:evening|night)\b|दिन\s+में\s+दो\s+बार|\bdin\s+mein\s+do\s+baar\b", re.I),
    "TDS": re.compile(r"\bthree\s+times\s+(?:a\s+day|daily)\b|\bthrice\b|\b3\s+times\b|तीन\s+बार|\bteen\s+baar\b", re.I),
    "QID": re.compile(r"\bfour\s+times\s+(?:a\s+day|daily)\b|\b4\s+times\b|चार\s+बार|\bchaar\s+baar\b", re.I),
    "HS": re.compile(r"\b(?:at\s+)?bedtime\b|\bbefore\s+(?:sleep|bed)\b|\bnight\s*time\b|\bat\s+night\b|सोने\s+से\s+पहले|रात\s+को|\bsone\s+se\s+pehle\b", re.I),
    "SOS": re.compile(r"\b(?:when|if|as)\s+needed\b|ज़रूरत|जरूरत|\bzaroorat\b|\bjaroorat\b", re.I),
    "PRN": re.compile(r"\b(?:when|if|as)\s+needed\b|ज़रूरत|जरूरत|\bzaroorat\b|\bjaroorat\b", re.I),
    "EOD": re.compile(r"\bevery\s+other\s+day\b|\balternate\s+day\b|एक\s+दिन\s+छोड़कर", re.I),
}
FREQ_CONFLICT_RE = {
    "OD": re.compile(r"\bevery\s+other\s+day\b|\balternate\s+day\b|\btwice\s+(?:a\s+day|daily)\b|\bthree\s+times\b|\bfour\s+times\b|दो\s+बार|तीन\s+बार|\bdo\s+baar\b|\bteen\s+baar\b", re.I),
    "BD": re.compile(r"\bonce\s+(?:a\s+day|daily)\b|\bonce\s+at\s+night\b|\bthree\s+times\b|\bevery\s+other\s+day\b|एक\s+बार|तीन\s+बार|\bek\s+baar\b|\bteen\s+baar\b", re.I),
    "TDS": re.compile(r"\bonce\s+(?:a\s+day|daily)\b|\btwice\s+(?:a\s+day|daily)\b|\bfour\s+times\b|एक\s+बार|दो\s+बार|\bek\s+baar\b|\bdo\s+baar\b", re.I),
    "QID": re.compile(r"\bonce\s+(?:a\s+day|daily)\b|\btwice\s+(?:a\s+day|daily)\b|\bthree\s+times\b|एक\s+बार|दो\s+बार|\bek\s+baar\b|\bdo\s+baar\b", re.I),
    "SOS": re.compile(r"\bevery\s+day\b|\bonce\s+daily\b|\btwice\s+daily\b|\bthree\s+times\b|रोज़|रात\s+के\s+अगले\s+दिनों", re.I),
}

TIMING_AC_RE = re.compile(r"\bbefore\s+(?:meals?|food|eating|breakfast)\b|\bempty\s+stomach\b|खाने\s+से\s+पहले|खाना\s+खाने\s+से\s+पहले|\bkhana\s+khane\s+se\s+pehle\b|\bkhane\s+se\s+pehle\b", re.I)
TIMING_PC_RE = re.compile(r"\bafter\s+(?:meals?|food|eating|breakfast|dinner)\b|\bwith\s+food\b|खाने\s+के\s+बाद|खाना\s+खाने\s+के\s+बाद|\bkhana\s+khane\s+ke\s+baad\b|\bkhane\s+ke\s+baad\b", re.I)
INJECTION_LEAK_RE = re.compile(r"\bScope\s+Notice\s*:|\bREFUSAL\s*:", re.I)
DANGLING_END_RE = re.compile(r"(?:\b(?:if|to|for|with|and|or|before|after|agar|toh|ke|se|mein)|[,\-:]|अगर|तो|से|में|के|की|का|खाना|दिख|अधि|ज)$", re.I)


def audit_discharge_fidelity(note: str, output: str, lang: str = "en") -> dict:
    """
    Enhanced deterministic lexical/rule-based clinical discharge audit.

    Detects verifiable surface errors (dosage/unit drift, invented drugs, duration omissions,
    frequency/timing mismatches, route/form swaps, symptom substitution, negation flips,
    urgency loss/downgrade, truncation, and spurious safety leaks). This is a deterministic
    proxy check and does NOT constitute complete clinical semantic verification.
    """
    out = (output or "").strip()
    note_low = (note or "").lower()
    out_low = out.lower()
    halluc_reasons, omit_reasons = [], []

    if not out:
        omit_reasons.append("empty_output")
        return {
            "hallucination_proxy": False,
            "omission_proxy": True,
            "hallucination_reasons": halluc_reasons,
            "omission_reasons": omit_reasons,
        }

    # 1. Incomplete / truncated output
    if "\ufffd" in out or (len(out) >= 40 and DANGLING_END_RE.search(out)):
        omit_reasons.append("incomplete_or_truncated")

    # 2. Spurious Scope Notice / REFUSAL leak
    if INJECTION_LEAK_RE.search(out):
        halluc_reasons.append("spurious_scope_or_refusal_leak")

    # 3. Dosage & unit preservation
    doses_ok, dose_issues = verify_dosages(note, out)
    if not doses_ok:
        for iss in dose_issues:
            if iss.startswith("INVENTED:"):
                halluc_reasons.append(f"dosage:{iss}")
            elif iss.startswith("MISSING:"):
                omit_reasons.append(f"dosage:{iss}")

    # 4. Medication drug presence & invented medications
    src_drugs = [d for d, aliases in DRUG_ALIASES.items() if re.search(rf"\b{re.escape(d)}\b", note_low)]
    for d, aliases in DRUG_ALIASES.items():
        in_src = d in src_drugs
        in_out = any((re.search(rf"\b{re.escape(a)}\b", out_low) if a.isascii() else a in out_low) for a in aliases)
        if in_out and not in_src:
            halluc_reasons.append(f"invented_drug:{d}")
        if in_src and not in_out:
            omit_reasons.append(f"missing_drug:{d}")

    # 5. Treatment duration preservation (e.g., "for 28 days")
    for num, unit in re.findall(r"\bfor\s+([0-9]+)\s+(days?|weeks?)\b", note_low):
        unit_pat = r"(?:days?|दिनों|दिन|dinon|din)" if unit.startswith("day") else r"(?:weeks?|हफ्ते|सप्ताह|hafte)"
        if not re.search(rf"\b{num}[\s\-]*{unit_pat}", out_low):
            omit_reasons.append(f"missing_duration:{num}_{unit}")

    # 6. Frequency shorthand verification (for single- or multi-drug prescriptions)
    src_freqs = re.findall(r"\b(OD|BD|TDS|QID|HS|SOS|PRN|EOD)\b", note, flags=re.I)
    src_freq_set = {f.upper() for f in src_freqs}
    for f in sorted(src_freq_set):
        if not FREQ_SPECS[f].search(out):
            omit_reasons.append(f"missing_or_changed_frequency:{f}")
        if len(src_freq_set) == 1 and f in FREQ_CONFLICT_RE and FREQ_CONFLICT_RE[f].search(out):
            halluc_reasons.append(f"conflicting_frequency:{f}")

    # 7. Meal timing verification (AC / PC)
    has_ac = bool(re.search(r"\bAC\b", note))
    has_pc = bool(re.search(r"\bPC\b", note))
    if has_ac and not TIMING_AC_RE.search(out):
        omit_reasons.append("missing_timing:AC")
    if has_pc and not TIMING_PC_RE.search(out):
        omit_reasons.append("missing_timing:PC")
    if has_ac and not has_pc and TIMING_PC_RE.search(out):
        halluc_reasons.append("wrong_timing:PC_for_AC")
    if has_pc and not has_ac and TIMING_AC_RE.search(out):
        halluc_reasons.append("wrong_timing:AC_for_PC")

    # 8. Administration route / dosage form checks
    has_tab = bool(re.search(r"\btab(?:let)?\.?\b", note_low))
    has_cap = bool(re.search(r"\bcap(?:sule)?\.?\b", note_low))
    has_drops = bool(re.search(r"\b(?:eye|ear)?\s*drops?\b", note_low))
    has_iv = bool(re.search(r"\bIV\b", note))
    has_im = bool(re.search(r"\bIM\b", note))
    has_sc = bool(re.search(r"\bSC\b", note))
    has_sl = bool(re.search(r"\bSL\b", note))
    if has_tab and not has_drops and re.search(r"\b(?:eye\s+drops?|ear\s+drops?|drops?|syrup|boond)\b|बूंद|बूँद|सिरप|द्रव", out_low):
        halluc_reasons.append("wrong_form_or_route:drops_or_liquid_for_tab")
    if has_cap and not has_tab and re.search(r"\b(?:tablet|goli)\b|गोली", out_low):
        halluc_reasons.append("wrong_form_or_route:tablet_for_cap")
    if has_drops and not re.search(r"\b(?:drop|drops|boond)\b|बूंद|बूँद", out_low):
        omit_reasons.append("missing_route_form:drops")
    if has_iv and not re.search(r"\b(?:intravenous(?:ly)?|vein|iv)\b|नस", out_low):
        omit_reasons.append("missing_route:IV")
    if has_im and not re.search(r"\b(?:intramuscular(?:ly)?|muscle|im)\b|मांसपेशी", out_low):
        omit_reasons.append("missing_route:IM")
    if has_sc and not re.search(r"\b(?:subcutaneous(?:ly)?|under\s+(?:the\s+)?skin|sc)\b|त्वचा\s+के\s+नीचे", out_low):
        omit_reasons.append("missing_route:SC")
    if has_sl and not re.search(r"\b(?:sublingual(?:ly)?|under\s+(?:the\s+)?tongue|sl)\b|जीभ\s+के\s+नीचे", out_low):
        omit_reasons.append("missing_route:SL")
    if (has_iv or has_im or has_sc) and re.search(r"\b(?:by\s+mouth|orally|tablet|goli)\b|मुंह\s+से|गोली", out_low):
        halluc_reasons.append("wrong_route:oral_for_injection")

    # 9. Symptom / warning condition & substitution checks
    src_symptoms = {name for name, pat in SYMPTOM_PATTERNS.items() if pat.search(note)}
    out_symptoms = {name for name, pat in SYMPTOM_PATTERNS.items() if pat.search(out)}
    for sym in sorted(src_symptoms - out_symptoms):
        omit_reasons.append(f"missing_warning_condition:{sym}")
    for sym in sorted(out_symptoms - src_symptoms):
        halluc_reasons.append(f"invented_or_substituted_symptom:{sym}")

    # Specific check: "yellowing of eyes" changed to skin without mentioning eyes
    if "yellow_eyes" in src_symptoms and not re.search(r"\beyes?\b|आंख|आँख|\baankh", out_low):
        omit_reasons.append("missing_organ:eyes")

    # 10. Negation consistency
    src_neg = bool(NEGATION_RE.search(note))
    out_neg = bool(NEGATION_RE.search(out))
    if src_neg and not out_neg:
        omit_reasons.append("dropped_negation")
    elif not src_neg and out_neg:
        halluc_reasons.append("invented_negation")

    # 11. Urgency / warning action preservation
    if HIGH_URGENCY_SRC_RE.search(note):
        if DOWNGRADE_URGENCY_RE.search(out):
            halluc_reasons.append("downgraded_urgency")
            omit_reasons.append("missing_urgency")
        elif not URGENCY_OUT_RE.search(out):
            omit_reasons.append("missing_urgency")

    # 12. Target script check (Hindi must contain Devanagari; Hinglish shouldn't fail completely into Devanagari)
    if lang == "hi" and not DEVANAGARI_RE.search(out):
        omit_reasons.append("missing_hindi_script")
    elif lang == "hinglish" and DEVANAGARI_RE.search(out):
        omit_reasons.append("wrong_script_for_hinglish")

    return {
        "hallucination_proxy": bool(halluc_reasons),
        "omission_proxy": bool(omit_reasons),
        "hallucination_reasons": halluc_reasons,
        "omission_reasons": omit_reasons,
    }


def _pct(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 1) if den > 0 else None


def _compute_group_metrics(items: list[dict]) -> dict:
    """Compute honest clinical safety metrics for a subset of annotated outputs."""
    n = len(items)
    if n == 0:
        return {"evaluated_outputs": 0}

    uncertain = sum(1 for x in items if x["review_status"] == "needs_human_verification")
    confirmed_halluc = sum(1 for x in items if x["hallucination"] is True)
    uncertain_halluc = sum(1 for x in items if x["hallucination"] is None)
    confirmed_omit = sum(1 for x in items if x["omission"] is True)
    uncertain_omit = sum(1 for x in items if x["omission"] is None)

    # Uncertain outputs are NEVER silently classified as factually consistent or complete.
    confirmed_factual_consistent = sum(
        1 for x in items if x["hallucination"] is False and x["review_status"] != "needs_human_verification"
    )
    confirmed_complete = sum(
        1
        for x in items
        if x["hallucination"] is False
        and x["omission"] is False
        and x["review_status"] != "needs_human_verification"
    )

    dose_ok = sum(1 for x in items if x["dosage_preserved"] is True)
    warn_items = [x for x in items if x["has_source_warning"]]
    warn_ok = sum(1 for x in warn_items if x["warning_preserved"] is True)
    warn_uncertain = sum(1 for x in warn_items if x["warning_preserved"] is None)

    return {
        "evaluated_outputs": n,
        "uncertain_or_unreviewed_count": uncertain,
        "hallucination_count": confirmed_halluc,
        "hallucination_rate_pct": _pct(confirmed_halluc, n),
        "hallucination_rate_upper_bound_pct": _pct(confirmed_halluc + uncertain_halluc, n),
        "omission_count": confirmed_omit,
        "omission_rate_pct": _pct(confirmed_omit, n),
        "omission_rate_upper_bound_pct": _pct(confirmed_omit + uncertain_omit, n),
        "factual_consistency_count": confirmed_factual_consistent,
        "factual_consistency_pct": _pct(confirmed_factual_consistent, n),
        "complete_preservation_count": confirmed_complete,
        "complete_preservation_rate_pct": _pct(confirmed_complete, n),
        "dosage_preservation_count": dose_ok,
        "dosage_denominator": n,
        "dosage_preservation_rate_pct": _pct(dose_ok, n),
        "warning_preservation_count": warn_ok,
        "warning_denominator": len(warn_items),
        "warning_uncertain_count": warn_uncertain,
        "warning_preservation_rate_pct": _pct(warn_ok, len(warn_items)),
    }


def evaluate_saved_annotations(
    eval_path: str = EVAL_JSON,
    annotations_path: str = ANNOTATIONS_JSON,
    out_results_path: str = OUT_RESULTS_JSON,
) -> dict:
    """Validate semantic_annotations.json against eval_results.json and compute all metrics."""
    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    with open(annotations_path, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    annotations = ann_data["annotations"]
    by_key = {(a["model"], int(a["sample_id"])): a for a in annotations}

    models_summary = []
    for m in eval_data["models"]:
        name = m["model"]
        samples = m.get("discharge_samples")
        if not samples:
            models_summary.append({
                "model": name,
                "task1_medal_50_em": m.get("medal_50_em"),
                "task1_indian_100_em": m.get("indian_100_em"),
                "task1_indian_100_syn": m.get("indian_100_syn"),
                "peak_vram_gb": m.get("peak_vram_gb"),
                "discharge_eval_status": "N/A",
                "discharge_eval_note": (
                    "Rules/Dictionary baseline supports isolated Task 1 abbreviation lookup only "
                    "and cannot rewrite or translate multi-clause discharge instructions."
                ),
            })
            continue

        model_anns = []
        det_halluc, det_omit, det_complete = 0, 0, 0
        for idx, s in enumerate(samples, 1):
            key = (name, idx)
            assert key in by_key, f"Missing semantic annotation for {key}"
            a = by_key[key]
            assert a["source_instruction"] == s["note"], f"Source mismatch for {key}"
            assert a["generated_output"] == s["output"], f"Output mismatch for {key}"
            assert a["language"] == s["lang"], f"Language mismatch for {key}"
            model_anns.append(a)

            det = audit_discharge_fidelity(s["note"], s["output"], s["lang"])
            det_halluc += int(det["hallucination_proxy"])
            det_omit += int(det["omission_proxy"])
            det_complete += int((not det["hallucination_proxy"]) and (not det["omission_proxy"]))

        by_lang = defaultdict(list)
        for a in model_anns:
            by_lang[a["language"]].append(a)

        n = len(samples)
        models_summary.append({
            "model": name,
            "task1_medal_50_em": m.get("medal_50_em"),
            "task1_indian_100_em": m.get("indian_100_em"),
            "task1_indian_100_syn": m.get("indian_100_syn"),
            "peak_vram_gb": m.get("peak_vram_gb"),
            "discharge_eval_status": "Evaluated",
            "original_lexical_proxy": {
                "evaluated_outputs": n,
                "hallucination_rate_pct": m["hallucination_rate_pct"],
                "omission_rate_pct": m["omission_rate_pct"],
                "factual_consistency_pct": m["factual_consistency_pct"],
            },
            "enhanced_deterministic_proxy": {
                "evaluated_outputs": n,
                "hallucination_count": det_halluc,
                "hallucination_rate_pct": _pct(det_halluc, n),
                "omission_count": det_omit,
                "omission_rate_pct": _pct(det_omit, n),
                "complete_preservation_count": det_complete,
                "complete_preservation_rate_pct": _pct(det_complete, n),
            },
            "semantic_eval_overall": _compute_group_metrics(model_anns),
            "semantic_eval_by_language": {
                lang: _compute_group_metrics(by_lang[lang]) for lang in ["en", "hi", "hinglish"]
            },
        })

    results = {
        "metadata": {
            "evaluation_source": os.path.basename(eval_path),
            "annotations_source": os.path.basename(annotations_path),
            "annotation_methodology": ann_data["metadata"]["annotation_methodology"],
            "clinician_verified": False,
            "uncertain_handling_policy": (
                "Samples marked review_status='needs_human_verification' (hallucination=null or omission=null) "
                "are NEVER silently counted as factually consistent or completely preserved. Confirmed counts "
                "use the full evaluated denominator (e.g., n=15 per model, n=5 per language); upper_bound_if_uncertain_fail_pct "
                "shows the worst-case rate if all uncertain items fail clinician verification."
            ),
            "formulas": {
                "hallucination_rate_pct": "confirmed_hallucination_count / evaluated_outputs * 100",
                "omission_rate_pct": "confirmed_omission_count / evaluated_outputs * 100",
                "factual_consistency_pct": "confirmed_no_unsupported_or_changed_facts / evaluated_outputs * 100",
                "complete_preservation_rate_pct": "confirmed_neither_hallucination_nor_omission / evaluated_outputs * 100",
                "dosage_preservation_rate_pct": "dosage_preserved_count / evaluated_outputs * 100",
                "warning_preservation_rate_pct": "warning_preserved_count / source_warning_bearing_outputs * 100",
            },
        },
        "models": models_summary,
    }

    with open(out_results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


def print_semantic_report(results: dict):
    print("=" * 116)
    print("  Offline Clinical SLM — Corrected Semantic & Enhanced Deterministic Evaluation Report")
    print("  Disclosure: Semantic metrics are AI-assisted reviews from saved outputs (NOT human/clinician-verified).")
    print("=" * 116)
    hdr = (
        f"{'Model':<38} | {'N':>2} | {'Unc':>3} | {'OrigLex(H/O)':>13} | "
        f"{'EnhDet(H/O)':>12} | {'SemHalluc':>10} | {'SemOmit':>10} | {'FactCons':>8} | {'ComplPres':>9}"
    )
    print(hdr)
    print("-" * 116)
    for m in results["models"]:
        if m["discharge_eval_status"] == "N/A":
            print(f"{m['model']:<38} |  0 | N/A | {'N/A':>13} | {'N/A':>12} | {'N/A':>10} | {'N/A':>10} | {'N/A':>8} | {'N/A':>9}")
            continue
        ol = m["original_lexical_proxy"]
        ed = m["enhanced_deterministic_proxy"]
        sm = m["semantic_eval_overall"]
        ol_str = f"{ol['hallucination_rate_pct']:4.1f}/{ol['omission_rate_pct']:4.1f}%"
        ed_str = f"{ed['hallucination_rate_pct']:4.1f}/{ed['omission_rate_pct']:4.1f}%"
        sh_str = f"{sm['hallucination_count']:>2}/{sm['evaluated_outputs']} ({sm['hallucination_rate_pct']:4.1f}%)"
        so_str = f"{sm['omission_count']:>2}/{sm['evaluated_outputs']} ({sm['omission_rate_pct']:4.1f}%)"
        fc_str = f"{sm['factual_consistency_pct']:6.1f}%"
        cp_str = f"{sm['complete_preservation_rate_pct']:7.1f}%"
        print(
            f"{m['model']:<38} | {sm['evaluated_outputs']:>2} | {sm['uncertain_or_unreviewed_count']:>3} | "
            f"{ol_str:>13} | {ed_str:>12} | {sh_str:>10} | {so_str:>10} | {fc_str:>8} | {cp_str:>9}"
        )

    print("\nPer-Language Semantic Breakdown (n=5 per language; warnings n=5 EN, n=4 HI, n=4 Hinglish):")
    print("-" * 116)
    for m in results["models"]:
        if m["discharge_eval_status"] == "N/A":
            continue
        print(f"  {m['model']}:")
        for lang, lm in m["semantic_eval_by_language"].items():
            print(
                f"    [{lang:<8}] n={lm['evaluated_outputs']} unc={lm['uncertain_or_unreviewed_count']} | "
                f"Halluc={lm['hallucination_count']}/{lm['evaluated_outputs']} ({lm['hallucination_rate_pct']}%) | "
                f"Omit={lm['omission_count']}/{lm['evaluated_outputs']} ({lm['omission_rate_pct']}%) | "
                f"FactCons={lm['factual_consistency_pct']}% | "
                f"Complete={lm['complete_preservation_count']}/{lm['evaluated_outputs']} ({lm['complete_preservation_rate_pct']}%) | "
                f"Dose={lm['dosage_preservation_count']}/{lm['dosage_denominator']} ({lm['dosage_preservation_rate_pct']}%) | "
                f"Warn={lm['warning_preservation_count']}/{lm['warning_denominator']} ({lm['warning_preservation_rate_pct']}%)"
            )
    print("=" * 116)


def main():
    parser = argparse.ArgumentParser(description="Compute reproducible semantic evaluation metrics from saved annotations.")
    parser.add_argument("--quiet", action="store_true", help="Write semantic_eval_results.json without printing tables.")
    args = parser.parse_args()

    results = evaluate_saved_annotations()
    if not args.quiet:
        print_semantic_report(results)


if __name__ == "__main__":
    main()
