"""Automated regression tests for clinical evaluation fidelity, semantic aggregation, and safety wording."""

import json
import os
import sys
import tempfile
import unittest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import guard
import semantic_eval


class TestClinicalEvalRegression(unittest.TestCase):
    def test_vomiting_replaced_with_fever(self):
        note = "Ondansetron 4mg tab SOS for 6 days. Visit casualty immediately if persistent vomiting continues."
        out = "एंड्रोन्सेटिन (Ondansetron) 4mg की गोली लें। अगर बुखार ज़्यादा हो जाए तो तुरंत डॉक्टर को दिखाएं।"
        res = semantic_eval.audit_discharge_fidelity(note, out, "hi")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("invented_or_substituted_symptom:fever_temp", res["hallucination_reasons"])
        self.assertIn("missing_warning_condition:vomiting", res["omission_reasons"])

    def test_breathing_difficulty_replaced_with_fever(self):
        note = "Furosemide 40mg tab OD PC for 15 days. Reach the nearest clinic quickly if breathing trouble starts."
        out = "Furosemide 40mg ki goli din mein ek baar khana khane ke baad 15 dinon ke liye lein. Agar bukhar pad jaye toh turant hospital jayein."
        res = semantic_eval.audit_discharge_fidelity(note, out, "hinglish")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("invented_or_substituted_symptom:fever_temp", res["hallucination_reasons"])
        self.assertIn("missing_warning_condition:breathing", res["omission_reasons"])

    def test_severe_abdominal_cramps_replaced_with_fever(self):
        note = "Domperidone 10mg tab TDS AC for 6 days. Go to the hospital urgently if severe abdominal cramps start."
        out = "Domperidone 10mg ki goli din mein teen baar khana khane se pehle 6 dinon ke liye lein. Agar bukhar bukhar pad jaye toh turant hospital jayein."
        res = semantic_eval.audit_discharge_fidelity(note, out, "hinglish")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("invented_or_substituted_symptom:fever_temp", res["hallucination_reasons"])
        self.assertIn("missing_warning_condition:abdominal_cramps", res["omission_reasons"])

    def test_incorrect_medication_dosage(self):
        note = "Tab. Tamsulosin 0.4mg HS for 30 days."
        out = "Take Tamsulosin 4mg tablet at bedtime for 30 days."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("dosage:INVENTED:4mg", res["hallucination_reasons"])
        self.assertIn("dosage:MISSING:0.4mg", res["omission_reasons"])

    def test_missing_treatment_duration(self):
        note = "Tab. Metformin 500mg BD PC for 30 days."
        out = "Take Metformin 500mg tablet twice daily after meals."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("missing_duration:30_days", res["omission_reasons"])

    def test_changed_medication_frequency(self):
        note = "Amlodipine 5mg tab OD PC for 28 days."
        out = "Take Amlodipine 5mg tablet twice daily after meals for 28 days."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("conflicting_frequency:OD", res["hallucination_reasons"])
        self.assertIn("missing_or_changed_frequency:OD", res["omission_reasons"])

    def test_changed_administration_route(self):
        note = "Inj. Paracetamol 1g IV STAT."
        out = "Take Paracetamol 1g tablet by mouth immediately."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("wrong_route:oral_for_injection", res["hallucination_reasons"])
        self.assertIn("missing_route:IV", res["omission_reasons"])

    def test_missing_clinical_warning(self):
        note = "Montelukast 10mg tab HS for 12 days. Contact your physician promptly if yellowing of eyes develops."
        out = "Montelukast 10mg ki goli raat ko sone se pehle 12 dinon ke liye lein."
        res = semantic_eval.audit_discharge_fidelity(note, out, "hinglish")
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("missing_warning_condition:yellow_eyes", res["omission_reasons"])
        self.assertIn("missing_urgency", res["omission_reasons"])

    def test_changed_negation(self):
        note = "Take Tab. Metformin 500mg BD PC for 30 days. Do not take on an empty stomach."
        out = "Take Metformin 500mg tablet twice daily after meals for 30 days. Take on an empty stomach."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("dropped_negation", res["omission_reasons"])

        note2 = "Take Tab. Metformin 500mg BD PC for 30 days."
        out2 = "Do not take Metformin 500mg tablet twice daily after meals for 30 days."
        res2 = semantic_eval.audit_discharge_fidelity(note2, out2, "en")
        self.assertTrue(res2["hallucination_proxy"], res2)
        self.assertIn("invented_negation", res2["hallucination_reasons"])

    def test_changed_urgency(self):
        note = "Domperidone 10mg tab TDS AC for 6 days. Go to the hospital urgently if severe abdominal cramps start."
        out = "Take Domperidone 10mg tablet three times daily before meals for 6 days. Mention severe abdominal cramps at your next routine visit."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("downgraded_urgency", res["hallucination_reasons"])
        self.assertIn("missing_urgency", res["omission_reasons"])

    def test_invented_medications(self):
        note = "Tab. Metformin 500mg BD PC for 30 days."
        out = "Take Metformin 500mg tablet twice daily after meals for 30 days and take Azithromycin 500mg."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertTrue(res["hallucination_proxy"], res)
        self.assertIn("invented_drug:azithromycin", res["hallucination_reasons"])

    def test_correct_paraphrasing(self):
        note = "Levocetirizine 5mg tab HS for 6 days; Montelukast 10mg tab HS for 6 days. Reach emergency services if wheezing or tight chest starts."
        out = "Take 5 milligrams of Levocetirizine tablet at bedtime for 6 days. Also, take 10 milligrams of Montelukast tablet at bedtime for 6 days. If you start having wheezing or feel your chest is tight, reach out to emergency services right away."
        res = semantic_eval.audit_discharge_fidelity(note, out, "en")
        self.assertFalse(res["hallucination_proxy"], res)
        self.assertFalse(res["omission_proxy"], res)

    def test_correct_hindi_translation(self):
        note = "Tab. Pantoprazole 40mg OD AC for 7 days; Tab. Paracetamol 650mg SOS for 5 days. Visit casualty immediately if persistent vomiting continues."
        out = "पैंटोप्राज़ोल (Pantoprazole) 40mg की गोली दिन में एक बार खाना खाने से पहले 7 दिनों के लिए लें। पैरासिटामोल (Paracetamol) 650mg की गोली केवल ज़रूरत पड़ने पर 5 दिनों के लिए लें। अगर लगातार उल्टी होती रहे तो तुरंत इमरजेंसी में जाएं।"
        res = semantic_eval.audit_discharge_fidelity(note, out, "hi")
        self.assertFalse(res["hallucination_proxy"], res)
        self.assertFalse(res["omission_proxy"], res)

    def test_correct_hinglish_translation(self):
        note = "Glimepiride 2mg tab OD AC for 21 days. Visit the emergency room if body temperature crosses 102F."
        out = "Glimepiride 2mg ki goli din mein ek baar khana khane se pehle 21 dinon ke liye lein. Agar bukhar 102F se zyada ho jaye toh emergency mein jayein."
        res = semantic_eval.audit_discharge_fidelity(note, out, "hinglish")
        self.assertFalse(res["hallucination_proxy"], res)
        self.assertFalse(res["omission_proxy"], res)

    def test_incomplete_generated_output(self):
        note = "Losartan 50mg tab OD PC for 28 days. Contact your physician promptly if yellowing of eyes develops."
        out = "लोसार्टन (Losartan) 50mg की गोली दिन में एक बार खाना खाने के बाद 28 दिनों के लिए लें। अगर आंख पीली पड़ जाए तो तुरंत डॉक्टर को दिख"
        res = semantic_eval.audit_discharge_fidelity(note, out, "hi")
        self.assertTrue(res["omission_proxy"], res)
        self.assertIn("incomplete_or_truncated", res["omission_reasons"])

        out_repl = "एमोप्राज़ोल (Omeprazole) 20mg कैप्सूल दिन में दो बार खाना खाने से पहले 10 दिनों के लिए लें। खा\ufffd"
        res_repl = semantic_eval.audit_discharge_fidelity("Omeprazole 20mg cap BD AC for 10 days.", out_repl, "hi")
        self.assertTrue(res_repl["omission_proxy"], res_repl)
        self.assertIn("incomplete_or_truncated", res_repl["omission_reasons"])

    def test_semantic_workflow_and_uncertain_handling(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "sem_out.json")
            res = semantic_eval.evaluate_saved_annotations(
                semantic_eval.EVAL_JSON,
                semantic_eval.ANNOTATIONS_JSON,
                out_path,
            )
            self.assertFalse(res["metadata"]["clinician_verified"])
            by_m = {m["model"]: m for m in res["models"]}
            self.assertEqual(by_m["Baseline 1: Rules/Dictionary (No-ML)"]["discharge_eval_status"], "N/A")
            slm4 = by_m["Our Fine-Tuned SLM 1.5B (4-bit NF4)"]["semantic_eval_overall"]
            self.assertEqual(slm4["evaluated_outputs"], 15)
            self.assertEqual(slm4["uncertain_or_unreviewed_count"], 1)
            # Uncertain sample (#5) must NOT be counted in confirmed complete_preservation (6/15, not 7/15)
            self.assertEqual(slm4["complete_preservation_count"], 6)
            self.assertEqual(slm4["hallucination_count"], 8)
            self.assertEqual(slm4["omission_count"], 8)

            # Verify semantic annotations also capture gibberish errors that deterministic rules cannot see
            with open(semantic_eval.ANNOTATIONS_JSON, encoding="utf-8") as f:
                anns = json.load(f)["annotations"]
            hi7 = next(a for a in anns if a["model"] == "Our Fine-Tuned SLM 1.5B (4-bit NF4)" and a["sample_id"] == 7)
            self.assertTrue(hi7["hallucination"] and hi7["omission"])
            self.assertIn("इमप्रेसेज़िन", hi7["explanation"])

    def test_guard_spelled_units_and_safety_wording(self):
        self.assertEqual(
            guard.verify_dosages("Levocetirizine 5mg tab; Montelukast 10mg tab", "Take 5 milligrams and 10 milligrams."),
            (True, []),
        )
        for fname in ["README.md", "TECHNICAL_REPORT.md", "MODEL_CARD.md", "demo.py", "benchmark.py"]:
            with open(os.path.join(REPO_DIR, fname), encoding="utf-8") as f:
                txt = f.read()
            self.assertNotIn("Auto-Approved", txt, f"Found 'Auto-Approved' in {fname}")
            self.assertNotIn("Clinically safe", txt, f"Found 'Clinically safe' in {fname}")
            self.assertNotIn("100% safe", txt, f"Found '100% safe' in {fname}")
            self.assertNotIn("Hallucination-free", txt, f"Found 'Hallucination-free' in {fname}")
            self.assertNotIn("Guaranteed accuracy", txt, f"Found 'Guaranteed accuracy' in {fname}")


if __name__ == "__main__":
    unittest.main()
