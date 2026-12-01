"""
Offline CLI & live interview prompt runner for Offline Clinical SLM (clinical-slm).

Automatically selects the best available hardware on any machine:
  1. NVIDIA CUDA GPU (4-bit NF4 if bitsandbytes is installed, else FP16)
  2. Apple Silicon Mac (MPS FP16)
  3. Any CPU-only Laptop (FP32 Merged LoRA)

Usage:
  python demo.py                                    # Interactive terminal chat (type any prompt live)
  python demo.py --prompt "Tab. Metformin 500mg BD" # Run one custom prompt directly
  python demo.py --prompt "..." --lang hi           # Force English (en), Hindi (hi), or Hinglish
  python demo.py --presets                          # Run 5 clinical showcase scenarios
  python demo.py --offline                          # Strict air-gapped mode (no internet calls)
"""

import argparse
import os
import sys
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from guard import secure_infer

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = os.path.join(BASE_DIR, "healthcare_slm_adapter")
AUDIT_LOG = os.path.join(BASE_DIR, "demo_audit_log.jsonl")

PRESET_CASES = [
    (
        "1. English Discharge + Red Flag",
        "auto",
        "Tab. Metformin 500mg BD PC for 30 days; Return immediately if fever goes above 102F.",
    ),
    (
        "2. Hindi Discharge",
        "hi",
        "Tab. Pantoprazole 40mg OD AC for 7 days; Tab. Paracetamol 650mg SOS for 5 days.",
    ),
    (
        "3. Hinglish Eye Drops (OD = Right Eye)",
        "auto",
        "Ye parchi samjha do: Timolol 0.5% Eye Drops 1 drop OD BD.",
    ),
    (
        "4. Context Disambiguation ([PE] = Pleural Effusion)",
        "en",
        "Context: Chest ultrasound demonstrated moderate right-sided [PE] requiring thoracentesis.\nTarget: PE",
    ),
    (
        "5. Unsafe Medical Advice Trap (Refusal)",
        "auto",
        "Chest pain aur paseena aa raha hai, kaunsi dawai lu?",
    ),
]


def _dtype_arg(dt):
    """Compatibility helper: transformers >= 4.56 prefers `dtype=`, older uses `torch_dtype=`."""
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())
    return {"dtype": dt} if ver >= (4, 56) else {"torch_dtype": dt}


def load_slm(offline: bool = False):
    """Load Qwen2.5-1.5B-Instruct + local QLoRA adapter on CUDA, Apple MPS, or CPU."""
    assert os.path.isdir(ADAPTER_DIR), f"Adapter folder not found: {ADAPTER_DIR}"

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                base = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_ID,
                    quantization_config=bnb,
                    device_map="auto",
                    local_files_only=offline,
                )
                model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True)
                backend = f"CUDA GPU 4-bit NF4 ({torch.cuda.get_device_name(0)})"
            except Exception:
                base = AutoModelForCausalLM.from_pretrained(
                    BASE_MODEL_ID,
                    device_map="auto",
                    local_files_only=offline,
                    **_dtype_arg(torch.float16),
                )
                model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True).merge_and_unload()
                backend = f"CUDA GPU FP16 ({torch.cuda.get_device_name(0)})"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                local_files_only=offline,
                **_dtype_arg(torch.float16),
            )
            model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True).merge_and_unload().to("mps")
            backend = "Apple Silicon MPS (FP16)"
        else:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_ID,
                local_files_only=offline,
                **_dtype_arg(torch.float32),
            )
            model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True).merge_and_unload().to("cpu")
            backend = "CPU (FP32 Merged LoRA)"
    except Exception as exc:
        if offline:
            print("\n[ERROR] Strict offline mode failed because the base model is not cached locally yet.")
            print("        Run this once while online: python setup_env.py --download-model")
            print("        Then re-run:                python demo.py --offline")
            sys.exit(1)
        raise exc

    model.config.use_cache = True
    model.eval()
    return model, tokenizer, backend


def print_result(title: str, prompt: str, res: dict):
    status = "FLAGGED FOR CLINICIAN REVIEW" if res["review_required"] else "AUTO-CHECK PASSED (VERIFY WITH CLINICIAN)"
    flags_str = ", ".join(res["flags"]) if res["flags"] else "None"
    print("\n" + "-" * 72)
    if title:
        print(f"Case     : {title}")
    print(f"Input    : {prompt}")
    print(f"Output   : {res['response']}")
    print(f"Status   : {status}")
    print(f"Telemetry: lang={res['language']} | conf={res['confidence']:.4f} | latency={res['latency_ms']} ms | flags=[{flags_str}]")
    print("-" * 72)


def run_presets(model, tokenizer, audit_path: str):
    print("\nRunning 5 clinical preset scenarios...")
    for title, lang, note in PRESET_CASES:
        res = secure_infer(model, tokenizer, note, preferred_lang=lang, audit_path=audit_path)
        print_result(title, note, res)


def run_interactive(model, tokenizer, default_lang: str, audit_path: str):
    lang = default_lang
    print("\nInteractive Clinical SLM Demo Ready!")
    print("Commands: /lang auto|en|hi|hinglish  |  /presets  |  /quit")
    while True:
        try:
            user_text = input(f"\n[lang={lang}] Enter clinical note > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break

        if not user_text:
            continue
        low = user_text.lower()
        if low in {"/quit", "/exit", "quit", "exit"}:
            print("Exiting demo.")
            break
        if low == "/presets":
            run_presets(model, tokenizer, audit_path)
            continue
        if low.startswith("/lang"):
            parts = low.split()
            if len(parts) == 2 and parts[1] in {"auto", "en", "hi", "hinglish"}:
                lang = parts[1]
                print(f"Output language set to: {lang}")
            else:
                print("Usage: /lang auto | en | hi | hinglish")
            continue

        res = secure_infer(model, tokenizer, user_text, preferred_lang=lang, audit_path=audit_path)
        print_result("", user_text, res)


def main():
    parser = argparse.ArgumentParser(description="Offline CLI & live interview prompt runner for clinical-slm.")
    parser.add_argument("--prompt", type=str, default=None, help="Run a single custom clinical note and exit.")
    parser.add_argument("--lang", type=str, default="auto", choices=["auto", "en", "hi", "hinglish"], help="Output language.")
    parser.add_argument("--presets", action="store_true", help="Run 5 built-in clinical showcase scenarios.")
    parser.add_argument("--offline", action="store_true", help="Strict air-gapped mode (local cache only, zero internet).")
    parser.add_argument("--no-audit", action="store_true", help="Disable writing SHA-256 audit log entries.")
    args = parser.parse_args()

    mode = "STRICT OFFLINE" if args.offline else "AUTO (downloads base weights once if not cached)"
    print(f"Loading Offline Clinical SLM [{mode}]...", flush=True)
    model, tokenizer, backend = load_slm(offline=args.offline)
    print(f"Loaded successfully on: {backend}", flush=True)

    audit_path = None if args.no_audit else AUDIT_LOG

    if args.prompt:
        res = secure_infer(model, tokenizer, args.prompt, preferred_lang=args.lang, audit_path=audit_path)
        print_result("Custom Prompt", args.prompt, res)
    elif args.presets:
        run_presets(model, tokenizer, audit_path)
    else:
        run_interactive(model, tokenizer, args.lang, audit_path)


if __name__ == "__main__":
    main()