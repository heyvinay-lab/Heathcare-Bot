"""
4-bit NF4 QLoRA supervised fine-tuning (SFT) pipeline for Offline Clinical SLM.

Model & Adaptation:
  - Base Model : Qwen/Qwen2.5-1.5B-Instruct (4-bit NF4 quantized, FP16 compute)
  - Method     : QLoRA (r=16, lora_alpha=32, dropout=0.05) on attention & MLP projections
  - Trainable  : 18,464,768 / 1,562,179,072 parameters (1.1820%)
  - Loss Mask  : Cross-entropy computed strictly on assistant tokens (prompt masked with -100)

Usage:
  python train.py             # Inspect saved QLoRA config, convergence & verify adapter (fast, offline)
  python train.py --retrain   # Run full 4-bit QLoRA fine-tuning from scratch on CUDA GPU (~35 min on T4)
"""

import argparse
import json
import os
import sys
import time
import torch
from torch.utils.data import Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "healthcare_slm_adapter")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOSS_PLOT_PATH = os.path.join(BASE_DIR, "loss_curve.png")

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LEN = 512
EPOCHS = 1
LR = 2e-4
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SFTDataset(Dataset):
    """Tokenizes (system, user, assistant) chat turns and masks prompt tokens with -100."""

    def __init__(self, rows: list, tokenizer, max_len: int = MAX_LEN):
        self.samples = []
        for r in rows:
            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": r["system"]},
                    {"role": "user", "content": r["user"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(r["assistant"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

            input_ids = (prompt_ids + answer_ids)[:max_len]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]

            # Skip any row where the assistant response was completely truncated
            if any(lbl != -100 for lbl in labels):
                self.samples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collator(pad_id: int):
    """Dynamically pads each batch to the longest sequence in that batch."""

    def collate(batch):
        max_b = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_n = max_b - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def save_loss_curve(log_history: list, out_path: str = LOSS_PLOT_PATH):
    """Render training vs. validation cross-entropy loss curve PNG."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping loss_curve.png plot.", flush=True)
        return

    train_pts = [(x["step"], x["loss"]) for x in log_history if "loss" in x]
    val_pts = [(x["step"], x["eval_loss"]) for x in log_history if "eval_loss" in x]
    if not train_pts or not val_pts:
        return

    plt.figure(figsize=(7, 4))
    plt.plot([s for s, _ in train_pts], [l for _, l in train_pts], marker="o", label="Train Loss")
    plt.plot([s for s, _ in val_pts], [l for _, l in val_pts], marker="s", label="Validation Loss")
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss (Assistant Tokens Only)")
    plt.title("Qwen2.5-1.5B QLoRA Fine-Tuning Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved loss curve -> {out_path}", flush=True)


def run_qlora_training():
    """Execute 4-bit NF4 QLoRA fine-tuning on a single CUDA GPU (< 8 GB VRAM)."""
    if not torch.cuda.is_available():
        print("[ERROR] CUDA GPU is required for 4-bit QLoRA training (--retrain).", flush=True)
        print("        Your trained adapter is already saved in healthcare_slm_adapter/.", flush=True)
        print("        Run `python train.py` (without --retrain) to inspect saved training metrics.", flush=True)
        sys.exit(1)

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = SFTDataset(load_jsonl(os.path.join(DATA_DIR, "train.jsonl")), tokenizer)
    val_ds = SFTDataset(load_jsonl(os.path.join(DATA_DIR, "val.jsonl")), tokenizer)
    print(f"Tokenized -> train: {len(train_ds)}, val: {len(val_ds)}", flush=True)

    args = TrainingArguments(
        output_dir=CHECKPOINT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        fp16=True,
        optim="paged_adamw_8bit",
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_collator(tokenizer.pad_token_id),
    )

    trainer.train()

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    elapsed_min = round((time.time() - t0) / 60, 2)

    history = {
        "base_model": BASE_MODEL_ID,
        "peak_train_vram_gb": peak_vram_gb,
        "train_minutes": elapsed_min,
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(OUT_DIR, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_loss_curve(trainer.state.log_history, LOSS_PLOT_PATH)
    print(f"\nDone in {elapsed_min} min | Peak Training VRAM: {peak_vram_gb} GB", flush=True)
    print(f"Adapter saved to: {OUT_DIR}", flush=True)


def inspect_saved_training():
    """Verify saved adapter weights and print training convergence summary (offline, <1s)."""
    weights_path = os.path.join(OUT_DIR, "adapter_model.safetensors")
    cfg_path = os.path.join(OUT_DIR, "adapter_config.json")
    hist_path = os.path.join(OUT_DIR, "train_history.json")

    for p in [weights_path, cfg_path, hist_path]:
        assert os.path.isfile(p), f"Missing trained artifact: {p}. Run `python train.py --retrain` on a GPU."

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(hist_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    train_pts = [(x["step"], x["loss"]) for x in hist["log_history"] if "loss" in x]
    val_pts = [(x["step"], x["eval_loss"]) for x in hist["log_history"] if "eval_loss" in x]
    weights_mb = os.path.getsize(weights_path) / (1024 * 1024)

    print("=" * 68)
    print("  QLoRA Fine-Tuning Summary & Saved Adapter Verification")
    print("=" * 68)
    print(f"Base Model         : {hist['base_model']}")
    print(f"LoRA Config        : r={cfg['r']}, alpha={cfg['lora_alpha']}, dropout={cfg['lora_dropout']}")
    print(f"Target Modules     : {', '.join(cfg['target_modules'])}")
    print(f"Adapter Weights    : {weights_mb:.2f} MB ({weights_path})")
    print(f"Training Time      : {hist['train_minutes']} min (1 Epoch, {train_pts[-1][0]} steps)")
    print(f"Peak Training VRAM : {hist['peak_train_vram_gb']} GB  (Target: < 8.0 GB)")
    print(f"Train Loss         : {train_pts[0][1]:.4f} (step {train_pts[0][0]}) -> {train_pts[-1][1]:.4f} (step {train_pts[-1][0]})")
    print(f"Validation Loss    : {val_pts[0][1]:.4f} (step {val_pts[0][0]}) -> {val_pts[-1][1]:.4f} (step {val_pts[-1][0]})")
    assert hist["peak_train_vram_gb"] < 8.0, "Training VRAM exceeded 8 GB ceiling!"

    print("\n[PASS] Saved QLoRA adapter verified and ready for inference/benchmarking.")
    print("       (Pass `--retrain` on a CUDA GPU only if you wish to re-run training from scratch.)")
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning & artifact verification for clinical-slm.")
    parser.add_argument("--retrain", action="store_true", help="Re-run 4-bit QLoRA training from scratch on CUDA GPU.")
    args = parser.parse_args()

    if args.retrain:
        run_qlora_training()
    else:
        inspect_saved_training()


if __name__ == "__main__":
    main()