"""Step 3: LoRA fine-tune the base model on a chosen training file (run once unfiltered, once filtered)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,  # noqa: E402
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

from common import load_config, read_jsonl  # noqa: E402
from modeling import answer_text, format_prompt, pick_dtype  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def build_features(tok, rows, max_length):
    feats = []
    for r in rows:
        prompt_ids = tok(format_prompt(tok, r["question"]), add_special_tokens=False).input_ids
        answer_ids = tok(answer_text(tok, r["answer"]), add_special_tokens=False).input_ids
        ids = (prompt_ids + answer_ids)[:max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]  # learn the answer only
        if all(x == -100 for x in labels):
            continue
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", required=True, help="jsonl with question and answer fields")
    ap.add_argument("--output", required=True, help="where to save the LoRA adapter")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rows = read_jsonl(args.data)
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    features = build_features(tok, rows, cfg["max_length"])
    print(f"Training on {len(features)} examples from {args.data}")

    dtype = pick_dtype()
    kwargs = {"torch_dtype": dtype}
    if cfg["load_in_4bit"]:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **kwargs)
    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=str(Path(args.output) / "trainer_tmp"),
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        num_train_epochs=cfg["epochs"],
        learning_rate=cfg["learning_rate"],
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=cfg["seed"],
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=bool(cfg["load_in_4bit"]),
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=features,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()

    Path(args.output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    log_path = ROOT / "results" / f"train_log_{Path(args.output).name}.json"
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text(json.dumps({"data": args.data, "n_examples": len(features),
                                    "log_history": trainer.state.log_history}, indent=2))
    print("Saved adapter to", args.output, "and training log to", log_path)


if __name__ == "__main__":
    main()
