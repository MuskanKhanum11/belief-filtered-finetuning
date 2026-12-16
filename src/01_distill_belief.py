"""Step 1 (optional): distil a large teacher's belief into a small student 'belief' model.

The teacher gives P(answer is correct) for every candidate pair. The student (a small model with a
LoRA adapter) is trained to reproduce those probabilities. Step 2 then uses the student as the filter.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import set_seed  # noqa: E402

from common import load_config, read_jsonl  # noqa: E402
from modeling import belief_prompt, load_model_and_tokenizer, score_pairs, yes_no_diff, yes_no_ids  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--output", default=str(ROOT / "outputs" / "belief_student"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    rows = read_jsonl(ROOT / "data" / "train_candidates.jsonl")
    pairs = [(r["question"], r["answer"]) for r in rows]

    # 1. Teacher labels (soft probabilities)
    print(f"Teacher {cfg['teacher_model']} is scoring {len(pairs)} pairs ...")
    teacher, t_tok = load_model_and_tokenizer(cfg["teacher_model"], cfg["load_in_4bit"])
    targets = score_pairs(teacher, t_tok, pairs, cfg["belief_batch_size"])
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Student learns to match the teacher
    student, s_tok = load_model_and_tokenizer(cfg["belief_model"], False, dtype=torch.float32)
    student = get_peft_model(student, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules="all-linear", task_type="CAUSAL_LM"))
    student.train()
    s_tok.padding_side, s_tok.truncation_side = "right", "left"
    yes_ids, no_ids = yes_no_ids(s_tok)
    optim = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=cfg["distill_lr"])
    prompts = [belief_prompt(q, a) for q, a in pairs]
    bs = cfg["belief_batch_size"]

    for epoch in range(cfg["distill_epochs"]):
        order = torch.randperm(len(prompts)).tolist()
        total = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = s_tok([prompts[j] for j in idx], return_tensors="pt", padding=True,
                        truncation=True, max_length=512).to(student.device)
            target = torch.tensor([targets[j] for j in idx], device=student.device)
            diff = yes_no_diff(student, enc, yes_ids, no_ids)
            loss = F.binary_cross_entropy_with_logits(diff, target)
            loss.backward()
            optim.step()
            optim.zero_grad()
            total += loss.item() * len(idx)
        print(f"epoch {epoch + 1}: distillation loss {total / len(order):.4f}")

    Path(args.output).mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.output)
    print("Saved student adapter to", args.output)


if __name__ == "__main__":
    main()
