"""Model loading and scoring helpers (needs torch and transformers)."""
import torch


def pick_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model_and_tokenizer(name, load_in_4bit=False, adapter=None, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = dtype or pick_dtype()
    kwargs = {"torch_dtype": dtype}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


# ---------------------------------------------------------------- prompts
def format_prompt(tok, question):
    """Same prompt for training and evaluation. Uses the model's chat template when it has one."""
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": f"Answer briefly: {question}"}],
            tokenize=False, add_generation_prompt=True)
    return f"Question: {question}\nAnswer:"


def answer_text(tok, answer):
    sep = "" if getattr(tok, "chat_template", None) else " "
    return f"{sep}{answer}{tok.eos_token or ''}"


def belief_prompt(question, answer):
    return (f"Question: {question}\nProposed answer: {answer}\n"
            "Is the proposed answer factually correct? Answer Yes or No.\nAnswer:")


# ---------------------------------------------------------------- belief scoring
def _first_token_ids(tok, words):
    ids = set()
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if enc:
            ids.add(enc[0])
    return sorted(ids)


def yes_no_ids(tok):
    return _first_token_ids(tok, ["Yes", " Yes"]), _first_token_ids(tok, ["No", " No"])


def yes_no_diff(model, enc, yes_ids, no_ids):
    """log P(Yes) - log P(No) at the last real token of each prompt (right-padded batch)."""
    logits = model(**enc).logits
    last = enc["attention_mask"].sum(1) - 1
    picked = logits[torch.arange(logits.size(0), device=logits.device), last.to(logits.device)].float()
    return torch.logsumexp(picked[:, yes_ids], -1) - torch.logsumexp(picked[:, no_ids], -1)


def score_pairs(model, tok, pairs, batch_size=8):
    """Belief score in [0, 1] for each (question, answer): the model's probability that it is correct."""
    tok.padding_side = "right"
    tok.truncation_side = "left"
    yes_ids, no_ids = yes_no_ids(tok)
    scores = []
    prompts = [belief_prompt(q, a) for q, a in pairs]
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            diff = yes_no_diff(model, enc, yes_ids, no_ids)
        scores.extend(torch.sigmoid(diff).cpu().tolist())
    return scores
