"""Shared training/inference formatting. Keep with app.py and train.py."""
SYSTEM_PROMPT = "You are a helpful educational assistant. Give clear, concise answers."
BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATASET_ID = "databricks/databricks-dolly-15k"

def messages_for(instruction, context=""):
    user = instruction.strip()
    if context and context.strip():
        user += "\n\nReference text:\n" + context.strip()
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]

def encode_example(row, tokenizer, max_length=512):
    prompt = tokenizer.apply_chat_template(
        messages_for(row["instruction"], row.get("context", "")),
        tokenize=True, add_generation_prompt=True,
    )
    answer = tokenizer(row["response"].strip(), add_special_tokens=False)["input_ids"]
    room = max_length - len(prompt)
    if room < 16 or not answer:
        return {"input_ids": [], "attention_mask": [], "labels": []}
    completion = (answer + [tokenizer.eos_token_id])[:room]
    ids = prompt + completion
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prompt) + completion}

class ResponseCollator:
    """Mask padding by position, preserving genuine EOS labels."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch
        batch = self.tokenizer.pad(
            [{"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
             for x in features], padding=True, return_tensors="pt",
        )
        width = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor(
            [x["labels"] + [-100] * (width - len(x["labels"])) for x in features],
            dtype=torch.long,
        )
        return batch
