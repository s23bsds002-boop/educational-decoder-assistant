"""Full parameter causal LM fine-tuning. Intended for a Colab GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from common import BASE_MODEL, DATASET_ID, ResponseCollator, encode_example, messages_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="trained_model")
    parser.add_argument("--max-samples", type=int, default=6000,
                        help="0 uses all cleaned rows")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--resume", default=None, help="Checkpoint directory")
    args = parser.parse_args()
    if args.max_samples < 0 or args.epochs <= 0 or args.max_length < 32 or args.batch_size < 1:
        parser.error("Use nonnegative max-samples, positive epochs/batch-size, max-length >=32")

    import torch
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Select Runtime > Change runtime type > T4 GPU in Colab first.")
    set_seed(42)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    base_revision = api.model_info(BASE_MODEL).sha
    data_revision = api.dataset_info(DATASET_ID).sha
    raw = load_dataset(DATASET_ID, revision=data_revision, split="train")
    print("Original rows:", len(raw), "Columns:", raw.column_names)
    print("Example:", json.dumps(raw[0], ensure_ascii=False, indent=2))
    print("Categories:", sorted(set(raw["category"])))
    # Deduplicate by the exact input before splitting, keeping even differing
    # responses to the same prompt from crossing split boundaries.
    seen = set()
    keep = []
    for i, row in enumerate(raw):
        key = (row["instruction"].strip(), row["context"].strip())
        if key[0] and row["response"].strip() and key not in seen:
            seen.add(key)
            keep.append(i)
    cleaned = raw.select(keep).shuffle(seed=42)
    if args.max_samples:
        cleaned = cleaned.select(range(min(args.max_samples, len(cleaned))))
    splits = cleaned.train_test_split(test_size=0.1, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=base_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    encoded = splits.map(
        lambda row: encode_example(row, tokenizer, args.max_length),
        remove_columns=raw.column_names, desc="Tokenizing and masking prompts",
    ).filter(lambda row: bool(row["input_ids"]))
    if min(len(encoded["train"]), len(encoded["test"])) < 1:
        raise RuntimeError("No usable data; increase max-length or max-samples.")
    print("Usable training/validation rows:", len(encoded["train"]), len(encoded["test"]))
    manifest = {}
    for name, split in splits.items():
        manifest[name] = [hashlib.sha256(json.dumps(
            [r["instruction"].strip(), r["context"].strip()], ensure_ascii=False
        ).encode()).hexdigest() for r in split]
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    bf16 = torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=base_revision,
        torch_dtype=torch.bfloat16 if bf16 else torch.float32,
        attn_implementation="sdpa",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.05,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=not bf16, bf16=bf16,
        gradient_checkpointing=True,
        logging_steps=25, report_to="none", seed=42, data_seed=42,
        dataloader_num_workers=0, save_safetensors=True,
    )
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=encoded["train"], eval_dataset=encoded["test"],
        data_collator=ResponseCollator(tokenizer), processing_class=tokenizer,
    )
    baseline = trainer.evaluate()
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    final = trainer.evaluate()
    metrics = {
        "baseline_validation_loss": baseline["eval_loss"],
        "final_validation_loss": final["eval_loss"],
        "response_token_perplexity": math.exp(min(final["eval_loss"], 80)),
        "train_rows": len(encoded["train"]), "validation_rows": len(encoded["test"]),
        "selected_rows_before_length_filter": len(cleaned),
        "base_model": BASE_MODEL, "base_revision": base_revision,
        "dataset": DATASET_ID, "dataset_revision": data_revision,
        "config": vars(args), "train_metrics": train_result.metrics,
        "note": "Perplexity is on unmasked response tokens; validation is not an independent test set.",
    }
    model.config.use_cache = True
    trainer.save_model(str(out))
    tokenizer.save_pretrained(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    model.eval()
    prompts = ["Explain photosynthesis to a beginner.",
               "What is the difference between RAM and storage?",
               "Give three tips for studying effectively."]
    examples = []
    for prompt in prompts:
        inputs = tokenizer.apply_chat_template(
            messages_for(prompt), tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        ).to(model.device)
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        examples.append({"prompt": prompt, "response": tokenizer.decode(
            result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)})
    (out / "sample_outputs.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    card = f'''---
language: en
license: cc-by-sa-3.0
base_model: {BASE_MODEL}
datasets:
- {DATASET_ID}
pipeline_tag: text-generation
tags:
- education
- causal-lm
---
# Educational Decoder Assistant

Full parameter fine-tuning of [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL})
using [{DATASET_ID}](https://huggingface.co/datasets/{DATASET_ID}).
This is an educational demonstration of instruction following, not a specialist tutor.

## Data and attribution
Dolly 15k was created by Databricks employees and includes general QA,
summarization, extraction, classification, brainstorming, and writing.
Databricks dataset: CC BY-SA 3.0 (https://creativecommons.org/licenses/by-sa/3.0/).
The underlying SmolLM2 model is Apache 2.0. This fine-tuned release is
distributed under CC BY-SA 3.0 with the original base attribution retained here.
See the original model and dataset cards for provenance and terms.

## Preparation and training
Empty examples removed, exact input duplicates removed before a 90/10 split.
Seed 42; long prompts skipped; responses truncated to the remaining token budget.
Loss covers assistant response tokens and a true end token when it fits;
prompt and padding labels are -100. Causal label shifting is performed by the model.
Selected data rows: {len(cleaned)}. Usable train: {len(encoded['train'])};
usable validation: {len(encoded['test'])}.
Epochs: {args.epochs}; learning rate: 2e-5; effective batch size: {args.batch_size * 4};
sequence length: {args.max_length}. Best validation checkpoint is saved.
Base revision: {base_revision}. Dataset revision: {data_revision}.

## Evaluation
Baseline validation loss: {metrics['baseline_validation_loss']:.4f}.
Final validation loss: {metrics['final_validation_loss']:.4f}.
Response-token perplexity: {metrics['response_token_perplexity']:.4f}.
See metrics.json and sample_outputs.json. These metrics do not establish
factual correctness or improved educational usefulness. Validation was used
for checkpoint selection and is not an untouched test set.

## Usage
Load this repository with AutoTokenizer.from_pretrained and
AutoModelForCausalLM.from_pretrained. Use the tokenizer chat template with
system prompt: "You are a helpful educational assistant. Give clear, concise answers."
The companion Streamlit project provides the complete inference implementation.

## Limitations
135M parameters; short context during fine-tuning; English only.
Answers may be inaccurate, biased, repetitive, or incomplete. Human review
is necessary. Not evaluated for medical, legal, or other consequential decisions.
'''
    (out / "README.md").write_text(card, encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Saved complete model, tokenizer, card, metrics, and examples to", out.resolve())


if __name__ == "__main__":
    main()

