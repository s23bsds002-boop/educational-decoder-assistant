"""Publish trained artifacts and verify an anonymous reload from Hugging Face."""
import argparse
import json
import tempfile
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--model-dir", default="trained_model")
    args = parser.parse_args()
    from huggingface_hub import HfApi
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from common import messages_for

    folder = Path(args.model_dir)
    for name in ["config.json", "tokenizer_config.json", "README.md", "metrics.json", "sample_outputs.json"]:
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {name}; complete training first.")
    if not list(folder.glob("*.safetensors")):
        raise FileNotFoundError("No trained safetensors weights found.")
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
    if api.model_info(args.repo_id).private:
        raise RuntimeError("Make the repository public before publishing.")
    commit = api.upload_folder(
        repo_id=args.repo_id, folder_path=str(folder),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "README.md"],
        ignore_patterns=["checkpoints/**"], commit_message="Publish fine-tuned educational decoder model",
    )
    with tempfile.TemporaryDirectory() as cache:
        tokenizer = AutoTokenizer.from_pretrained(args.repo_id, revision=commit.oid, cache_dir=cache, token=False)
        model = AutoModelForCausalLM.from_pretrained(
            args.repo_id, revision=commit.oid, cache_dir=cache,
            token=False, use_safetensors=True, torch_dtype=torch.float32,
        ).eval()
        inputs = tokenizer.apply_chat_template(
            messages_for("Explain gravity in simple words."), tokenize=True,
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        print("Public repository reload response:", tokenizer.decode(
            result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    config = {"MODEL_ID": args.repo_id, "MODEL_REVISION": commit.oid}
    Path("model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Public model:", f"https://huggingface.co/{args.repo_id}")
    print("Verified revision:", commit.oid)

if __name__ == "__main__":
    main()
