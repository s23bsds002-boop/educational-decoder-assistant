# Educational Decoder Assistant

A decoder-only Transformer project for educational Q&A and general instruction following.

## Project status
The application and training source are published. A T4 Colab training run has been launched; training completion, trained model publication and live app deployment have not yet been verified. The model_config.json placeholder must be replaced with the trained repository and verified commit after publication.

## Architecture and data
Base model: [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), 135M parameters, Apache 2.0.
Dataset: [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC BY-SA 3.0, attributed to Databricks and contributors. This is a general instruction dataset covering QA, summarization, extraction, brainstorming and writing; it is not education-only.

Training removes empty rows and exact input duplicates before a seeded 90/10 training/validation split. Inputs use the model chat template. Prompt and padding labels are masked with -100. Genuine end tokens remain supervised. Long prompts are skipped; long responses are truncated without fabricating an end token. Full parameter fine-tuning uses 6,000 selected rows, two epochs, 512-token sequences, learning rate 2e-5, batch size four, and gradient accumulation of four. Actual retained row counts and upstream revisions are recorded in metrics.json. Validation loss selects the saved checkpoint; validation is not an independent test set.

## Run training in Colab
Use a T4 GPU. Install requirements-train.txt, which preserves Colab's GPU PyTorch. Upload or clone this source repository and run:

    python -m pip install -r requirements-train.txt
    python train.py --output-dir /content/trained_model --max-samples 6000 --epochs 2

The separate self-contained Colab notebook supplied with the project also writes these source files and runs each stage. Set max-samples to 0 to use all cleaned rows. Training writes full safetensors weights, tokenizer/configuration, a model card, measured metrics, split hashes and generated examples. Keep checkpoints on Google Drive if you need to resume interrupted training.

## Publish to Hugging Face
Log in using the huggingface_hub login widget with your own repository write token; never commit tokens. Run:

    python publish.py --repo-id YOUR_HF_USERNAME/educational-decoder-assistant --model-dir /content/trained_model

The script creates a public repository and uploads the trained artifacts. It reloads the exact published revision anonymously using a fresh cache and generates a response. Replace model_config.json with the generated configuration.

## Run the Streamlit app
Use Python 3.11:

    python -m venv .venv
    python -m pip install -r requirements.txt
    streamlit run app.py

Activate the virtual environment before installation. requirements.txt supplies CPU PyTorch for Linux/Windows hosting; on macOS install torch==2.8.0 from PyPI instead of the CPU-wheel line. Model weights are loaded from your trained Hugging Face repository.

## Deploy through GitHub
At [Streamlit Community Cloud](https://share.streamlit.io/) create an app from this repository, branch main, entry point app.py, Python 3.11. Use the generated model_config.json or configure MODEL_ID and MODEL_REVISION in Streamlit secrets. Make the app public and test its URL while signed out. Generate at least three answers and verify the Hugging Face repository can also be accessed without signing in.

## Limitations and evidence
This small English-language model may hallucinate, repeat, or produce incomplete answers. Validation loss/perplexity do not establish factual correctness. Inspect actual sample_outputs.json and metrics.json; no results are claimed until training finishes. Preserve the actual model, GitHub and deployed app URLs as project evidence.

Dolly attribution and share-alike terms: https://creativecommons.org/licenses/by-sa/3.0/. The trained model card retains base model and dataset attribution. See the upstream cards for full provenance and terms.
