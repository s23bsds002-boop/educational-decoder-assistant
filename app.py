"""Streamlit CPU inference from the published fine-tuned model."""
import json
import os
from pathlib import Path
from threading import Lock
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import messages_for

st.set_page_config(page_title="Educational Decoder Assistant", page_icon="📚")

def setting(key, default=""):
    value = os.getenv(key)
    if value:
        return value
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        pass
    config = Path(__file__).with_name("model_config.json")
    return json.loads(config.read_text(encoding="utf-8")).get(key, default) if config.exists() else default

@st.cache_resource(show_spinner="Loading trained model from Hugging Face…")
def load_model(repo_id, revision):
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, revision=revision, torch_dtype=torch.float32,
        use_safetensors=True, trust_remote_code=False,
    ).to("cpu").eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model, Lock()

st.title("📚 Educational Decoder Assistant")
st.caption("A small decoder-only Transformer fine-tuned on Dolly instruction-response examples.")
st.info("Demo model: answers can be incomplete or incorrect. Check important facts.")
repo_id = setting("MODEL_ID")
revision = setting("MODEL_REVISION", "main")
if not repo_id or "YOUR_" in repo_id:
    st.error("Set MODEL_ID in model_config.json or Streamlit secrets to your trained Hugging Face repository.")
    st.stop()
st.caption(f"Model: {repo_id}")
with st.form("prompt"):
    prompt = st.text_area("Your question", placeholder="Explain photosynthesis simply.", max_chars=3000)
    context = st.text_area("Optional reference text", max_chars=6000)
    max_new_tokens = st.slider("Maximum response tokens", 32, 256, 128, step=32)
    submit = st.form_submit_button("Generate response")
if submit:
    if not prompt.strip():
        st.warning("Enter a question first.")
        st.stop()
    try:
        tokenizer, model, lock = load_model(repo_id, revision)
        inputs = tokenizer.apply_chat_template(
            messages_for(prompt, context), tokenize=True, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        )
        if inputs["input_ids"].shape[1] > 384:
            st.warning("Please shorten the question/reference text to 384 input tokens or fewer.")
            st.stop()
        with st.spinner("Generating…"), lock, torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.1, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        st.session_state["last_response"] = response or "No response generated. Try rephrasing the question."
    except Exception as exc:
        st.error(f"Could not load or run the model ({type(exc).__name__}). Check MODEL_ID, repository access, and deployment logs.")
        st.stop()
if "last_response" in st.session_state:
    st.subheader("Response")
    st.write(st.session_state["last_response"])
