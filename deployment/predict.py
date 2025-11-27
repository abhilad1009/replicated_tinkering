import os
import tarfile

import requests
import torch
from cog import BasePredictor, Input
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Config
BASE_MODEL_ID = "meta-llama/Meta-Llama-3-8B"  # Change to your target base model
CACHE_DIR = "checkpoints"


class Predictor(BasePredictor):
    def setup(self):
        """Load the base model into GPU memory once."""
        print(f"Loading base model: {BASE_MODEL_ID}...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.current_adapter = None

    def predict(
        self,
        prompt: str = Input(description="Input text for the model"),
        lora_weights_url: str = Input(
            description="URL to a .tar file containing Tinker LoRA weights",
            default=None,
        ),
        max_tokens: int = Input(default=512),
        temperature: float = Input(default=0.7),
    ) -> str:
        """Run inference, optionally applying a LoRA adapter."""

        # 1. Dynamic Adapter Loading
        model_to_run = self.base_model

        if lora_weights_url:
            print(f"📥 Found adapter URL. Downloading from {lora_weights_url}...")
            adapter_path = self._download_and_extract(lora_weights_url)

            # Load adapter onto base model
            print("✨ Applying LoRA adapter...")
            try:
                # We use PeftModel to wrap the base model
                model_to_run = PeftModel.from_pretrained(
                    self.base_model, adapter_path, adapter_name="tinker_run"
                )
            except Exception as e:
                print(f"Error loading adapter: {e}")
                return f"Error loading adapter: {e}"

        # 2. Inference
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.inference_mode():
            outputs = model_to_run.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
            )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # 3. Cleanup (Optional: detach adapter to keep base model clean for next req)
        if lora_weights_url and isinstance(model_to_run, PeftModel):
            model_to_run.unload()

        return decoded

    def _download_and_extract(self, url):
        """Helper to download .tar weights from Tinker/S3 and extract them."""
        local_filename = url.split("/")[-1]
        download_path = os.path.join(CACHE_DIR, local_filename)
        extract_path = os.path.join(CACHE_DIR, "extracted_" + local_filename)

        if not os.path.exists(CACHE_DIR):
            os.makedirs(CACHE_DIR)

        # Download
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(download_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        # Extract
        if download_path.endswith(".tar") or download_path.endswith(".tar.gz"):
            with tarfile.open(download_path) as tar:
                tar.extractall(path=extract_path)
            return extract_path

        return download_path
