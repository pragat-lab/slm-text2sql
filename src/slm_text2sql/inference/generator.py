import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Generation:
    text: str          # what the model wrote
    latency_s: float   # how long it took, in seconds


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"   # NVIDIA GPU (Colab)
    if torch.backends.mps.is_available():
        return "mps"    # Apple chip (your Mac)
    return "cpu"


class SQLGenerator:
    def __init__(self, model_id: str, adapter_path: str | None = None, max_new_tokens: int = 256):
        self.device = pick_device()
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)

        if adapter_path:  # used later, after fine-tuning
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()

    @torch.inference_mode()
    def generate(self, messages: list[dict[str, str]]) -> Generation:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        start = time.perf_counter()
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - start

        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return Generation(text=text, latency_s=latency)
