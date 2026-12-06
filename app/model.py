import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import MODEL_ID, MAX_NEW_TOKENS, DEVICE

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU not found . Run this project in the gpu enviroment ,"
        "such as a colab runtime with a gpu enabled"
    )

if DEVICE != "cuda":
    raise RuntimeError(f"This project expects DEVICE='cuda' but not {DEVICE!r}.")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)

model.eval()

def generate_text(prompt: str, max_new_tokens:  int = MAX_NEW_TOKENS) -> str:
    """Generate complete response for one prompt"""
    inputs =  tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(answer_tokens, skip_special_tokens=True)