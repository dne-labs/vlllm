import os 

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")

DEVICE = os.getenv("DEVICE", "cuda")

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))

HOST = os.getenv("HOST", "0.0.0.0")

PORT = int(os.getenv("PORT", "8000"))