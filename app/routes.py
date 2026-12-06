from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.model import generate_text

router = APIRouter()

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=128, ge=1, le=512)

@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/generate")
def generate(request: GenerateRequest):
    try:
        answer = generate_text(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
        )
        return {"text": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc