from fastapi import FastAPI
from pydantic import BaseModel

from app.rag import answer_question

app = FastAPI(title="RAG Assistant")


class AskRequest(BaseModel):
    question: str


class Source(BaseModel):
    source: str
    page: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    """Vérifie que le service répond (utile pour le déploiement plus tard)."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Reçoit une question, interroge le RAG, renvoie la réponse et ses sources."""
    answer, sources = answer_question(request.question)
    return AskResponse(answer=answer, sources=sources)