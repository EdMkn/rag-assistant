import json
from fastapi.responses import StreamingResponse
from fastapi import FastAPI
from pydantic import BaseModel

from app.rag import answer_question, stream_answer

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

@app.post("/ask/stream")
async def ask_stream(request: AskRequest):
    """Version streaming : envoie les sources puis la réponse en flux SSE."""
    async def event_stream():
        async for event in stream_answer(request.question):
            payload = json.dumps(event["data"], ensure_ascii=False)
            yield f"event: {event['type']}\ndata: {payload}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")