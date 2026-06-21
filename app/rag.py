from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from app.config import settings
from app.ingest import build_vector_store

# Prompt qui force le modèle à se limiter au contexte récupéré (anti-hallucination).
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu es un assistant qui répond uniquement à partir du contexte fourni. "
            "Si le contexte ne contient pas la réponse, dis-le clairement et n'invente rien. "
            "Réponds en français, de façon concise.",
        ),
        ("human", "Contexte :\n{context}\n\nQuestion : {question}"),
    ]
)

# Composants instanciés une seule fois au démarrage, réutilisés à chaque requête.
# Store synchrone : ingestion et /ask classique.
_store = build_vector_store()
_retriever = _store.as_retriever(search_kwargs={"k": settings.top_k})

# Store asynchrone : nécessaire pour le retrieval du streaming.
_async_store = build_vector_store(async_mode=True)
_async_retriever = _async_store.as_retriever(search_kwargs={"k": settings.top_k})

_llm = ChatMistralAI(
    model=settings.chat_model,
    api_key=settings.mistral_api_key,
    temperature=0,
)
_chain = PROMPT | _llm | StrOutputParser()


def _format_context(docs):
    """Concatène le texte des chunks récupérés en un seul bloc de contexte."""
    return "\n\n".join(doc.page_content for doc in docs)


def _extract_sources(docs):
    """Déduplique les sources (fichier + page) des chunks ayant servi à répondre."""
    sources = []
    for doc in docs:
        item = {
            "source": doc.metadata.get("source", "inconnu"),
            "page": doc.metadata.get("page"),
        }
        if item not in sources:
            sources.append(item)
    return sources


def answer_question(question: str):
    """Cœur du RAG : récupère les chunks pertinents, génère une réponse ancrée
    dans ces chunks, puis renvoie la réponse accompagnée de ses sources.
    """
    docs = _retriever.invoke(question)
    answer = _chain.invoke({"context": _format_context(docs), "question": question})
    return answer, _extract_sources(docs)

async def stream_answer(question: str):
    """Générateur async : émet d'abord les sources, puis la réponse morceau par morceau."""
    docs = await _async_retriever.ainvoke(question)
    yield {"type": "sources", "data": _extract_sources(docs)}

    async for chunk in _chain.astream(
        {"context": _format_context(docs), "question": question}
    ):
        yield {"type": "token", "data": chunk}