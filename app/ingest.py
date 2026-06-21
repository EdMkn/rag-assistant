from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_postgres import PGVector
from pypdf import PdfReader

from app.config import settings

DATA_DIR = Path("data")
BATCH_SIZE = 50


def _load_pdf(path: Path) -> list[Document]:
    """Charge un PDF : un Document par page, avec sa source et son numéro de page."""
    reader = PdfReader(str(path))
    docs = []
    for page_number, page in enumerate(reader.pages):
        docs.append(
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": str(path), "page": page_number},
            )
        )
    return docs


def _load_text(path: Path) -> list[Document]:
    """Charge un fichier texte ou markdown en un seul Document."""
    return [
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": str(path)},
        )
    ]


def load_documents():
    """Parcourt data/ et charge chaque PDF et fichier texte en Document LangChain.

    Chargeur maison basé sur pypdf, pour ne plus dépendre de langchain-community.
    Chaque document conserve sa source (et son numéro de page pour les PDF),
    ce qui sert ensuite à citer les sources dans les réponses.
    """
    docs = []
    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(_load_pdf(path))
        elif suffix in {".txt", ".md"}:
            docs.extend(_load_text(path))
    return docs


def build_vector_store(async_mode: bool = False):
    """Instancie le vector store pgvector branché sur les embeddings Mistral.

    async_mode=True crée un moteur asynchrone, nécessaire pour le retrieval
    en streaming. Le mode sync reste pour l'ingestion et le /ask classique.
    """
    embeddings = MistralAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.mistral_api_key,
    )
    return PGVector(
        embeddings=embeddings,
        collection_name=settings.collection_name,
        connection=settings.database_url,
        use_jsonb=True,
        async_mode=async_mode,
    )


def ingest():
    """Pipeline d'ingestion complet.

    Charge les documents de data/, les découpe en chunks, puis les transforme
    en embeddings et les stocke dans pgvector par paquets de BATCH_SIZE pour
    rester sous les limites de débit du free tier Mistral.
    """
    docs = load_documents()
    if not docs:
        print("Aucun document dans data/. Dépose des .pdf, .txt ou .md puis relance.")
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"{len(docs)} documents chargés, {len(chunks)} chunks générés.")

    store = build_vector_store()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        store.add_documents(batch)
        print(f"  {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks ingérés")

    print("Ingestion terminée.")


if __name__ == "__main__":
    ingest()