from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_postgres import PGVector

from app.config import settings

DATA_DIR = Path("data")
BATCH_SIZE = 50


def load_documents():
    """Parcourt le dossier data/ et charge chaque PDF et fichier texte.

    Retourne une liste de Document LangChain. Chaque document conserve ses
    métadonnées (source, et numéro de page pour les PDF), qui serviront
    plus tard à citer les sources dans les réponses.
    """
    docs = []
    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        elif suffix in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def build_vector_store(async_mode: bool = False):
    """Instancie le vector store pgvector branché sur les embeddings Mistral.

    async_mode=True crée un moteur asynchrone, nécessaire pour les appels
    async côté retrieval (ainvoke). Le mode sync reste pour l'ingestion
    et l'endpoint /ask classique.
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