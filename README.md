# RAG Assistant

Assistant de questions-réponses sur tes propres documents, construit autour d'un pipeline RAG (Retrieval-Augmented Generation). Tu déposes des documents (PDF, txt, markdown), l'API les indexe, et tu poses ensuite des questions dont les réponses sont fondées sur leur contenu, avec les sources citées.

API en FastAPI, embeddings et génération via Mistral, recherche vectorielle sur PostgreSQL avec pgvector.

## Fonctionnalités

- Ingestion de documents PDF, txt et markdown, avec découpage en chunks
- Recherche vectorielle sur pgvector
- Réponses ancrées dans les documents : si l'information n'y est pas, l'assistant le dit au lieu d'inventer
- Citation des sources (fichier, et page pour les PDF) utilisées pour chaque réponse
- Streaming des réponses token par token (SSE)
- Entièrement conteneurisé avec Docker Compose

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Documents<br/>data/] --> B[Découpage<br/>en chunks]
        B --> C[Embeddings<br/>Mistral]
        C --> D[(pgvector<br/>PostgreSQL)]
    end
    subgraph Requete[Requête]
        Q[Question] --> R[Recherche<br/>de similarité]
        D --> R
        R --> CTX[Contexte<br/>+ sources]
        CTX --> M[Mistral chat]
        M --> ANS[Réponse streamée<br/>+ sources]
    end
```

À l'ingestion, les documents sont découpés, transformés en embeddings par Mistral, puis stockés dans pgvector. À la requête, la question récupère les chunks les plus proches, qui sont injectés dans le prompt avant la génération. Les sources sont renvoyées séparément de la réponse.

## Stack technique

- API : FastAPI (Python 3.12)
- Orchestration RAG : LangChain
- Modèles : Mistral (`mistral-embed` pour les embeddings, `mistral-small` pour la génération)
- Base vectorielle : PostgreSQL avec pgvector, via `langchain-postgres`
- Conteneurisation : Docker et Docker Compose

Mistral a été choisi pour avoir un seul fournisseur, hébergé en Europe, à la fois pour les embeddings et la génération. pgvector plutôt qu'une base vectorielle dédiée : la recherche vectorielle vit directement dans PostgreSQL, avec le filtrage par métadonnées et sans service supplémentaire à administrer.

## Prérequis

- Docker et Docker Compose
- Une clé API Mistral (le plan gratuit Experiment suffit, sans carte bancaire, sur console.mistral.ai)

## Installation et lancement

Copie le fichier d'environnement et renseigne ta clé Mistral :

```bash
cp .env.example .env
# puis édite .env pour y mettre ta valeur de MISTRAL_API_KEY
```

Lance la base et l'API :

```bash
docker compose up --build
```

L'API répond sur http://localhost:8000, et la documentation interactive Swagger est sur http://localhost:8000/docs.

## Ingestion de documents

Dépose tes fichiers (`.pdf`, `.txt`, `.md`) dans le dossier `data/`, puis lance l'ingestion :

```bash
docker compose run --rm app python -m app.ingest
```

Le script charge les documents, les découpe, génère les embeddings et les stocke dans pgvector. Les données persistent dans le volume Postgres, donc l'ingestion ne se fait qu'une fois par corpus.

## Utilisation de l'API

Réponse complète :

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "ta question"}'
```

Réponse en streaming (SSE) :

```bash
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "ta question"}'
```

Le flux envoie d'abord un événement `sources`, puis la réponse découpée en événements `token`.

Endpoints disponibles :

- `GET /health` : vérifie que le service répond
- `POST /ask` : réponse complète accompagnée de ses sources
- `POST /ask/stream` : réponse streamée en SSE, sources puis tokens

## Tests

```bash
pip install pytest
python -m pytest -v
```

Les tests couvrent le chargement des documents, les métadonnées de source et le filtrage des formats. Ils sont déterministes : pas de base de données ni d'appel API, donc rapides et reproductibles.

## À venir

- Déploiement sur Google Cloud Run avec un PostgreSQL managé
- Frontend léger affichant le streaming des réponses
- Évaluation de la qualité des réponses (RAGAS)
- Mémoire conversationnelle

## Notes

Projet réalisé pour prendre en main un pipeline RAG complet de bout en bout, du chargement des documents jusqu'au service conteneurisé. Développé avec l'aide d'outils d'IA.

Limites actuelles : pas d'authentification, une seule collection de documents, et le plan gratuit Mistral est limité en débit (suffisant pour une démo, pas pour de la production).