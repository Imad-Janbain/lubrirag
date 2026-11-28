# LubriRAG

Assistant de recherche sur la littérature scientifique des **additifs de lubrifiants** (ZDDP, MoDTC, modificateurs de friction) :

- **questions-réponses sourcées** (RAG) : chaque affirmation renvoie à l'article et à la page ;
- **extraction de mesures expérimentales** (additif, concentration, essai, coefficient de frottement, usure) en tableau validé, chaque ligne étant accompagnée de sa phrase source ;
- **évaluation chiffrée** de la recherche et comparaison d'un LLM local (Ollama) et d'un LLM via API (Mistral), suivie dans MLflow.

Projet personnel d'apprentissage du RAG et des LLM appliqués à la R&D en formulation.

## Données

Uniquement des articles scientifiques **en libre accès sous licence CC BY**, listés avec leur DOI dans [`data/sources.csv`](data/sources.csv). Les PDF ne sont pas redistribués dans ce dépôt (téléchargement : `make pdfs`). Le fichier `data/chunks.jsonl` contient les passages extraits de ces articles, avec attribution, conformément à la licence CC BY.

## Architecture

```mermaid
flowchart LR
    A[Articles PDF<br/>CC BY + DOI] --> B[Découpage<br/>passages + page]
    B --> C[Embeddings]
    C --> D[(Chroma)]
    Q[Question FR/EN] --> R[Recherche<br/>top-5 passages]
    D --> R
    R --> L[LLM<br/>Ollama ou Mistral]
    L --> S[Réponse citée]
    B --> X[Extraction LLM<br/>JSON + preuve]
    X --> V[Validation<br/>Pydantic]
    V --> T[Tableau de mesures]
```

| Brique | Choix | Pourquoi |
| --- | --- | --- |
| Lecture PDF | PyMuPDF | rapide, texte par page pour citer la source |
| Embeddings | `nomic-embed-text` (Ollama) / `mistral-embed` | local et léger / via API |
| Base vectorielle | Chroma (fichiers locaux) | aucune infrastructure à installer |
| LLM | `llama3.1:8b` (Ollama) / `mistral-small-latest` | même code grâce à l'API compatible OpenAI |
| Sortie structurée | JSON + Pydantic | rejet des réponses invalides |
| Suivi | MLflow | métriques d'évaluation, traçage optionnel des appels LLM |
| Interface | Streamlit | démonstration |
| Livraison | Docker Compose, GitHub Actions | démo en une commande, tests et scan de secrets à chaque push |

## Démarrage rapide avec Docker

Prérequis : Docker. Aucune clé d'API : tout tourne en local et aucune donnée ne sort de la machine.

```bash
git clone https://github.com/<votre-compte>/lubrirag.git && cd lubrirag
docker compose up --build
```

Ouvrir http://localhost:8501. Le premier lancement télécharge les modèles (environ 2,5 Go) et construit l'index. Dans Docker, un modèle plus petit (`llama3.2:3b`) est utilisé par défaut pour tourner sur un CPU ; pour en choisir un autre : `OLLAMA_CHAT_MODEL=llama3.1:8b docker compose up`.

## Installation locale

Prérequis : [uv](https://docs.astral.sh/uv/) et [Ollama](https://ollama.com).

```bash
ollama pull llama3.1:8b && ollama pull nomic-embed-text
make setup        # dépendances + fichier .env à partir de .env.example
make pdfs         # télécharge les articles listés dans data/sources.csv
make ingest       # PDF -> data/chunks.jsonl
make index        # passages -> index vectoriel
make ask Q="What is the combined effect of ZDDP and MoDTC on friction?"
make app          # interface sur http://localhost:8501
```

Pour utiliser Mistral : renseigner `MISTRAL_API_KEY` dans `.env`, mettre `PROVIDER=mistral`, puis relancer `make index`.

## Évaluation

- `make eval` : hit@5 et MRR de la recherche sur un jeu de questions écrit à la main ([`data/eval.csv`](data/eval.csv)), enregistrés dans MLflow (`uv run mlflow ui`).
- `make extract` : extraction des mesures ; contrôle automatique que la phrase-preuve existe dans le texte source, puis vérification manuelle d'un échantillon contre les PDF.
- `make test` : tests unitaires (découpage, validation des extractions, métriques), exécutés en intégration continue.

## Sécurité et confidentialité

- Aucun secret dans le dépôt : clés dans `.env` (ignoré par Git et exclu de l'image Docker), modèle fourni dans `.env.example`, scan des secrets (gitleaks) à chaque push.
- Mode local par défaut (Ollama) : les documents ne quittent pas la machine. Une API gratuite n'est utilisée qu'avec des documents publics ; pour des documents internes, il faut un modèle hébergé en interne ou un contrat entreprise.
- Les passages récupérés sont traités comme des données et non comme des instructions (protection contre l'injection de prompt).
- Pour un usage en entreprise, il resterait à ajouter : le filtrage des documents selon les droits de l'utilisateur, l'authentification, la journalisation maîtrisée et l'évaluation automatique à chaque changement de modèle.

## Limites

- Corpus volontairement réduit et jeu d'évaluation de petite taille : les métriques indiquent des tendances.
- Les tableaux et figures des PDF sont mal lus par l'extraction texte ; une analyse de mise en page ou un modèle vision serait nécessaire.
- Les mesures extraites doivent être vérifiées par un expert avant tout usage.

## Licence

Code sous licence MIT. Les articles restent la propriété de leurs auteurs (licence CC BY, voir `data/sources.csv`).
