# LubriRAG

Prototype d'assistant IA pour la R&D en formulation de lubrifiants, construit sur des articles scientifiques en libre accès consacrés aux additifs (ZDDP, MoDTC, modificateurs de friction, antioxydants) :

- **questions-réponses sourcées** (RAG) : chaque affirmation renvoie à l'article et à la page, et le système indique quand l'information n'est pas dans les documents ;
- **extraction de mesures expérimentales** (additif, concentration, essai, coefficient de frottement, usure) dans un tableau validé, chaque valeur étant reliée à sa phrase source ;
- **évaluation chiffrée** de la recherche et comparaison de modèles d'embeddings, suivie dans MLflow ;
- **exécution 100 % locale** avec Ollama : aucune donnée ne quitte la machine.

Prototype personnel réalisé en novembre 2026 : RAG et LLM appliqués à la découverte scientifique en formulation. Les résultats générés doivent être vérifiés par un expert.

## Objectif

Aider un formulateur à exploiter la littérature scientifique : retrouver une information avec sa source, et transformer le texte des articles en données expérimentales structurées, sous le contrôle d'un expert.

```mermaid
flowchart LR
    P[Publications scientifiques<br/>15 articles CC BY] --> L((LubriRAG))
    Q[Question du chercheur<br/>français ou anglais] --> L
    L --> R[Réponse citée<br/>article + page]
    L --> M[Tableau de mesures<br/>valeur + phrase-preuve]
    R --> E[Expert<br/>vérifie et décide]
    M --> E
```

## Architecture

```mermaid
flowchart LR
    A[Articles PDF<br/>CC BY + DOI] --> N[Nettoyage<br/>en-têtes, références]
    N --> B[Découpage<br/>passages + page]
    B --> C[Embeddings]
    C --> D[(Chroma)]
    Q[Question FR/EN] --> R[Recherche<br/>top-k passages]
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
| Interface | Streamlit | réponses citées, mesures, évaluation, architecture |
| Livraison | Docker Compose, GitHub Actions | démo en une commande, tests et détection de secrets à chaque push |

| Module | Rôle |
| --- | --- |
| `src/lubrirag/ingest.py` | lecture des PDF, nettoyage, découpage en passages avec leur page |
| `src/lubrirag/index.py` | embeddings et index Chroma |
| `src/lubrirag/rag.py` | recherche des passages et réponse citée |
| `src/lubrirag/extract.py` | extraction des mesures en JSON validé, avec phrase-preuve |
| `src/lubrirag/evaluate.py` | hit@k et MRR, suivis dans MLflow |
| `src/lubrirag/config.py` | choix du fournisseur (Ollama ou Mistral) |
| `app/streamlit_app.py` | interface de démonstration |

## Données

Uniquement des articles scientifiques **en libre accès sous licence CC BY**, listés avec leurs auteurs et leur DOI dans [`data/sources.csv`](data/sources.csv). Les PDF ne sont pas redistribués dans ce dépôt (téléchargement : `make pdfs`). Le fichier `data/chunks.jsonl` contient les passages extraits de ces articles, avec attribution, conformément à la licence CC BY.

## Démarrage rapide avec Docker

Prérequis : Docker. Aucune clé d'API : tout tourne en local et aucune donnée ne sort de la machine.

```bash
git clone https://github.com/Imad-Janbain/lubrirag.git && cd lubrirag
docker compose up --build
```

Ouvrir http://localhost:8501 quand le terminal affiche `LubriRAG ready`. Le premier lancement prend environ 5 à 10 minutes sur un ordinateur sans GPU : téléchargement des modèles (environ 2,5 Go), chargement du LLM, puis construction de l'index (la progression `indexed …/833` s'affiche dans le terminal). Les lancements suivants démarrent en quelques secondes. La réponse s'affiche au fil de la génération. Dans Docker, un modèle plus petit (`llama3.2:3b`) est utilisé par défaut pour tourner sur un CPU ; pour en choisir un autre : `OLLAMA_CHAT_MODEL=llama3.1:8b docker compose up`.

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

## Évaluation et tests

- `make eval` : hit@5 et MRR de la recherche sur un jeu de questions écrit à partir des articles ([`data/eval.csv`](data/eval.csv)), enregistrés dans MLflow (`uv run mlflow ui`).
- `make extract` : extraction des mesures ; contrôle automatique que la phrase-preuve existe dans le texte source, puis vérification manuelle d'un échantillon contre les PDF.
- `make test` : tests unitaires (découpage, nettoyage, validation des extractions, métriques), exécutés en intégration continue.

## Sécurité et confidentialité

- Aucun secret dans le dépôt : clés dans `.env` (ignoré par Git et exclu de l'image Docker), modèle fourni dans `.env.example`, détection des secrets (gitleaks) à chaque push.
- Mode local par défaut (Ollama) : les documents ne quittent pas la machine. Une API gratuite n'est utilisée qu'avec des documents publics ; pour des documents internes, il faut un modèle hébergé en interne ou un contrat entreprise.
- Les passages récupérés sont traités comme des données et non comme des instructions (protection contre l'injection de prompt).

## Limites et suites possibles

- Corpus volontairement réduit et jeu d'évaluation de petite taille.
- Les tableaux et figures des PDF sont mal lus par l'extraction texte : OCR et analyse de mise en page à ajouter, notamment pour des documents scannés.
- Pour un usage en entreprise : filtrage des documents selon les droits de l'utilisateur, authentification, journalisation maîtrisée, évaluation automatique à chaque changement de modèle.
- Étapes suivantes envisagées : lien avec des données d'essais, agents combinant recherche documentaire et analyse de données, proposition et priorisation d'expériences.

## Résultats

Corpus : 15 articles en libre accès (CC BY), découpés en 833 passages.

### Recherche — 22 questions de test, dont 6 en français

| Modèle d'embeddings | Taille des passages | hit@5 | MRR |
| --- | --- | --- | --- |
| nomic-embed-text | 1000 caractères | 0,95 | 0,90 |
| mxbai-embed-large | 1000 caractères | 0,95 | 0,92 |
| nomic-embed-text | 500 caractères | 0,91 | 0,91 |

- **hit@5** : part des questions dont le bon article figure dans les 5 premiers passages. **MRR** : récompense aussi le rang (1 si premier, 0,5 si deuxième…).
- Les passages de 1000 caractères retrouvent mieux la bonne source que ceux de 500.
- mxbai classe un peu mieux la bonne source, mais il est plus lourd : nomic reste le choix par défaut.
- Seul raté : une question en français sans terme technique commun avec l'article anglais ; la même question en anglais retrouve le bon article. Pistes : modèle d'embeddings multilingue, ou reformulation de la question par le LLM avant la recherche.
- Avec 22 questions, une question vaut 4,5 points : ces écarts indiquent des tendances.

![Onglet Évaluation de l'interface](docs/evaluation.png)

### Génération

- **Question hors corpus** (« Quel est le prix d'un litre d'huile moteur ? ») : le modèle répond qu'il ne trouve pas l'information dans les extraits fournis, au lieu d'inventer. Les passages récupérés ont une similarité de 0,55, contre environ 0,85 pour une question couverte par le corpus.
- **Cas d'erreur observé** : la recherche retrouve le bon article, mais le modèle local (llama3.1:8b) déduit une réponse fausse à partir d'un passage incomplet. La citation de la page a permis de détecter l'erreur. Pistes : plus de passages (réglable dans l'interface), prompt plus strict, reclassement des passages (reranker), modèle plus capable.

### Extraction des mesures

- 100 mesures extraites de 80 passages, en local.
- Phrase-preuve retrouvée dans le texte source : 95 %.
- Vérification manuelle de 10 lignes : 8/10 correctes. Erreur typique : additif mal attribué alors que la phrase-preuve est juste.
- Limite : les 80 passages traités proviennent de 2 articles ; la prochaine étape est un échantillonnage sur tout le corpus.

## Aperçu de l'interface

| Réponse citée | Passage source surligné |
| --- | --- |
| ![Réponse citée avec ses sources](docs/question.png) | ![Passage source avec les termes de la question surlignés](docs/source.png) |

| Question hors corpus | Mesures extraites |
| --- | --- |
| ![Le modèle indique que l'information est absente](docs/horscorpus.png) | ![Coefficients de frottement extraits par formulation](docs/mesures.png) |

## Licence

Code sous licence MIT. Les articles restent la propriété de leurs auteurs (licence CC BY, voir `data/sources.csv`).

## Retrieval benchmark: general vs chemistry-specific embeddings, hybrid search

Same 833 passages, same 22 test questions, k = 5 (`scripts/compare_embeddings.py`, logged in MLflow).

| Retrieval method | hit@1 | hit@5 | MRR |
|---|---|---|---|
| nomic-embed-text-v1.5 (current) | 0.86 | 0.95 | 0.90 |
| ChEmbed (chemistry-specific, 2025) | 0.86 | 0.95 | 0.89 |
| bge-m3 (multilingual) | 0.91 | 0.91 | 0.91 |
| BM25 (keywords only) | 0.86 | 0.95 | 0.91 |
| **nomic + BM25 (hybrid, RRF fusion)** | **0.91** | **1.00** | **0.94** |
| bge-m3 + BM25 (hybrid, RRF fusion) | 0.95 | 0.95 | 0.95 |

Takeaways: the chemistry-specific model brings no significant gain on these tribology papers; We will try them soon on other papers.. hybrid search (meaning + exact terms) retrieves the right source for all 22 questions. With 22 questions these are trends, not proof.

Run it: `uv run --group bench python scripts/compare_embeddings.py`
(ChEmbed is gated on Hugging Face and licensed CC BY-NC 4.0: request access first.)
