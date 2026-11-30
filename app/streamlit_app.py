"""Step 7 - Streamlit interface: cited answers, extracted measurements, sources and architecture."""

import html
import os
import re

import pandas as pd
import streamlit as st

from lubrirag.config import CHAT_MODEL, DATA_DIR, EMBED_MODEL, PROVIDER
from lubrirag.index import build_index, get_collection, load_chunks
from lubrirag.rag import retrieve, stream_answer

REPO_URL = "https://github.com/Imad-Janbain/lubrirag"
EXAMPLES = [
    "What is the combined effect of ZDDP and MoDTC on friction?",
    "Comment le MoDTC réduit-il le frottement ?",
    "Quel est le prix d'un litre d'huile moteur ?",
]
ARCHITECTURE = """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f6f9", color="#9aa8b8", fontname="Helvetica"];
  pdf [label="Articles PDF\\n(CC BY, DOI)"]; clean [label="Nettoyage\\nen-têtes, références"];
  chunk [label="Découpage\\n1000 car. + page"]; emb [label="Embeddings\\n+ Chroma"];
  q [label="Question\\nFR / EN"]; search [label="Recherche\\ntop-5 passages"]; llm [label="LLM\\nOllama / Mistral"];
  ans [label="Réponse citée", fillcolor="#e3f5f1", color="#3cae9a"];
  ext [label="Extraction LLM\\nJSON + preuve"];
  table [label="Tableau de mesures", fillcolor="#e3f5f1", color="#3cae9a"];
  pdf -> clean -> chunk -> emb -> search; q -> search -> llm -> ans; chunk -> ext -> table;
}
"""

STOPWORDS = set(
    "what which does with from that this have quel quelle quels quelles comment dans pour avec".split()
)
MISSED = ("Quelle formulation d'huile pour engrenages donne la surface usée la moins rugueuse ?",
          "Question en français sans terme technique commun avec l'article anglais ; la même question en anglais "
          "retrouve le bon article. Pistes : embeddings multilingues ou reformulation de la question par le LLM.")

st.set_page_config(page_title="LubriRAG", page_icon="🧪", layout="wide")


def highlight(text: str, question: str) -> str:
    """Escape the passage and highlight the question's meaningful words."""
    words = {w for w in re.findall(r"[\wÀ-ÿ-]{4,}", question.lower()) if w not in STOPWORDS}
    safe = html.escape(text)
    if words:
        pattern = re.compile("(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + ")",
                             re.IGNORECASE)
        safe = pattern.sub(r"<mark>\1</mark>", safe)
    return safe


def friction_values(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric friction coefficients, labelled by the formulation code quoted in the evidence when present."""
    sub = df[df["property"].astype(str).str.contains("COF|friction coefficient", case=False, regex=True)].copy()
    sub["cof"] = pd.to_numeric(sub["value"].astype(str).str.extract(r"(\d*\.\d+|\d+)")[0], errors="coerce")
    code = sub["evidence"].astype(str).str.extract(r"\(([A-Z][A-Za-z]{1,9})\)")[0]
    sub["formulation"] = code.fillna(sub["additive"].astype(str))
    sub = sub[(sub["cof"] > 0) & (sub["cof"] < 1)]
    return sub.groupby("formulation", as_index=False)["cof"].mean().sort_values("cof")


@st.cache_resource(show_spinner=False)
def ensure_index() -> int:
    """Build the vector index on first launch (e.g. in Docker), from the committed chunks."""
    if get_collection().count() == 0:
        build_index(load_chunks(DATA_DIR / "chunks.jsonl"), progress=lambda done, total: None)
    return get_collection().count()


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


with st.spinner("Préparation de l'index (premier lancement uniquement)…"):
    n_passages = ensure_index()
sources = load_csv("sources.csv")
measurements = load_csv("measurements.csv")
eval_results = load_csv("eval_results.csv")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("LubriRAG")
    st.write("Prototype d'assistant IA pour la R&D en formulation : questions-réponses sourcées "
             "et extraction de données expérimentales à partir de la littérature scientifique.")
    st.divider()
    st.markdown(f"**LLM** : `{CHAT_MODEL}`  \n**Embeddings** : `{EMBED_MODEL}`  \n**Fournisseur** : `{PROVIDER}`")
    if PROVIDER == "ollama":
        st.success("Exécution 100 % locale : aucune donnée ne quitte la machine.")
    else:
        st.warning("Mode API : réservé aux documents publics.")
    st.divider()
    k = st.slider("Nombre de passages donnés au LLM", min_value=3, max_value=10, value=int(os.getenv("DEFAULT_K", "5")),
                  help="Plus de passages : plus de chances d'avoir l'information, mais plus de bruit et de lenteur.")
    st.divider()
    st.caption("Articles en libre accès (licence CC BY). Résultats générés automatiquement : "
               "à vérifier par un expert.")
    st.markdown(f"[Code et résultats sur GitHub]({REPO_URL})")

# ---------------------------------------------------------------- header
st.title("LubriRAG")
st.write("Assistant de recherche sur la littérature des additifs de lubrifiants "
         "(ZDDP, MoDTC, modificateurs de friction, antioxydants).")
m1, m2, m3 = st.columns(3)
m1.metric("Articles", len(sources))
m2.metric("Passages indexés", n_passages)
m3.metric("Mesures extraites", len(measurements))

tab_qa, tab_data, tab_eval, tab_src, tab_arch = st.tabs(
    ["Questions", "Mesures extraites", "Évaluation", "Sources", "Architecture"])

# ---------------------------------------------------------------- questions
with tab_qa:
    if "question" not in st.session_state:
        st.session_state.question = ""
    st.caption("Exemples")
    cols = st.columns(len(EXAMPLES))
    for i, example in enumerate(EXAMPLES):
        if cols[i].button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.question = example
    question = st.text_input("Ta question, en français ou en anglais", key="question")
    if question:
        with st.spinner(f"Recherche parmi {n_passages} passages ({k} retenus)…"):
            hits = retrieve(question, k=k)
        with st.container(border=True), st.spinner("Le LLM local rédige la réponse…"):
            st.write_stream(stream_answer(question, hits))
        st.subheader("Sources citées")
        for i, h in enumerate(hits, start=1):
            with st.expander(f"[{i}] {h['title']} — page {h['page']} · similarité {h['score']:.2f}"):
                st.markdown(highlight(h["text"], question), unsafe_allow_html=True)
                st.markdown(f"[Ouvrir l'article](https://doi.org/{h['doi']})")

# ---------------------------------------------------------------- measurements
with tab_data:
    if measurements.empty:
        st.info("Lance `python -m lubrirag.extract` pour générer le tableau des mesures.")
    else:
        st.write("Mesures extraites automatiquement des articles. Chaque ligne garde sa phrase source "
                 "(`evidence`) et sa page ; `evidence_found` indique si cette phrase a été retrouvée "
                 "mot pour mot dans le texte.")
        c1, c2 = st.columns([2, 1])
        additives = sorted(measurements["additive"].dropna().unique())
        chosen = c1.multiselect("Additifs", additives)
        only_found = c2.checkbox("Uniquement les preuves retrouvées", value=True)
        view = measurements
        if chosen:
            view = view[view["additive"].isin(chosen)]
        if only_found and "evidence_found" in view:
            view = view[view["evidence_found"].astype(str) == "True"]
        st.dataframe(view, use_container_width=True, hide_index=True)
        cof = friction_values(view)
        if len(cof):
            st.subheader("Coefficients de frottement extraits")
            st.bar_chart(cof, x="formulation", y="cof", y_label="Coefficient de frottement", x_label="")
            st.caption("Moyenne par formulation des valeurs extraites automatiquement ; chaque valeur reste à vérifier "
                       "dans l'article source.")
        st.download_button("Télécharger en CSV", view.to_csv(index=False), "measurements.csv", "text/csv")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    st.write("Qualité de la recherche sur un jeu de 22 questions écrites à partir des articles (dont 6 en "
             "français). **hit@5** : part des questions dont le bon article est dans les 5 premiers passages. "
             "**MRR** : récompense aussi le rang (1 si premier, 0,5 si deuxième…).")
    if not eval_results.empty:
        c1, c2 = st.columns([1, 1])
        c1.dataframe(eval_results[["run", "hit_at_5", "mrr", "n_questions"]], hide_index=True,
                     use_container_width=True,
                     column_config={"hit_at_5": st.column_config.NumberColumn("hit@5", format="%.2f"),
                                    "mrr": st.column_config.NumberColumn("MRR", format="%.2f")})
        c2.bar_chart(eval_results.set_index("run")[["hit_at_5", "mrr"]], stack=False, y_label="Score")
    st.subheader("Question ratée")
    st.markdown(f"> {MISSED[0]}")
    st.write(MISSED[1])
    st.caption("Avec 22 questions, une question vaut 4,5 points : ces écarts indiquent des tendances. "
               "Détail des essais suivi dans MLflow.")

# ---------------------------------------------------------------- sources
with tab_src:
    if not sources.empty:
        table = sources.assign(lien="https://doi.org/" + sources["doi"])
        cols = [c for c in ["title", "authors", "journal", "year", "content", "licence", "lien"] if c in table]
        st.dataframe(table[cols], use_container_width=True, hide_index=True,
                     column_config={"lien": st.column_config.LinkColumn("Article", display_text="DOI")})

# ---------------------------------------------------------------- architecture
with tab_arch:
    st.graphviz_chart(ARCHITECTURE, use_container_width=True)
    st.markdown(
        "- **Préparation** : lecture des PDF, nettoyage des en-têtes et des références, découpage en passages "
        "avec leur page, embeddings stockés dans Chroma.\n"
        "- **Questions-réponses** : les 5 passages les plus proches sont donnés au LLM, qui doit citer ses "
        "sources et dire quand l'information est absente.\n"
        "- **Extraction** : le LLM renvoie du JSON validé par un schéma ; chaque valeur garde sa phrase-preuve.\n"
        "- **Suivi et livraison** : évaluation dans MLflow, démo Docker Compose, tests et détection de secrets "
        "dans GitHub Actions."
    )
