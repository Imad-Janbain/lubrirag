"""Step 7 - Streamlit interface: questions with cited sources, extracted measurements, source list."""

import pandas as pd
import streamlit as st

from lubrirag.config import CHAT_MODEL, DATA_DIR, PROVIDER
from lubrirag.index import build_index, get_collection, load_chunks
from lubrirag.rag import answer

st.set_page_config(page_title="LubriRAG", page_icon="🛢️", layout="wide")
st.title("LubriRAG")
st.write("Assistant de recherche sur la littérature scientifique des additifs de lubrifiants "
         "(ZDDP, MoDTC, modificateurs de friction) — réponses sourcées et extraction de mesures.")
st.caption(f"Articles open access (MDPI, CC BY) · LLM : {CHAT_MODEL} via {PROVIDER} · "
           "projet d'apprentissage, résultats à vérifier par un expert")


@st.cache_resource(show_spinner=False)
def ensure_index() -> int:
    """Build the vector index on first launch (e.g. in Docker), from the committed chunks."""
    if get_collection().count() == 0:
        build_index(load_chunks(DATA_DIR / "chunks.jsonl"), progress=lambda _: None)
    return get_collection().count()


with st.spinner("Préparation de l'index (premier lancement uniquement)…"):
    n_passages = ensure_index()

tab_qa, tab_data, tab_src = st.tabs(["Questions", "Mesures extraites", "Sources"])

with tab_qa:
    examples = [
        "What is the combined effect of ZDDP and MoDTC on friction?",
        "Comment le MoDTC réduit-il le frottement ?",
        "Quel est le prix d'un litre d'huile moteur ?",
    ]
    choice = st.selectbox("Exemples", [""] + examples, format_func=lambda x: x or "Choisir un exemple…")
    question = st.text_input("Ta question (français ou anglais)", value=choice)
    if question:
        with st.spinner(f"Recherche parmi {n_passages} passages…"):
            reply, hits = answer(question)
        st.markdown(reply)
        st.subheader("Extraits utilisés")
        for i, h in enumerate(hits, start=1):
            with st.expander(f"[{i}] {h['title']} — page {h['page']} (similarité {h['score']:.2f})"):
                st.write(h["text"])
                st.markdown(f"[Ouvrir l'article](https://doi.org/{h['doi']})")

with tab_data:
    path = DATA_DIR / "measurements.csv"
    if path.exists():
        df = pd.read_csv(path)
        st.write(f"{len(df)} mesures extraites automatiquement des articles, chacune avec sa phrase "
                 "source et sa page. À vérifier par un expert avant tout usage.")
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Lance `python -m lubrirag.extract` pour générer le tableau des mesures.")

with tab_src:
    st.dataframe(pd.read_csv(DATA_DIR / "sources.csv"), use_container_width=True, hide_index=True)
