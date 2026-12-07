"""Streamlit UI with side-by-side BM25 / dense / hybrid comparison."""

from __future__ import annotations

import requests
import streamlit as st

API = st.sidebar.text_input("API base URL", "http://localhost:8000")

st.title("Hybrid Search Demo")
st.caption("Side-by-side BM25 · Dense · Hybrid · Hybrid+Rerank")

q = st.text_input("Query", "hybrid search ranking")
top_k = st.sidebar.slider("top_k", 1, 20, 5)
modes = st.sidebar.multiselect(
    "Modes",
    ["bm25", "dense", "hybrid", "hybrid_rerank"],
    default=["bm25", "dense", "hybrid"],
)

if st.button("Search") or q:
    cols = st.columns(len(modes) or 1)
    for col, mode in zip(cols, modes, strict=False):
        with col:
            st.subheader(mode)
            try:
                r = requests.get(
                    f"{API}/search",
                    params={"q": q, "mode": mode, "top_k": top_k},
                    timeout=30,
                )
                r.raise_for_status()
                data = r.json()
                eff = data.get("effective_mode", mode)
                note = "" if eff == mode else f" · ran as **{eff}**"
                st.caption(f"{data['latency_ms']:.1f} ms · cache={data.get('cache_hit')}{note}")
                for item in data["results"]:
                    st.markdown(
                        f"**{item.get('external_id') or item['doc_id']}** ({item['score']:.4f})  \n"
                        f"{item.get('snippet') or ''}"
                    )
            except Exception as e:
                st.error(str(e))

st.sidebar.markdown("---")
prefix = st.sidebar.text_input("Autocomplete prefix", "hy")
if prefix:
    try:
        r = requests.get(f"{API}/suggest", params={"prefix": prefix}, timeout=5)
        st.sidebar.write(r.json().get("suggestions", []))
    except Exception as e:
        st.sidebar.warning(str(e))
