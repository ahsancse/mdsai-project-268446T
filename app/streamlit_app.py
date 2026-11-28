"""Demo: parent request -> preference form -> ranked toys -> evidence-grounded explanations.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from toyrec.catalog import products, usd_to_lkr
from toyrec.pipeline import System, recommend
from toyrec.recommend import scorer

st.set_page_config(page_title="Small Models, Big Trust - toy recommender", layout="wide")
st.title("Small Models, Big Trust")
st.caption("Evidence-grounded toy recommendations for Lamaa World - research prototype (CS5998 capstone)")

EXAMPLES = [
    "My son is 5 and loves cars. Something he can learn from, under Rs 5,000. Nothing with small parts please.",
    "18 month old baby, something for sensory play, no batteries, under 3k",
    "my 6 yo daughter wants a microscope",
    "Something to keep a 5 year old busy on a long flight, no screens and not noisy",
]
SYSTEMS = {
    "Small-model pipeline (local SLM extractor + SLM explanation)": dict(extractor="slm", explainer="slm"),
    "Rules + template (no model at all)": dict(extractor="rules", explainer="template"),
    "Large-model version (Claude Sonnet 5.5, uses API credit)": dict(extractor="llm", explainer="llm"),
    "Store baseline (keyword search + filters)": dict(extractor="rules", explainer="template", retriever="bm25",
                                                      query_from_form=False, use_avoid=False, scorer=False),
}

with st.sidebar:
    choice = st.radio("System", list(SYSTEMS))
    example = st.selectbox("Example requests", ["(type your own)"] + EXAMPLES)
    st.markdown("**How it works**  \n1. Understand: fill a preference form  \n2. Find: BM25 + embeddings, "
                "hard filters  \n3. Score: visible weighted score  \n4. Respond: only from product facts and reviews")

text = st.text_area("Parent request", value="" if example == "(type your own)" else example, height=90)
if st.button("Recommend", type="primary") and text.strip():
    cfg = dict(retriever="hybrid", query_from_form=True, use_avoid=True, scorer=True, relax=True)
    cfg.update(SYSTEMS[choice])
    with st.spinner("Thinking..."):
        res = recommend(text, System("demo", **cfg))

    c1, c2 = st.columns([1, 2])
    with c1:
        st.subheader("1 · Preference form")
        st.json(res.form.model_dump())
        info = res.extract_info
        if info.get("fallback"):
            st.warning(f"Extractor fell back to rules ({info.get('error', 'invalid output')})")
        tok_in = info.get("slm_tokens_in") or info.get("tokens_in") or 0
        st.caption(f"Extraction: {res.timings.get('extract_s', 0):.2f}s, {tok_in} input tokens"
                   + (f", ${info['usd']:.4f}" if info.get("usd") else ""))
        if res.relaxed:
            st.info("Few toys matched every constraint, so some constraints were relaxed (avoid, then budget).")
    with c2:
        st.subheader("2-3 · Recommended toys")
        if not res.ranked:
            st.error("No matching toys found.")
        else:
            p = products().set_index("parent_asin")
            idx = products().reset_index().set_index("parent_asin").loc[res.ranked, "index"].to_numpy()
            _, comp = scorer.score(idx, res.form)
            rows = []
            for i, a in enumerate(res.ranked):
                r = p.loc[a]
                lkr = usd_to_lkr(r.price)
                rows.append({"#": i + 1, "toy": r.title[:80], "category": r.subcategory,
                             "age": f"{r.age_min_years:g}-{r.age_hi:g}", "price": "-" if lkr is None else f"Rs {lkr:,.0f}",
                             "type match": int(comp["type_match"][i]), "interest match": round(float(comp["interest_match"][i]), 2),
                             "rating": f"{r.average_rating:.1f}"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    if res.explanations:
        st.subheader("4 · Why these toys (written only from the evidence)")
        for a, e in res.explanations.items():
            with st.container(border=True):
                st.markdown(f"**{products().set_index('parent_asin').loc[a, 'title'][:90]}**")
                st.write(e["text"])
                src = e.get("source", "")
                if "fallback" in src:
                    st.caption(f"Model text failed the claim check ({'; '.join(e.get('problems', []))}) - template shown.")
                else:
                    st.caption(f"Source: {src}")
                with st.expander("Evidence used"):
                    for q in e.get("evidence", []):
                        st.markdown(f"- [{q['id']}] \"{q['text']}\" ({q['rating']}★)")
    st.caption(f"Total time {res.timings.get('total_s', 0):.2f}s")
