"""Named systems compared in the evaluation (see docs/iterations/)."""
from .pipeline import System

SYSTEMS = {
    # B0: what a store can do today - keyword search plus age/budget filters (filters read by rules)
    "B0_bm25": System("B0_bm25", extractor="rules", retriever="bm25", explainer="template"),
    # R2 retrieval variants (same rule filters)
    "B1_dense": System("B1_dense", extractor="rules", retriever="dense"),
    "B2_hybrid": System("B2_hybrid", extractor="rules", retriever="hybrid"),
    # R3 understanding variants: the form also drives the query and avoid-filters
    "M_rules": System("M_rules", extractor="rules", retriever="hybrid", query_from_form=True, use_avoid=True),
    "M_slm": System("M_slm", extractor="slm", retriever="hybrid", query_from_form=True, use_avoid=True),
    "L_llm": System("L_llm", extractor="llm", retriever="hybrid", query_from_form=True, use_avoid=True),
    # R4 transparent scorer on top
    "M_slm_scored": System("M_slm_scored", extractor="slm", retriever="hybrid", query_from_form=True, use_avoid=True, scorer=True),
    "L_llm_scored": System("L_llm_scored", extractor="llm", retriever="hybrid", query_from_form=True, use_avoid=True, scorer=True),
    "M_rules_scored": System("M_rules_scored", extractor="rules", retriever="hybrid", query_from_form=True, use_avoid=True, scorer=True),
}
