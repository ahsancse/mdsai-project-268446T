"""Named systems compared in the evaluation (see docs/iterations/)."""
from .config import load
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

# Round 4 ablations: switch off one scorer component at a time (on the LLM-read form, the best reader)
for comp in ["w_type", "w_interest", "w_rating"]:
    SYSTEMS[f"L_llm_scored_no_{comp[2:]}"] = System(f"L_llm_scored_no_{comp[2:]}", extractor="llm", retriever="hybrid",
                                                    query_from_form=True, use_avoid=True, scorer=True,
                                                    scorer_weights={comp: 0.0})

# Round 5: full pipelines. Round 4/4b found the transparent scorer never helped (and amplified the small model's
# reading errors), so the final pipelines rank by the fused retrieval rank; relax-on-empty; explanations from evidence.
SYSTEMS.update({
    "M_rules_final": System("M_rules_final", extractor="rules", retriever="hybrid", query_from_form=True, use_avoid=True,
                            scorer=False, relax=True, explainer="template"),
    # writer chosen in round 5b by the rule "unsupported claims <= 2%, then show the model's own text as often as possible"
    "M_slm_final": System("M_slm_final", extractor="slm", retriever="hybrid", query_from_form=True, use_avoid=True,
                          scorer=False, relax=True, explainer="slm",
                          writer_opts=dict(load("explain")["final_small_writer"])),
    # the constraint-claim rule (safety) applies to every writer; the LLM needs no NLI gate to stay under 2%
    "L_llm_final": System("L_llm_final", extractor="llm", retriever="hybrid", query_from_form=True, use_avoid=True,
                          scorer=False, relax=True, explainer="llm"),
})

# Round 5 explanation-writer variants: same retrieval as M_slm_final, only the writer changes (one factor at a time)
_W05 = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
_W15 = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
for _name, _opts in {"M_slm_w05_v1": {"slm_model": _W05, "prompt": "v1"},     # Milestone-1 spec: same small model, instructions only
                     "M_slm_w05_v2": {"slm_model": _W05, "prompt": "v2"},     # + one worked example (local tokens only)
                     "M_slm_w15_v2": {"slm_model": _W15, "prompt": "v2"}}.items():  # + larger base model (still no training)
    SYSTEMS[_name] = System(_name, extractor="slm", retriever="hybrid", query_from_form=True, use_avoid=True,
                            scorer=False, relax=True, explainer="slm", writer_opts=_opts)


# Final-round analysis systems (retrieval only, no explanations): error analysis and the unpriced-items ablation
_RET = dict(retriever="hybrid", query_from_form=True, use_avoid=True, scorer=False, relax=True)
SYSTEMS.update({
    "M_slm_ret": System("M_slm_ret", extractor="slm", **_RET),
    "L_llm_ret": System("L_llm_ret", extractor="llm", **_RET),
    "O_gold_ret": System("O_gold_ret", extractor="gold", **_RET),                      # reading upper bound
    "X_slm_llmint_ret": System("X_slm_llmint_ret", extractor="slm+llm_interests", **_RET),
    "X_llm_slmint_ret": System("X_llm_slmint_ret", extractor="llm+slm_interests", **_RET),
    "M_slm_ret_demote": System("M_slm_ret_demote", extractor="slm", demote_unpriced=True, **_RET),
})


# Round 6: local open-weight models served by llama.cpp (GGUF) or MLX (configs/local_models.yaml). Generated, so every
# model x condition has a stable name. Reader systems change only the reader (retrieval as M_slm_ret); writer systems
# keep the M_slm_final reader and change only the writer; M6_final / C6_final are defined once the shortlist is set (CP5).
_R6 = load("local_models")


def _r6_reader_opts(key: str, cond: str) -> dict:
    c = dict(_R6["reader_conditions"][cond])
    if c.get("adapter"):
        c["adapter"] = c["adapter"].format(key=key)
    return {"backend": "local", "local_model": key, **c}


def _r6_writer_opts(key: str) -> dict:
    return {"backend": "local", "local_model": key, **_R6["round6"]["writer_protocol"]}


for _key, _cand in _R6["candidates"].items():
    if "reader" in _cand["roles"]:
        for _cond in _R6["reader_conditions"]:
            _n = f"M6_{_key}_{_cond}_ret"
            SYSTEMS[_n] = System(_n, extractor="slm", extractor_opts=_r6_reader_opts(_key, _cond), **_RET)
    if "writer" in _cand["roles"] and not _cand.get("baseline"):
        _n = f"M6w_{_key}"
        SYSTEMS[_n] = System(_n, extractor="slm", explainer="slm", writer_opts=_r6_writer_opts(_key), **_RET)

for _spec in _R6["round6"].get("systems") or []:          # Stage C combinations, filled at CP5
    _ext = _r6_reader_opts(_spec["reader"], _spec["condition"]) if _spec.get("reader") else {}
    _wr = _r6_writer_opts(_spec["writer"]) if _spec.get("writer") else dict(load("explain")["final_small_writer"])
    SYSTEMS[_spec["name"]] = System(_spec["name"], extractor="slm", extractor_opts=_ext, explainer="slm", writer_opts=_wr, **_RET)


# Round 10 (local-language quick test, configs/round10.yaml): the 0.5B reader retrained with requests modelled for the
# Sri Lankan context, a multilingual embedding model, and both; retrieval only, compared with M_slm_si_final.
_R10 = load("round10")
_R10_KEY, _R10_ML = _R10["reader"]["base_key"], _R10["dense_variant"]
SYSTEMS.update({
    "M10_v5": System("M10_v5", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, _R10["reader"]["condition"]), **_RET),
    "M10_si_ml": System("M10_si_ml", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, "srv_si"), dense_variant=_R10_ML, **_RET),
    "M10_v5_ml": System("M10_v5_ml", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, _R10["reader"]["condition"]),
                        dense_variant=_R10_ML, **_RET),
})
# the round-10 reader in the full pipeline (writer settings as M6_r; the chat serves it with the adopted writer)
SYSTEMS["M10_final"] = System("M10_final", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, _R10["reader"]["condition"]),
                              explainer="slm", writer_opts=dict(load("explain")["final_small_writer"]), **_RET)
# round 10b: the same reader trained with follow-up fragments as well (scripts/training_data/add_fragment_rows.py)
SYSTEMS["M10_v5b"] = System("M10_v5b", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, "srv_v5b"), **_RET)
SYSTEMS["M10b_final"] = System("M10b_final", extractor="slm", extractor_opts=_r6_reader_opts(_R10_KEY, "srv_v5b"),
                               explainer="slm", writer_opts=dict(load("explain")["final_small_writer"]), **_RET)
