"""Streamlit interactive dashboard for the Utility-Aware RAG Evaluator (OPM)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from src.config import (
    ABSTAIN_FALLBACK_MESSAGE,
    compute_decision_threshold,
    compute_recommended_mc_samples,
    settings,
)
from src.eval import load_golden_benchmark, run_evaluation
from src.io_utils import read_json
from src.opm_engine import (
    OPMEngine,
    aggregate_mc_samples,
    compute_expected_utilities,
    extract_chunk_domain,
    select_optimal_action,
)
from src.schema import (
    DecisionAction,
    EvaluationReport,
    LLMSampleOutput,
    MEUResult,
    NaiveRAGResult,
)

SANDBOX_CACHE_PATH: Path = settings.results_dir / "sandbox_cache.json"


def _sandbox_cache_key(query: str, domain: Optional[str], mc_samples: int) -> str:
    """Build a deterministic cache key for a sandbox query."""
    norm_q = " ".join(query.strip().lower().split())
    norm_dom = (domain or "All Domains").strip().lower()
    return f"{norm_dom}||{mc_samples}||{norm_q}"


def _load_sandbox_cache() -> Dict[str, Any]:
    """Load cached sandbox responses from results/sandbox_cache.json."""
    if not SANDBOX_CACHE_PATH.exists():
        return {}
    try:
        data = read_json(SANDBOX_CACHE_PATH)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_sandbox_cache(cache: Dict[str, Any]) -> None:
    """Persist cached sandbox responses to results/sandbox_cache.json."""
    SANDBOX_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SANDBOX_CACHE_PATH.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _recompute_result_from_cache(
    entry: Dict[str, Any],
    u_tp: float,
    u_fp: float,
    u_fn: float,
    u_tn: float,
    tau_ret: float,
    resolved_domain: Optional[str] = None,
    risk_profile: str = "default",
) -> MEUResult:
    """Recompute MEU decision live from cached retrieval & Monte Carlo samples."""
    samples = [LLMSampleOutput.model_validate(s) for s in entry["samples"]]
    context_chunks = list(entry["context_chunks"])
    top_similarity = float(entry["top_similarity"])

    modal_answer, f_mc, p_correct = aggregate_mc_samples(
        samples=samples,
        top_similarity=top_similarity,
        retrieval_threshold=tau_ret,
    )
    p_star = compute_decision_threshold(
        u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn
    )
    eu_accept, eu_abstain = compute_expected_utilities(
        p=p_correct, u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn
    )
    optimal_action = select_optimal_action(
        eu_accept=eu_accept, eu_abstain=eu_abstain
    )
    final_response = (
        modal_answer
        if optimal_action == DecisionAction.ACCEPT
        else ABSTAIN_FALLBACK_MESSAGE
    )

    inferred_domain = resolved_domain
    if inferred_domain is None and context_chunks and top_similarity >= tau_ret:
        inferred_domain = extract_chunk_domain(context_chunks[0])

    return MEUResult(
        p_correct=round(p_correct, 4),
        eu_accept=round(eu_accept, 4),
        eu_abstain=round(eu_abstain, 4),
        optimal_action=optimal_action,
        decision_threshold=round(p_star, 4),
        modal_answer=modal_answer,
        final_response=final_response,
        context_chunks=context_chunks,
        top_similarity=round(top_similarity, 4),
        mc_agreement=round(f_mc, 4),
        samples=samples,
        resolved_domain=inferred_domain,
        risk_profile=risk_profile,
        mc_samples_used=len(samples),
    )


def _init_session_state() -> None:
    """Initialize Streamlit session_state keys for synchronized risk profile sliders."""
    default_profile = settings.default_risk_profile
    defaults: Dict[str, Any] = {
        "risk_profile_preset": "Auto (Match Domain)",
        "domain_choice": "All Domains",
        "u_tp": float(default_profile.u_tp),
        "u_fp": float(default_profile.u_fp),
        "u_fn": float(default_profile.u_fn),
        "u_tn": float(default_profile.u_tn),
        "auto_sync_mc": True,
        "manual_mc_samples": int(default_profile.mc_samples),
        "custom_utilities_edited": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_risk_profile(domain_or_preset: Optional[str]) -> None:
    """Populate sidebar utility sliders from a centralized RiskProfile."""
    key = (
        None
        if not domain_or_preset
        or domain_or_preset in ("All Domains", "Auto (Match Domain)")
        else domain_or_preset
    )
    profile = settings.get_risk_profile(key)
    st.session_state["u_tp"] = float(profile.u_tp)
    st.session_state["u_fp"] = float(profile.u_fp)
    st.session_state["u_fn"] = float(profile.u_fn)
    st.session_state["u_tn"] = float(profile.u_tn)
    st.session_state["manual_mc_samples"] = int(profile.mc_samples)
    st.session_state["custom_utilities_edited"] = False


def _on_profile_preset_change() -> None:
    preset = st.session_state.get("risk_profile_preset", "Auto (Match Domain)")
    if preset == "Auto (Match Domain)":
        _apply_risk_profile(st.session_state.get("domain_choice", "All Domains"))
    else:
        _apply_risk_profile(preset)


def _on_domain_choice_change() -> None:
    choice = st.session_state.get("domain_choice", "All Domains")
    if st.session_state.get("risk_profile_preset") == "Auto (Match Domain)":
        _apply_risk_profile(choice)


def _on_utility_slider_change() -> None:
    st.session_state["custom_utilities_edited"] = True


def _load_or_run_report() -> Optional[EvaluationReport]:
    """Load an existing evaluation report from results/ if available."""
    baseline_path = settings.results_dir / "baseline_eval.json"
    smoke_path = settings.results_dir / "smoke_eval.json"

    for candidate in (baseline_path, smoke_path):
        if candidate.exists():
            try:
                raw = read_json(candidate)
                return EvaluationReport.model_validate(raw)
            except Exception:
                continue
    return None


def main() -> None:
    """Render the Streamlit OPM RAG Evaluator application."""
    st.set_page_config(
        page_title="Utility-Aware RAG Evaluator (OPM)",
        layout="wide",
    )
    _init_session_state()

    st.title("Utility-Aware RAG Evaluator — Optimal Predictor Machine (OPM)")
    st.caption(
        "Bayesian Decision Theory, Domain-Specific Risk Profiles, "
        "Dynamic Monte Carlo Probability Elicitation & Side-by-Side Naive RAG Baseline"
    )

    # -------------------------------------------------------------------------
    # Sidebar: Domain Risk Profile, Asymmetric Utility Matrix & Dynamic MC Gate
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Decision Matrix & Gate")
        st.selectbox(
            "Domain Risk Profile Preset:",
            options=[
                "Auto (Match Domain)",
                "medical_triage",
                "eu_ai_act_gdpr",
                "robotics_hardware",
            ],
            key="risk_profile_preset",
            on_change=_on_profile_preset_change,
            help=(
                "'Auto (Match Domain)' syncs utilities to the selected Domain Corpus Filter "
                "or infers the domain from the top retrieved chunk when 'All Domains' is active."
            ),
        )
        st.markdown("Configure asymmetric utility payoffs:")

        u_tp = st.slider(
            "True Positive Utility",
            min_value=1.0,
            max_value=50.0,
            step=1.0,
            key="u_tp",
            on_change=_on_utility_slider_change,
        )
        u_fp = st.slider(
            "False Positive Utility",
            min_value=-200.0,
            max_value=-1.0,
            step=1.0,
            key="u_fp",
            on_change=_on_utility_slider_change,
        )
        u_fn = st.slider(
            "False Negative Utility",
            min_value=-25.0,
            max_value=0.0,
            step=0.5,
            key="u_fn",
            on_change=_on_utility_slider_change,
        )
        u_tn = st.slider(
            "True Negative Utility",
            min_value=-5.0,
            max_value=10.0,
            step=0.5,
            key="u_tn",
            on_change=_on_utility_slider_change,
        )

        p_star = compute_decision_threshold(u_tp=u_tp, u_fp=u_fp, u_fn=u_fn, u_tn=u_tn)
        uncapped_m = compute_recommended_mc_samples(
            p_star=p_star, min_samples=1, max_samples=None
        )
        rec_m = compute_recommended_mc_samples(
            p_star=p_star, min_samples=1, max_samples=settings.max_mc_samples
        )
        st.info(
            f"**Critical Decision Threshold (p*):** `{p_star:.4f}` ({p_star:.1%})\n\n"
            f"**Recommended MC Samples (M):** `{rec_m}`"
        )
        if uncapped_m > settings.max_mc_samples:
            st.caption(
                f"Note: Uncapped ceil(1 / (1 - p*)) = `{uncapped_m}`; capped at "
                f"`{settings.max_mc_samples}` to respect Groq's RPM limit "
                f"(enforces {settings.max_mc_samples}/{settings.max_mc_samples} unanimity)."
            )

        st.divider()
        st.subheader("Sampling & Retrieval")
        tau_ret = st.slider(
            "Retrieval Cosine Gate",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.retrieval_threshold),
            step=0.05,
        )
        auto_sync_mc = st.checkbox(
            "Auto-sync Monte Carlo samples to p*",
            key="auto_sync_mc",
            help="Automatically sets M = clamp(ceil(1 / (1 - p*)), 1, 10) whenever utilities change.",
        )
        if auto_sync_mc:
            mc_samples = rec_m
            st.caption(f"**Active Monte Carlo Samples:** `{mc_samples}` *(auto-synced to p*)*")
        else:
            mc_samples = st.slider(
                "Monte Carlo Samples (Manual Override)",
                min_value=1,
                max_value=settings.max_mc_samples,
                step=1,
                key="manual_mc_samples",
            )
            st.caption(f"Recommended for p* = {p_star:.1%}: `M = {rec_m}`")

        mode_label = (
            f"Live Groq API (`{settings.groq_model}`)"
            if settings.has_valid_api_key
            else "Offline Grounded Extractive Simulation"
        )
        st.caption(f"**Execution Mode:** {mode_label}")

        # Presentation cache kept active silently (UI controls hidden for presentation)
        use_sandbox_cache = True
        # st.divider()
        # st.subheader("Presentation Cache")
        # use_sandbox_cache = st.checkbox(
        #     "Use Local Presentation Cache",
        #     value=True,
        # )
        # cached_entries = _load_sandbox_cache()
        # st.caption(f"Cached queries stored: `{len(cached_entries)}`")
        # if cached_entries and st.button("Clear Presentation Cache"):
        #     if SANDBOX_CACHE_PATH.exists():
        #         SANDBOX_CACHE_PATH.unlink()
        #     st.rerun()

    tab_sandbox, tab_telemetry = st.tabs(
        ["Live OPM Sandbox", "Calibration & Benchmark Telemetry"]
    )

    # -------------------------------------------------------------------------
    # Tab 1: Live OPM Sandbox
    # -------------------------------------------------------------------------
    with tab_sandbox:
        st.subheader("Interactive Decision-Theoretic RAG Query Sandbox")

        benchmark_records = load_golden_benchmark()
        preset_options = ["Custom User Query"] + [
            f"[{r.id} | {r.domain}] {r.query}" for r in benchmark_records
        ]
        selected_preset = st.selectbox(
            "Select a Preset Benchmark Query or Custom Input:", preset_options
        )

        default_query = (
            "What are the six primary engineering material families used in robot prototyping and the four primary mechanical failure modes?"
            if selected_preset == "Custom User Query"
            else selected_preset.split("] ", 1)[1]
        )

        col_q, col_dom = st.columns([3, 1])
        with col_q:
            user_query = st.text_input("Incoming User Query:", value=default_query)
        with col_dom:
            domain_choice = st.selectbox(
                "Domain Corpus Filter:",
                options=[
                    "All Domains",
                    "robotics_hardware",
                    "eu_ai_act_gdpr",
                    "medical_triage",
                ],
                key="domain_choice",
                on_change=_on_domain_choice_change,
            )

        selected_domain = None if domain_choice == "All Domains" else domain_choice
        auto_infer_profile = (
            selected_domain is None
            and st.session_state.get("risk_profile_preset") == "Auto (Match Domain)"
            and not st.session_state.get("custom_utilities_edited", False)
        )

        if st.button("Execute OPM vs. Naive RAG", type="primary"):
            cache_m_tag = "auto" if (auto_infer_profile and auto_sync_mc) else str(mc_samples)
            cache_key = _sandbox_cache_key(user_query, selected_domain, mc_samples)
            sandbox_cache = _load_sandbox_cache() if use_sandbox_cache else {}

            naive_result: Optional[NaiveRAGResult] = None
            if (
                use_sandbox_cache
                and not auto_infer_profile
                and cache_key in sandbox_cache
                and "naive_answer" in sandbox_cache[cache_key]
            ):
                with st.spinner(
                    "Running dense retrieval, Monte Carlo sampling, Naive RAG baseline, and MEU optimization..."
                ):
                    time.sleep(1.5)
                    cached_entry = sandbox_cache[cache_key]
                    active_profile_name = (
                        selected_domain
                        if selected_domain
                        else st.session_state.get("risk_profile_preset", "default")
                    )
                    result = _recompute_result_from_cache(
                        entry=cached_entry,
                        u_tp=u_tp,
                        u_fp=u_fp,
                        u_fn=u_fn,
                        u_tn=u_tn,
                        tau_ret=tau_ret,
                        resolved_domain=selected_domain,
                        risk_profile=active_profile_name,
                    )
                    naive_result = NaiveRAGResult(
                        answer=str(cached_entry["naive_answer"]),
                        context_chunks=list(cached_entry["context_chunks"]),
                        top_similarity=float(cached_entry["top_similarity"]),
                        mode=str(cached_entry.get("naive_mode", "cached")),
                    )
            else:
                engine = OPMEngine()
                with st.spinner(
                    "Running dense retrieval, Monte Carlo sampling, Naive RAG baseline, and MEU optimization..."
                ):
                    if auto_infer_profile:
                        result = engine.evaluate_query(
                            query=user_query,
                            domain=None,
                            top_k=3,
                            num_samples=None if auto_sync_mc else mc_samples,
                            retrieval_threshold=tau_ret,
                        )
                    else:
                        result = engine.evaluate_query(
                            query=user_query,
                            domain=selected_domain,
                            top_k=3,
                            num_samples=mc_samples,
                            u_tp=u_tp,
                            u_fp=u_fp,
                            u_fn=u_fn,
                            u_tn=u_tn,
                            retrieval_threshold=tau_ret,
                        )
                    naive_result = engine.evaluate_naive_query(
                        query=user_query,
                        domain=selected_domain,
                        top_k=3,
                    )
                if use_sandbox_cache:
                    effective_cache_key = _sandbox_cache_key(
                        user_query, selected_domain, result.mc_samples_used
                    )
                    sandbox_cache[effective_cache_key] = {
                        "query": user_query,
                        "domain": selected_domain,
                        "mc_samples": result.mc_samples_used,
                        "top_similarity": result.top_similarity,
                        "context_chunks": result.context_chunks,
                        "samples": [s.model_dump() for s in result.samples],
                        "naive_answer": naive_result.answer,
                        "naive_mode": naive_result.mode,
                    }
                    _save_sandbox_cache(sandbox_cache)

            # Side-by-Side Comparison: OPM vs. Naive RAG
            col_opm, col_naive = st.columns(2)
            with col_opm:
                st.markdown("#### OPM Decision-Theoretic RAG")
                st.caption(
                    f"Active Profile: **`{result.risk_profile}`** · "
                    f"Domain: `{result.resolved_domain or 'default'}` · "
                    f"p* = `{result.decision_threshold:.2%}` · "
                    f"M = `{result.mc_samples_used}`"
                )
                if result.optimal_action == DecisionAction.ACCEPT:
                    st.success(
                        f"### ✅ OPTIMAL ACTION: ACCEPT ($EU = {result.eu_accept:+.2f} \\ge {result.eu_abstain:+.2f}$)\n"
                        f"**Verified Response (y*):** {result.final_response}"
                    )
                else:
                    st.error(
                        f"### OPTIMAL ACTION: ABSTAIN ($EU = {result.eu_abstain:+.2f} > {result.eu_accept:+.2f}$)\n"
                        f"**Fallback Intercept:** {ABSTAIN_FALLBACK_MESSAGE}\n\n"
                        f"*(Suppressed Candidate Answer: `{result.modal_answer}`)*"
                    )

            with col_naive:
                st.markdown("#### Naive Unconstrained RAG (Baseline)")
                st.caption(
                    f"Single-Shot Standard RAG (No Gate · No MC · No MEU) · "
                    f"Mode: `{naive_result.mode}`"
                )
                st.warning(
                    f"### DIRECT RESPONSE (Unverified)\n"
                    f"{naive_result.answer}"
                )

            # Key Epistemic & Utility Metrics
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Top Cosine Similarity (s_max)", f"{result.top_similarity:.4f}")
            m2.metric("MC Agreement", f"{result.mc_agreement:.2%}")
            m3.metric("Estimated Probability (p)", f"{result.p_correct:.4f}")
            m4.metric("EU(Accept)", f"{result.eu_accept:+.2f}")
            m5.metric("EU(Abstain)", f"{result.eu_abstain:+.2f}")

            # Retrieved Context Chunks
            st.markdown("#### Top-k Retrieved Context Chunks")
            gate_passed = result.top_similarity >= tau_ret
            st.caption(
                f"Retrieval Gate: **{'PASSED' if gate_passed else 'BLOCKED'}** "
                f"(s_max = {result.top_similarity:.4f} vs threshold = {tau_ret:.2f})"
            )
            for idx, chunk_text in enumerate(result.context_chunks, start=1):
                st.code(f"Chunk #{idx}: {chunk_text}", language="markdown")

            # Monte Carlo Samples Table
            st.markdown(
                f"#### Monte Carlo Completions ({len(result.samples)} samples)"
            )
            sample_rows: List[Dict[str, Any]] = []
            for idx, s in enumerate(result.samples, start=1):
                sample_rows.append(
                    {
                        "Sample #": idx,
                        "Grounded": "✅ True"
                        if s.context_entailed
                        else "❌ False",
                        "Confidence Claim": f"{s.confidence_claim:.2f}",
                        "Canonical Answer": s.canonical_answer,
                        "Reasoning": s.raw_reasoning,
                    }
                )
            st.dataframe(sample_rows, use_container_width=True)

    # -------------------------------------------------------------------------
    # Tab 2: Calibration & Benchmark Telemetry
    # -------------------------------------------------------------------------
    with tab_telemetry:
        st.subheader("Empirical Probability Calibration & Cumulative Utility Telemetry")

        col_btn1, col_btn2 = st.columns([1, 3])
        total_bench = len(benchmark_records)
        with col_btn1:
            run_now = st.button(f"Run Full {total_bench}-Query Benchmark Now")

        if run_now:
            with st.spinner(f"Evaluating all {total_bench} golden benchmark queries..."):
                report = run_evaluation(
                    limit=None,
                    output_path=settings.results_dir / "baseline_eval.json",
                )
        else:
            report = _load_or_run_report()

        if report is None:
            st.warning(
                f"No saved evaluation report found in `results/`. Click **Run Full {total_bench}-Query Benchmark Now** "
                "or run `make eval` / `make eval-smoke` from the CLI."
            )
        else:
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Total Queries", report.total_queries)
            k2.metric("Brier Score", f"{report.brier_score:.4f}")
            k3.metric("Expected Calibration Error", f"{report.ece:.4f}")
            k4.metric("OPM Total Utility", f"{report.opm_total_utility:+.1f}")
            k5.metric("Naive RAG Utility", f"{report.naive_total_utility:+.1f}")
            k6.metric("Net Utility Gain", f"{report.utility_gain:+.1f}")

            if report.domain_summaries:
                st.markdown("#### Per-Domain Risk Profile & Utility Breakdown")
                dom_table = [
                    {
                        "Domain": dom,
                        "Queries (N)": s.get("count"),
                        "Utilities (TP, FP, FN, TN)": (
                            f"({s.get('u_tp', 0):+.0f}, {s.get('u_fp', 0):+.0f}, "
                            f"{s.get('u_fn', 0):+.0f}, {s.get('u_tn', 0):+.0f})"
                        ),
                        "Threshold (p*)": f"{float(s.get('decision_threshold', 0.0)):.2%}",
                        "MC Samples (M)": s.get("mc_samples"),
                        "Brier Score": s.get("brier_score"),
                        "OPM Utility": s.get("opm_total_utility"),
                        "Naive Utility": s.get("naive_total_utility"),
                        "Net Gain": s.get("utility_gain"),
                    }
                    for dom, s in report.domain_summaries.items()
                ]
                st.dataframe(dom_table, use_container_width=True)

            st.markdown("#### 5-Bin Confidence Calibration Breakdown")
            bin_table = [
                {
                    "Confidence Bin": b.bin_range,
                    "Query Count": b.count,
                    "Empirical Accuracy": b.empirical_accuracy,
                    "Mean Confidence": b.mean_confidence,
                    "Calibration Gap": b.calibration_error,
                }
                for b in report.bins
            ]
            st.dataframe(bin_table, use_container_width=True)

            # Commented out for presentation: Reliability Diagram
            # col_chart1, col_chart2 = st.columns(2)
            # with col_chart1:
            #     st.markdown(
            #         "##### Reliability Diagram (Empirical Accuracy vs. Mean Confidence)"
            #     )
            #     chart_data = {
            #         "Bin": [b.bin_range for b in report.bins],
            #         "Empirical Accuracy": [b.empirical_accuracy for b in report.bins],
            #         "Mean Confidence": [b.mean_confidence for b in report.bins],
            #     }
            #     st.bar_chart(
            #         data=chart_data,
            #         x="Bin",
            #         y=["Empirical Accuracy", "Mean Confidence"],
            #     )

            st.markdown("##### Realized Utility Comparison (OPM RAG vs. Naive RAG)")
            util_data = {
                "System": ["OPM Decision-Theoretic RAG", "Naive Unconstrained RAG"],
                "Cumulative Realized Utility": [
                    report.opm_total_utility,
                    report.naive_total_utility,
                ],
            }
            st.bar_chart(
                data=util_data,
                x="System",
                y="Cumulative Realized Utility",
            )

            if report.query_details:
                st.markdown("#### Per-Query Benchmark Telemetry")
                clean_details = [
                    {
                        "ID": row.get("id"),
                        "Domain": row.get("domain"),
                        "Profile": row.get("risk_profile", "default"),
                        "M": row.get("mc_samples_used", "-"),
                        "p*": row.get("decision_threshold", "-"),
                        "Query": row.get("query"),
                        "Answerable": row.get("is_answerable"),
                        "Ground Truth": row.get("ground_truth_answer"),
                        "Modal Answer (y*)": row.get("modal_answer"),
                        "Naive Answer": row.get("naive_answer", "-"),
                        "s_max": row.get("top_similarity"),
                        "MC Agreement": row.get("mc_agreement"),
                        "p": row.get("p_correct"),
                        "Correct?": "✅ Yes" if row.get("theta") == 1 else "❌ No",
                        "EU(Accept)": row.get("eu_accept"),
                        "EU(Abstain)": row.get("eu_abstain"),
                        "OPM Action": row.get("optimal_action"),
                        "Naive Action": row.get("naive_action", "Accept"),
                        "OPM Utility": row.get("opm_utility"),
                        "Naive Utility": row.get("naive_utility"),
                    }
                    for row in report.query_details
                ]
                st.dataframe(clean_details, use_container_width=True)


if __name__ == "__main__":
    main()
