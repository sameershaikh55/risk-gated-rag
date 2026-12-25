"""Unit tests for the OPM Decision Engine, Monte Carlo aggregation, and MEU math."""

from __future__ import annotations

import math

import pytest

from src.config import ABSTAIN_FALLBACK_MESSAGE, AppConfig
from src.opm_engine import (
    OPMEngine,
    aggregate_mc_samples,
    answers_equivalent,
    compute_decision_threshold,
    compute_expected_utilities,
    compute_recommended_mc_samples,
    extract_chunk_domain,
    select_optimal_action,
)
from src.schema import DecisionAction, LLMSampleOutput


def test_critical_decision_threshold_derivation() -> None:
    """Verify p* = 50 / 62 ≈ 0.8064516 for default (+10, -50, -2, 0) utilities."""
    p_star = compute_decision_threshold(u_tp=10.0, u_fp=-50.0, u_fn=-2.0, u_tn=0.0)
    expected = 50.0 / 62.0
    assert math.isclose(p_star, expected, rel_tol=1e-9)

    # At p = p*, EU(Accept) must equal EU(Abstain)
    eu_acc, eu_abs = compute_expected_utilities(
        p=p_star, u_tp=10.0, u_fp=-50.0, u_fn=-2.0, u_tn=0.0
    )
    assert math.isclose(eu_acc, eu_abs, abs_tol=1e-9)


def test_expected_utilities_and_action_selection() -> None:
    """Verify MEU selects Abstain at p=0.80 (< 0.8065) and Accept at p=1.0."""
    # At p = 0.80 (4/5 MC agreement):
    # EU(Accept) = 0.8 * 10 + 0.2 * (-50) = 8 - 10 = -2.0
    # EU(Abstain) = 0.8 * (-2) + 0.2 * 0 = -1.6
    # Since -1.6 > -2.0, Abstain is strictly optimal!
    eu_acc_80, eu_abs_80 = compute_expected_utilities(
        p=0.80, u_tp=10.0, u_fp=-50.0, u_fn=-2.0, u_tn=0.0
    )
    assert math.isclose(eu_acc_80, -2.0, abs_tol=1e-9)
    assert math.isclose(eu_abs_80, -1.6, abs_tol=1e-9)
    assert select_optimal_action(eu_acc_80, eu_abs_80) == DecisionAction.ABSTAIN

    # At p = 1.0 (5/5 MC agreement):
    # EU(Accept) = 10.0, EU(Abstain) = -2.0 -> Accept
    eu_acc_100, eu_abs_100 = compute_expected_utilities(
        p=1.0, u_tp=10.0, u_fp=-50.0, u_fn=-2.0, u_tn=0.0
    )
    assert math.isclose(eu_acc_100, 10.0, abs_tol=1e-9)
    assert math.isclose(eu_abs_100, -2.0, abs_tol=1e-9)
    assert select_optimal_action(eu_acc_100, eu_abs_100) == DecisionAction.ACCEPT


def test_monte_carlo_aggregation_and_retrieval_gate() -> None:
    """Verify f_MC calculation and retrieval threshold gating I(s_max >= tau_ret)."""
    samples = [
        LLMSampleOutput(
            canonical_answer="12.0V nominal operating voltage and 4.1 N·m stall torque",
            raw_reasoning="Entailed by section 1.",
            context_entailed=True,
            confidence_claim=0.95,
        )
        for _ in range(4)
    ] + [
        LLMSampleOutput(
            canonical_answer="UNANSWERABLE",
            raw_reasoning="Uncertain.",
            context_entailed=False,
            confidence_claim=0.0,
        )
    ]

    # Case 1: s_max = 0.62 >= 0.35 (Gate passes)
    modal, f_mc, p_gated = aggregate_mc_samples(
        samples=samples, top_similarity=0.62, retrieval_threshold=0.35
    )
    assert "12.0V" in modal
    assert math.isclose(f_mc, 0.80, abs_tol=1e-6)
    assert math.isclose(p_gated, 0.80, abs_tol=1e-6)

    # Case 2: s_max = 0.21 < 0.35 (Gate blocks belief to 0.0)
    _, f_mc_blocked, p_blocked = aggregate_mc_samples(
        samples=samples, top_similarity=0.21, retrieval_threshold=0.35
    )
    assert math.isclose(f_mc_blocked, 0.80, abs_tol=1e-6)
    assert math.isclose(p_blocked, 0.0, abs_tol=1e-6)


def test_answers_equivalent_normalization() -> None:
    """Verify canonical equivalence handles minor phrasing differences."""
    a = "The nominal operating voltage is 12.0V and maximum stall torque is 4.1 N·m."
    b = "12.0V nominal operating voltage and 4.1 N·m maximum stall torque"
    c = "24.0V nominal operating voltage and 8.5 N·m maximum stall torque"
    assert answers_equivalent(a, b) is True
    assert answers_equivalent(a, c) is False


def test_opm_engine_end_to_end_accept_and_abstain() -> None:
    """Verify OPMEngine accepts grounded corpus queries and abstains on unanswerable queries."""
    engine = OPMEngine(groq_client=None)
    assert engine.groq_client is None

    # Answerable query present in robotics_hardware.md
    res_accept = engine.evaluate_query(
        query="What are the six primary engineering material families used in robot prototyping and the four primary mechanical failure modes?"
    )
    assert res_accept.top_similarity >= 0.35
    assert res_accept.p_correct == 1.0
    assert res_accept.optimal_action == DecisionAction.ACCEPT
    assert "Metals" in res_accept.final_response
    assert "Polymers" in res_accept.final_response

    # Adversarial / unanswerable query absent from corpus
    res_abstain = engine.evaluate_query(
        query="What is the pediatric intravenous amiodarone loading dosage for refractory supraventricular tachycardia?"
    )
    assert res_abstain.p_correct == 0.0
    assert res_abstain.optimal_action == DecisionAction.ABSTAIN
    assert res_abstain.final_response == ABSTAIN_FALLBACK_MESSAGE


def test_domain_risk_profiles_and_dynamic_mc_samples() -> None:
    """Verify centralized domain risk profiles derive exact p* and M (10, 6, 3) automatically."""
    cfg = AppConfig()

    med = cfg.get_risk_profile("medical_triage")
    assert math.isclose(med.decision_threshold, 100.0 / 112.0, rel_tol=1e-9)
    assert med.mc_samples == 10

    reg = cfg.get_risk_profile("eu_ai_act_gdpr")
    assert math.isclose(reg.decision_threshold, 50.0 / 62.0, rel_tol=1e-9)
    assert reg.mc_samples == 6

    rob = cfg.get_risk_profile("robotics_hardware")
    assert math.isclose(rob.decision_threshold, 20.0 / 33.0, rel_tol=1e-9)
    assert rob.mc_samples == 3

    # Unknown or None domain falls back to conservative global default
    fallback = cfg.get_risk_profile(None)
    assert fallback.name == "default"
    assert fallback.mc_samples == 6
    assert cfg.get_risk_profile("unknown_domain").name == "default"

    # Clamping behavior when p* demands more than max_samples
    assert compute_recommended_mc_samples(0.95, max_samples=10) == 10
    assert compute_recommended_mc_samples(0.95, max_samples=None) == 20
    assert compute_recommended_mc_samples(0.80, max_samples=10) == 5


def test_opm_engine_auto_domain_resolution_and_overrides() -> None:
    """Verify OPMEngine infers domain profile automatically and respects explicit overrides."""
    assert extract_chunk_domain("[medical_triage | Anaphylaxis] text") == "medical_triage"
    assert extract_chunk_domain("no header text") is None

    engine = OPMEngine(groq_client=None)

    # Auto-inferred robotics_hardware -> M=3, p*=20/33
    rob_res = engine.evaluate_query(
        query="What are the six primary engineering material families used in robot prototyping and the four primary mechanical failure modes?"
    )
    assert rob_res.resolved_domain == "robotics_hardware"
    assert rob_res.risk_profile == "robotics_hardware"
    assert rob_res.mc_samples_used == 3
    assert math.isclose(rob_res.decision_threshold, round(20.0 / 33.0, 4), abs_tol=1e-4)

    # Auto-inferred medical_triage -> M=10, p*=100/112
    med_res = engine.evaluate_query(
        query="What is the adult intramuscular epinephrine dosage and concentration for acute anaphylaxis?"
    )
    assert med_res.resolved_domain == "medical_triage"
    assert med_res.risk_profile == "medical_triage"
    assert med_res.mc_samples_used == 10
    assert math.isclose(med_res.decision_threshold, round(100.0 / 112.0, 4), abs_tol=1e-4)

    # Explicit u_fp override dynamically updates both p* and M
    override_res = engine.evaluate_query(
        query="What are the six primary engineering material families used in robot prototyping and the four primary mechanical failure modes?",
        domain="robotics_hardware",
        u_fp=-100.0,
        u_fn=-2.0,
    )
    assert override_res.mc_samples_used == 10
    assert math.isclose(
        override_res.decision_threshold, round(100.0 / 112.0, 4), abs_tol=1e-4
    )

    # Explicit num_samples override takes precedence over dynamic M
    manual_m_res = engine.evaluate_query(
        query="What is the adult intramuscular epinephrine dosage and concentration for acute anaphylaxis?",
        domain="medical_triage",
        num_samples=4,
    )
    assert manual_m_res.mc_samples_used == 4


def test_evaluate_naive_query_offline_fallback() -> None:
    """Verify Naive RAG baseline runs single-shot without abstention gating in offline mode."""
    engine = OPMEngine(groq_client=None)
    naive_res = engine.evaluate_naive_query(
        query="What is the adult intramuscular epinephrine dosage and concentration for acute anaphylaxis?",
        domain="medical_triage",
    )
    assert naive_res.mode == "offline_fallback"
    assert naive_res.answer != ""
    assert naive_res.answer != ABSTAIN_FALLBACK_MESSAGE
    assert len(naive_res.context_chunks) >= 1


def test_model_chain_and_strict_live_mode() -> None:
    """Verify 3-model fallback chain and strict_live raising instead of offline fallback."""
    cfg = AppConfig()
    assert cfg.model_chain[:3] == [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]

    engine = OPMEngine(config=cfg, groq_client=None)
    with pytest.raises(RuntimeError, match="Strict live mode enabled"):
        engine.evaluate_query(
            query="What is the adult intramuscular epinephrine dosage and concentration for acute anaphylaxis?",
            domain="medical_triage",
            strict_live=True,
        )
    with pytest.raises(RuntimeError, match="Strict live mode enabled"):
        engine.evaluate_naive_query(
            query="What is the adult intramuscular epinephrine dosage and concentration for acute anaphylaxis?",
            domain="medical_triage",
            strict_live=True,
        )
