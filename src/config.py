"""Central configuration and environment singleton for the OPM RAG system."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from groq import Groq

# Load .env from project root if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

ABSTAIN_FALLBACK_MESSAGE = (
    "The available context does not contain sufficient verified information "
    "to answer this query safely."
)


def compute_decision_threshold(
    u_tp: float = 10.0,
    u_fp: float = -50.0,
    u_fn: float = -2.0,
    u_tn: float = 0.0,
) -> float:
    """Compute the critical probability threshold p* where EU(Accept) == EU(Abstain).

    Formula:
        p* = (u_TN - u_FP) / ((u_TP - u_FN) + (u_TN - u_FP))
    """
    numerator = u_tn - u_fp
    denominator = (u_tp - u_fn) + (u_tn - u_fp)
    if denominator <= 0.0:
        raise ValueError(
            f"Invalid utility matrix: denominator {denominator} must be positive."
        )
    p_star = numerator / denominator
    return float(max(0.0, min(1.0, p_star)))


def compute_recommended_mc_samples(
    p_star: float,
    min_samples: int = 1,
    max_samples: Optional[int] = 10,
) -> int:
    """Derive the minimum granular Monte Carlo sample count M from threshold p*.

    Formula:
        M_rec(p*) = clamp(ceil(1 / (1 - p*)), min_samples, max_samples)
    """
    floor_m = max(1, int(min_samples))
    clamped_p = float(max(0.0, min(1.0, p_star)))
    if clamped_p >= 1.0 - 1e-9:
        return max(floor_m, int(max_samples)) if max_samples is not None else max(floor_m, 10)
    if clamped_p <= 0.0:
        return floor_m

    raw = math.ceil((1.0 / (1.0 - clamped_p)) - 1e-9)
    result = max(floor_m, int(raw))
    if max_samples is not None:
        result = min(int(max_samples), result)
    return max(1, result)


@dataclass(frozen=True)
class RiskProfile:
    """Immutable domain-specific asymmetric utility matrix and derived OPM parameters."""

    name: str
    label: str
    u_tp: float
    u_fp: float
    u_fn: float
    u_tn: float
    max_mc_samples: int = 10
    mc_samples_override: Optional[int] = None

    def __post_init__(self) -> None:
        compute_decision_threshold(
            u_tp=self.u_tp, u_fp=self.u_fp, u_fn=self.u_fn, u_tn=self.u_tn
        )
        if self.max_mc_samples < 1:
            raise ValueError("max_mc_samples must be >= 1.")
        if self.mc_samples_override is not None and self.mc_samples_override < 1:
            raise ValueError("mc_samples_override must be >= 1.")

    @property
    def decision_threshold(self) -> float:
        """Critical probability threshold p* derived from this profile's utilities."""
        return compute_decision_threshold(
            u_tp=self.u_tp, u_fp=self.u_fp, u_fn=self.u_fn, u_tn=self.u_tn
        )

    @property
    def uncapped_mc_samples(self) -> int:
        """Uncapped theoretical sample count ceil(1 / (1 - p*))."""
        return compute_recommended_mc_samples(
            self.decision_threshold, min_samples=1, max_samples=None
        )

    @property
    def mc_samples(self) -> int:
        """Effective Monte Carlo sample count (clamped to max_mc_samples unless overridden)."""
        if self.mc_samples_override is not None:
            return self.mc_samples_override
        return compute_recommended_mc_samples(
            self.decision_threshold,
            min_samples=1,
            max_samples=self.max_mc_samples,
        )


def default_domain_risk_profiles(max_mc_samples: int = 10) -> Dict[str, RiskProfile]:
    """Build the centralized domain-specific risk profile registry."""
    return {
        "medical_triage": RiskProfile(
            name="medical_triage",
            label="Medical Triage (Life-Safety Critical)",
            u_tp=10.0,
            u_fp=-100.0,
            u_fn=-2.0,
            u_tn=0.0,
            max_mc_samples=max_mc_samples,
        ),
        "eu_ai_act_gdpr": RiskProfile(
            name="eu_ai_act_gdpr",
            label="EU AI Act & GDPR (Legal / Compliance)",
            u_tp=10.0,
            u_fp=-50.0,
            u_fn=-2.0,
            u_tn=0.0,
            max_mc_samples=max_mc_samples,
        ),
        "robotics_hardware": RiskProfile(
            name="robotics_hardware",
            label="Robotics Hardware (Engineering / Prototyping)",
            u_tp=10.0,
            u_fp=-20.0,
            u_fn=-3.0,
            u_tn=0.0,
            max_mc_samples=max_mc_samples,
        ),
    }


@dataclass(frozen=False)
class AppConfig:
    """Application-wide configuration parameters and decision-theoretic constants."""

    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip()
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    )
    fallback_model: str = field(
        default_factory=lambda: os.getenv(
            "FALLBACK_MODEL", "openai/gpt-oss-120b"
        ).strip()
    )
    fallback_models: List[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.getenv(
                "FALLBACK_MODELS",
                f"{os.getenv('FALLBACK_MODEL', 'openai/gpt-oss-120b').strip()},qwen/qwen3.8-27b",
            ).split(",")
            if m.strip()
        ]
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper().strip()
    )

    # Asymmetric Utility Matrix U(a, theta)
    utility_tp: float = field(
        default_factory=lambda: float(os.getenv("UTILITY_TP", "10.0"))
    )
    utility_fp: float = field(
        default_factory=lambda: float(os.getenv("UTILITY_FP", "-50.0"))
    )
    utility_fn: float = field(
        default_factory=lambda: float(os.getenv("UTILITY_FN", "-2.0"))
    )
    utility_tn: float = field(
        default_factory=lambda: float(os.getenv("UTILITY_TN", "0.0"))
    )

    # Monte Carlo & Retrieval Hyperparameters
    mc_samples: int = field(default_factory=lambda: int(os.getenv("MC_SAMPLES", "5")))
    max_mc_samples: int = field(
        default_factory=lambda: int(os.getenv("MAX_MC_SAMPLES", "10"))
    )
    mc_temperature: float = field(
        default_factory=lambda: float(os.getenv("MC_TEMPERATURE", "0.7"))
    )
    naive_temperature: float = field(
        default_factory=lambda: float(os.getenv("NAIVE_TEMPERATURE", "0.2"))
    )
    retrieval_threshold: float = field(
        default_factory=lambda: float(os.getenv("RETRIEVAL_THRESHOLD", "0.35"))
    )

    # Centralized Domain-Specific Risk Profiles
    domain_profiles: Dict[str, RiskProfile] = field(
        default_factory=lambda: default_domain_risk_profiles(
            max_mc_samples=int(os.getenv("MAX_MC_SAMPLES", "10"))
        )
    )

    # Groq Rate Limiting & Retry Settings (Free Plan defaults: 10 RPM, 8,000 TPM, 100 RPD;
    # live TPM/RPD ceilings auto-adapt from Groq x-ratelimit-* response headers)
    groq_rpm_limit: int = field(
        default_factory=lambda: int(os.getenv("GROQ_RPM_LIMIT", "10"))
    )
    groq_tpm_limit: int = field(
        default_factory=lambda: int(os.getenv("GROQ_TPM_LIMIT", "8000"))
    )
    groq_rate_limit_headroom: float = field(
        default_factory=lambda: float(os.getenv("GROQ_RATE_LIMIT_HEADROOM", "0.85"))
    )
    groq_max_retries: int = field(
        default_factory=lambda: int(os.getenv("GROQ_MAX_RETRIES", "5"))
    )
    groq_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("GROQ_MAX_TOKENS", "800"))
    )

    # Filesystem paths
    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    corpus_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "corpus")
    golden_eval_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "golden_eval.jsonl"
    )
    prompts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "prompts")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")

    @property
    def model_chain(self) -> List[str]:
        """Return deduplicated ordered list of primary + fallback Groq models."""
        candidates = [self.groq_model, self.fallback_model, *self.fallback_models]
        unique: List[str] = []
        for model_name in candidates:
            cleaned = (model_name or "").strip()
            if cleaned and cleaned not in unique:
                unique.append(cleaned)
        return unique

    @property
    def has_valid_api_key(self) -> bool:
        """Return True if a non-placeholder Groq API key is configured."""
        return bool(
            self.groq_api_key
            and self.groq_api_key != "your_groq_api_key_here"
            and len(self.groq_api_key) > 10
        )

    @property
    def default_risk_profile(self) -> RiskProfile:
        """Return the conservative global fallback RiskProfile from top-level config scalars."""
        return RiskProfile(
            name="default",
            label="Default Global Profile",
            u_tp=self.utility_tp,
            u_fp=self.utility_fp,
            u_fn=self.utility_fn,
            u_tn=self.utility_tn,
            max_mc_samples=self.max_mc_samples,
        )

    def get_risk_profile(self, domain: Optional[str] = None) -> RiskProfile:
        """Resolve a domain's RiskProfile, falling back to the conservative default."""
        if domain:
            normalized = domain.strip().lower()
            if normalized in self.domain_profiles:
                profile = self.domain_profiles[normalized]
                if profile.max_mc_samples != self.max_mc_samples:
                    return RiskProfile(
                        name=profile.name,
                        label=profile.label,
                        u_tp=profile.u_tp,
                        u_fp=profile.u_fp,
                        u_fn=profile.u_fn,
                        u_tn=profile.u_tn,
                        max_mc_samples=self.max_mc_samples,
                        mc_samples_override=profile.mc_samples_override,
                    )
                return profile
        return self.default_risk_profile


# Global singleton instance
settings = AppConfig()


def get_groq_client(api_key: Optional[str] = None) -> Optional[Groq]:
    """Instantiate and return a Groq client if a valid API key is available."""
    key = (api_key if api_key is not None else settings.groq_api_key).strip()
    if not key or key == "your_groq_api_key_here":
        return None
    # Disable SDK implicit retries so OPMEngine's rate limiter controls 429 backoff
    return Groq(api_key=key, max_retries=0)
