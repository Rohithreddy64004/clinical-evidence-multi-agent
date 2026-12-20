"""Local, deterministic evaluation for the supplied synthetic records."""

from clinical_evidence.evaluation.synthetic import (
    SyntheticEvaluation,
    evaluate_synthetic_dataset,
)

__all__ = ["SyntheticEvaluation", "evaluate_synthetic_dataset"]
