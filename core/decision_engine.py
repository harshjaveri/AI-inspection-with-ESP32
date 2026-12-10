"""
Decision Engine — Apply configurable thresholds to predictions.

Converts a PredictionResult into one of three actionable decisions:
PASS, REJECT, or REVIEW.

The REVIEW zone is crucial: it prevents the system from making
overconfident decisions when the model is uncertain.
"""

from __future__ import annotations

from config.logging_config import get_logger
from models.data_models import PredictionResult
from models.enums import InspectionResult

logger = get_logger(__name__)


class DecisionEngine:
    """
    Applies configurable confidence thresholds to convert
    model predictions into inspection decisions.

    Decision Logic:
        - GOOD confidence ≥ pass_threshold   → PASS
        - BAD confidence  ≥ reject_threshold  → REJECT
        - Otherwise                           → REVIEW (human check needed)
    """

    DEFAULT_PASS_THRESHOLD = 0.85
    DEFAULT_REJECT_THRESHOLD = 0.85

    def __init__(
        self,
        pass_threshold: float = 0.85,
        reject_threshold: float = 0.85,
    ) -> None:
        """
        Args:
            pass_threshold: Minimum GOOD confidence to auto-pass.
            reject_threshold: Minimum BAD confidence to auto-reject.
        """
        self.pass_threshold = pass_threshold
        self.reject_threshold = reject_threshold
        self.validated_pass_threshold: float | None = None
        self.validated_reject_threshold: float | None = None
        logger.info(
            "DecisionEngine initialized: pass>=%.2f, reject>=%.2f",
            pass_threshold, reject_threshold,
        )

    @property
    def is_using_defaults(self) -> bool:
        """Return True if currently using uncalibrated default thresholds."""
        return (
            self.pass_threshold == self.DEFAULT_PASS_THRESHOLD
            and self.reject_threshold == self.DEFAULT_REJECT_THRESHOLD
            and self.validated_pass_threshold is None
            and self.validated_reject_threshold is None
        )

    def set_validated_thresholds(
        self,
        pass_threshold: float | None = None,
        reject_threshold: float | None = None,
    ) -> None:
        """Record thresholds validated through dataset evaluation."""
        if pass_threshold is not None:
            if not (0.0 <= pass_threshold <= 1.0):
                raise ValueError(f"pass_threshold must be in [0, 1], got {pass_threshold}")
            self.validated_pass_threshold = pass_threshold
            self.pass_threshold = pass_threshold

        if reject_threshold is not None:
            if not (0.0 <= reject_threshold <= 1.0):
                raise ValueError(f"reject_threshold must be in [0, 1], got {reject_threshold}")
            self.validated_reject_threshold = reject_threshold
            self.reject_threshold = reject_threshold

        logger.info(
            "Validated thresholds applied: pass>=%.2f, reject>=%.2f",
            self.pass_threshold, self.reject_threshold,
        )

    def decide(
        self,
        prediction: PredictionResult,
        pass_threshold: float | None = None,
        reject_threshold: float | None = None,
    ) -> InspectionResult:
        """
        Apply thresholds to a prediction.

        Args:
            prediction: The classifier or anomaly model output.
            pass_threshold: Optional override for pass threshold.
            reject_threshold: Optional override for reject threshold.

        Returns:
            InspectionResult.PASS, .REJECT, or .REVIEW
        """
        eff_pass = self.pass_threshold if pass_threshold is None else pass_threshold
        eff_reject = self.reject_threshold if reject_threshold is None else reject_threshold

        if not (0.0 <= eff_pass <= 1.0):
            raise ValueError(f"pass_threshold must be in [0, 1], got {eff_pass}")
        if not (0.0 <= eff_reject <= 1.0):
            raise ValueError(f"reject_threshold must be in [0, 1], got {eff_reject}")

        good_prob = prediction.probabilities.get("GOOD", 0.0)
        bad_prob = prediction.probabilities.get("BAD", 0.0)

        # Defect rejection takes precedence if bad threshold is met
        if bad_prob >= eff_reject and good_prob < eff_pass:
            decision = InspectionResult.REJECT
        elif good_prob >= eff_pass and bad_prob < eff_reject:
            decision = InspectionResult.PASS
        elif bad_prob >= eff_reject and good_prob >= eff_pass:
            # Ambiguous/conflicting zone
            decision = InspectionResult.REJECT if bad_prob >= good_prob else InspectionResult.PASS
        else:
            # Uncertain prediction zone -> Human review required
            decision = InspectionResult.REVIEW

        logger.debug(
            "Decision: %s (GOOD=%.3f, BAD=%.3f, thresholds: pass=%.2f, reject=%.2f)",
            decision.value, good_prob, bad_prob,
            eff_pass, eff_reject,
        )
        return decision

    def update_thresholds(
        self,
        pass_threshold: float | None = None,
        reject_threshold: float | None = None,
    ) -> None:
        """
        Adjust decision thresholds at runtime.

        This allows the user to tune sensitivity without retraining.
        Lower thresholds = more aggressive auto-decisions.
        Higher thresholds = more items sent to REVIEW.
        """
        if pass_threshold is not None:
            if not (0.0 <= pass_threshold <= 1.0):
                raise ValueError(f"pass_threshold must be in [0, 1], got {pass_threshold}")
            self.pass_threshold = pass_threshold

        if reject_threshold is not None:
            if not (0.0 <= reject_threshold <= 1.0):
                raise ValueError(f"reject_threshold must be in [0, 1], got {reject_threshold}")
            self.reject_threshold = reject_threshold

        logger.info(
            "Thresholds updated: pass≥%.2f, reject≥%.2f",
            self.pass_threshold, self.reject_threshold,
        )

    @property
    def review_zone(self) -> str:
        """Describe the current review zone for display."""
        status = " (defaults)" if self.is_using_defaults else " (calibrated)"
        return (
            f"Items with GOOD confidence < {self.pass_threshold:.0%} "
            f"AND BAD confidence < {self.reject_threshold:.0%} "
            f"will be sent for REVIEW.{status}"
        )
