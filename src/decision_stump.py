"""Decision Stump Classifier (1-Level Decision Tree with Depth = 1)."""

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional
import pandas as pd


@dataclass
class DecisionStumpModel:
    """Represents a trained 1-level Decision Stump (Depth = 1).

    A Decision Stump tests exactly ONE attribute at the root and immediately assigns
    class labels at its leaves via majority voting.
    """

    stump_id: int
    split_attribute: str
    candidate_attributes: List[str]
    root_impurity: float
    split_impurity: float
    impurity_reduction: float
    branch_predictions: Dict[str, str]
    branch_distributions: Dict[str, Dict[str, int]]
    default_majority_class: str
    is_numeric: bool = False
    numeric_threshold: Optional[float] = None
    attribute_scores: Dict[str, float] = field(default_factory=dict)

    def predict_one(self, sample: Dict[str, str]) -> str:
        """Predict class label for a single sample using this 1-level Decision Stump."""
        raw_val = str(sample.get(self.split_attribute, "")).strip()

        if self.is_numeric and self.numeric_threshold is not None:
            try:
                num_val = float(raw_val)
                branch_key = f"<= {self.numeric_threshold:.3f}" if num_val <= self.numeric_threshold else f"> {self.numeric_threshold:.3f}"
                return self.branch_predictions.get(branch_key, self.default_majority_class)
            except ValueError:
                return self.default_majority_class

        return self.branch_predictions.get(raw_val, self.default_majority_class)

    def format_rule_summary(self) -> str:
        """Return a concise human-readable summary of the Decision Stump's single-level rule."""
        branches_str = " | ".join(f"[{val} → {cls}]" for val, cls in self.branch_predictions.items())
        return f"آزمون ریشه روی «{self.split_attribute}» (ΔGini={self.impurity_reduction:.4f}): {branches_str}"


class DecisionStumpTrainer:
    """Trains a 1-level Decision Stump on a given subset of candidate features (Forest-RI)."""

    @staticmethod
    def compute_gini(labels: List[str]) -> float:
        n = len(labels)
        if n == 0:
            return 0.0
        counts = Counter(labels)
        return float(1.0 - sum((c / n) ** 2 for c in counts.values()))

    @staticmethod
    def compute_entropy(labels: List[str]) -> float:
        n = len(labels)
        if n == 0:
            return 0.0
        counts = Counter(labels)
        return float(-sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0))

    @classmethod
    def compute_impurity(cls, labels: List[str], criterion: str = "gini") -> float:
        return cls.compute_gini(labels) if criterion == "gini" else cls.compute_entropy(labels)

    @staticmethod
    def get_majority_class(labels: List[str]) -> str:
        if not labels:
            return ""
        counts = Counter(labels)
        return sorted(counts.items(), key=lambda x: (-x[1], str(x[0])))[0][0]

    @classmethod
    def fit_stump(
        cls,
        df: pd.DataFrame,
        candidate_features: List[str],
        target_col: str,
        criterion: str = "gini",
        stump_id: int = 1,
    ) -> DecisionStumpModel:
        """Fit the optimal 1-level Decision Stump using only `candidate_features`."""
        labels = df[target_col].tolist()
        n = len(labels)
        root_imp = cls.compute_impurity(labels, criterion)
        default_cls = cls.get_majority_class(labels)

        best_attr = candidate_features[0]
        best_split_imp = float("inf")
        best_reduction = -1.0
        best_branch_preds: Dict[str, str] = {}
        best_branch_dists: Dict[str, Dict[str, int]] = {}
        attribute_scores: Dict[str, float] = {}

        for attr in candidate_features:
            weighted_imp = 0.0
            branch_preds: Dict[str, str] = {}
            branch_dists: Dict[str, Dict[str, int]] = {}

            for val, sub_df in df.groupby(attr, sort=True):
                sub_labels = sub_df[target_col].tolist()
                sub_n = len(sub_labels)
                weight = sub_n / n
                sub_imp = cls.compute_impurity(sub_labels, criterion)
                weighted_imp += weight * sub_imp

                val_str = str(val)
                branch_preds[val_str] = cls.get_majority_class(sub_labels)
                branch_dists[val_str] = dict(Counter(sub_labels))

            reduction = root_imp - weighted_imp
            attribute_scores[attr] = reduction

            if reduction > best_reduction + 1e-12 or (
                abs(reduction - best_reduction) <= 1e-12 and weighted_imp < best_split_imp
            ):
                best_reduction = reduction
                best_split_imp = weighted_imp
                best_attr = attr
                best_branch_preds = branch_preds
                best_branch_dists = branch_dists

        return DecisionStumpModel(
            stump_id=stump_id,
            split_attribute=best_attr,
            candidate_attributes=list(candidate_features),
            root_impurity=root_imp,
            split_impurity=best_split_imp,
            impurity_reduction=max(0.0, best_reduction),
            branch_predictions=best_branch_preds,
            branch_distributions=best_branch_dists,
            default_majority_class=default_cls,
            attribute_scores=attribute_scores,
        )
