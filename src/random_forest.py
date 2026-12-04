"""Random Forest Classifier composed of Decision Stumps (Bootstrap Bagging + Forest-RI)."""

from collections import Counter
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.decision_stump import DecisionStumpModel, DecisionStumpTrainer


class RandomForestStumpClassifier:
    """Random Forest Ensemble Classifier using 1-level Decision Stumps as base learners.

    Implements:
    1. Bootstrap sampling with replacement (Bagging): generates D_i of size d for each tree M_i.
    2. Forest-RI (Random Input Selection): randomly selects F candidate attributes at each Decision Stump.
    3. Majority Voting across all k Decision Stumps.
    4. Out-of-Bag (OOB) accuracy estimation and Feature Importance aggregation.
    """

    def __init__(
        self,
        n_estimators: int = 15,
        max_features_mode: str = "sqrt",
        custom_max_features: Optional[int] = None,
        criterion: str = "gini",
        bootstrap: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = max(1, n_estimators)
        self.max_features_mode = max_features_mode
        self.custom_max_features = custom_max_features
        self.criterion = criterion
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.stumps: List[DecisionStumpModel] = []
        self.feature_names: List[str] = []
        self.target_name: str = ""
        self.classes_: List[str] = []
        self.feature_domains: Dict[str, List[str]] = {}
        self.oob_accuracy: float = 0.0
        self.feature_importances_: Dict[str, float] = {}
        self.bootstrap_logs: List[Dict[str, Any]] = []

    def _resolve_num_candidate_features(self, total_features: int) -> int:
        if total_features <= 1:
            return 1
        if self.max_features_mode == "sqrt":
            return max(1, int(round(math.sqrt(total_features))))
        if self.max_features_mode == "log2":
            return max(1, int(math.log2(total_features)) + 1)
        if self.max_features_mode == "all":
            return total_features
        if self.custom_max_features is not None:
            return max(1, min(total_features, int(self.custom_max_features)))
        return max(1, int(round(math.sqrt(total_features))))

    def fit(self, df: pd.DataFrame, feature_cols: List[str], target_col: str) -> "RandomForestStumpClassifier":
        """Train k Decision Stumps on Bootstrap samples with random feature subspaces (Forest-RI)."""
        if df.empty:
            raise ValueError("مجموعه داده آموزشی نمی‌تواند خالی باشد.")

        self.feature_names = list(feature_cols)
        self.target_name = target_col
        self.classes_ = sorted(df[target_col].unique().tolist(), key=str)
        self.feature_domains = {
            col: sorted(df[col].unique().tolist(), key=str) for col in feature_cols
        }

        n_samples = len(df)
        n_features = len(feature_cols)
        f_subspace_size = self._resolve_num_candidate_features(n_features)

        rng = np.random.default_rng(self.random_state)
        self.stumps = []
        self.bootstrap_logs = []

        oob_votes: Dict[int, List[str]] = {i: [] for i in range(n_samples)}
        raw_importance: Dict[str, float] = {col: 0.0 for col in feature_cols}

        for tree_idx in range(1, self.n_estimators + 1):
            if self.bootstrap and n_samples > 1:
                sampled_indices = rng.integers(0, n_samples, size=n_samples).tolist()
            else:
                sampled_indices = list(range(n_samples))

            in_bag_set = set(sampled_indices)
            oob_indices = [i for i in range(n_samples) if i not in in_bag_set]
            boot_df = df.iloc[sampled_indices].reset_index(drop=True)

            chosen_features = rng.choice(
                feature_cols, size=f_subspace_size, replace=False
            ).tolist()

            stump = DecisionStumpTrainer.fit_stump(
                df=boot_df,
                candidate_features=chosen_features,
                target_col=target_col,
                criterion=self.criterion,
                stump_id=tree_idx,
            )
            self.stumps.append(stump)

            raw_importance[stump.split_attribute] += stump.impurity_reduction + 0.05

            for oob_i in oob_indices:
                sample_dict = df.iloc[oob_i].to_dict()
                oob_votes[oob_i].append(stump.predict_one(sample_dict))

            self.bootstrap_logs.append(
                {
                    "شماره درخت (Stump #)": f"M_{tree_idx}",
                    "زیرمجموعه تصادفی ویژگی‌ها (F ویژگی)": ", ".join(chosen_features),
                    "ویژگی برنده ریشه (Root Split)": stump.split_attribute,
                    "کاهش ناخالصی (ΔGini)": round(stump.impurity_reduction, 4),
                    "تعداد نمونه‌های یکتای In-Bag": f"{len(in_bag_set)} / {n_samples}",
                    "تعداد نمونه‌های Out-of-Bag": len(oob_indices),
                    "قاعده تصمیم درخت (Decision Stump Rule)": stump.format_rule_summary(),
                }
            )

        oob_correct = 0
        oob_evaluated = 0
        true_labels = df[target_col].tolist()
        for idx_i, votes_list in oob_votes.items():
            if votes_list:
                oob_evaluated += 1
                maj_vote = DecisionStumpTrainer.get_majority_class(votes_list)
                if maj_vote == true_labels[idx_i]:
                    oob_correct += 1

        self.oob_accuracy = (oob_correct / oob_evaluated) if oob_evaluated > 0 else 1.0

        total_imp = sum(raw_importance.values())
        if total_imp > 0:
            self.feature_importances_ = {
                k: (v / total_imp) for k, v in sorted(raw_importance.items(), key=lambda x: -x[1])
            }
        else:
            self.feature_importances_ = {k: 1.0 / n_features for k in feature_cols}

        return self

    def predict_with_votes(self, sample: Dict[str, str]) -> Tuple[str, Dict[str, int], List[Dict[str, str]]]:
        """Predict class for a single sample and return vote counts and individual tree votes."""
        if not self.stumps:
            raise RuntimeError("مدل Random Forest هنوز آموزش ندیده است.")

        votes: List[str] = []
        tree_vote_details: List[Dict[str, str]] = []

        for stump in self.stumps:
            pred = stump.predict_one(sample)
            votes.append(pred)
            val_in_sample = str(sample.get(stump.split_attribute, ""))
            tree_vote_details.append(
                {
                    "درخت (Stump)": f"M_{stump.stump_id}",
                    "ویژگی بررسی‌شده": stump.split_attribute,
                    "مقدار در نمونه": val_in_sample,
                    "رأی درخت (Vote)": pred,
                }
            )

        vote_counts = dict(Counter(votes))
        final_prediction = sorted(vote_counts.items(), key=lambda x: (-x[1], str(x[0])))[0][0]
        return final_prediction, vote_counts, tree_vote_details

    def predict_dataframe(self, df: pd.DataFrame) -> List[str]:
        """Predict class labels for all rows in a DataFrame via Majority Voting."""
        preds: List[str] = []
        for _, row in df.iterrows():
            pred, _, _ = self.predict_with_votes(row.to_dict())
            preds.append(pred)
        return preds
