"""Model Evaluation Metrics: Confusion Matrix, Accuracy, Sensitivity, Specificity, Precision, Recall, F1, F-Beta."""

from dataclasses import dataclass
from typing import Dict, List
import pandas as pd


@dataclass
class EvaluationReport:
    """Stores complete classifier evaluation metrics."""

    accuracy: float
    error_rate: float
    sensitivity_recall: float
    specificity: float
    precision: float
    f1_score: float
    f_beta_score: float
    positive_class: str
    tp: int
    fn: int
    fp: int
    tn: int
    confusion_matrix_df: pd.DataFrame


class ModelEvaluator:
    """Computes Confusion Matrix and classification metrics (Accuracy, Sensitivity, Specificity, Precision, Recall, F-measures)."""

    @staticmethod
    def evaluate(
        y_true: List[str],
        y_pred: List[str],
        classes: List[str],
        positive_class: str = "",
        beta: float = 1.0,
    ) -> EvaluationReport:
        """Compute Confusion Matrix and all binary/multiclass one-vs-rest metrics."""
        n = len(y_true)
        if n == 0:
            empty_df = pd.DataFrame()
            return EvaluationReport(0, 0, 0, 0, 0, 0, 0, "", 0, 0, 0, 0, empty_df)

        pos_cls = positive_class if (positive_class and positive_class in classes) else classes[0]

        cm_counts: Dict[str, Dict[str, int]] = {
            actual: {pred: 0 for pred in classes} for actual in classes
        }
        for yt, yp in zip(y_true, y_pred):
            if yt in cm_counts and yp in cm_counts[yt]:
                cm_counts[yt][yp] += 1

        cm_rows = []
        for actual in classes:
            row_dict: Dict[str, object] = {"کلاس واقعی \\ پیش‌بینی": f"Actual = {actual}"}
            row_total = 0
            for pred in classes:
                cnt = cm_counts[actual][pred]
                row_dict[f"Predicted = {pred}"] = cnt
                row_total += cnt
            row_dict["جمع سطر (Total)"] = row_total
            cm_rows.append(row_dict)

        total_row: Dict[str, object] = {"کلاس واقعی \\ پیش‌بینی": "جمع ستون (Total)"}
        for pred in classes:
            total_row[f"Predicted = {pred}"] = sum(cm_counts[a][pred] for a in classes)
        total_row["جمع سطر (Total)"] = n
        cm_rows.append(total_row)

        cm_df = pd.DataFrame(cm_rows)

        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == pos_cls and yp == pos_cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == pos_cls and yp != pos_cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != pos_cls and yp == pos_cls)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt != pos_cls and yp != pos_cls)

        correct_all = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        accuracy = correct_all / n
        error_rate = 1.0 - accuracy

        p_total = tp + fn
        n_total = tn + fp

        sensitivity = (tp / p_total) if p_total > 0 else 0.0
        specificity = (tn / n_total) if n_total > 0 else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = sensitivity

        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        beta_sq = beta ** 2
        f_beta = (
            ((1 + beta_sq) * precision * recall) / (beta_sq * precision + recall)
            if (beta_sq * precision + recall) > 0
            else 0.0
        )

        return EvaluationReport(
            accuracy=accuracy,
            error_rate=error_rate,
            sensitivity_recall=sensitivity,
            specificity=specificity,
            precision=precision,
            f1_score=f1,
            f_beta_score=f_beta,
            positive_class=pos_cls,
            tp=tp,
            fn=fn,
            fp=fp,
            tn=tn,
            confusion_matrix_df=cm_df,
        )
