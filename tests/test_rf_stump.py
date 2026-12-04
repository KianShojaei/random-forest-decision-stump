"""Unit tests verifying Decision Stump (Depth=1), Random Forest Bagging/Forest-RI, and Evaluation Metrics."""

import pytest
from src.data_loader import DatasetLoader
from src.decision_stump import DecisionStumpTrainer
from src.random_forest import RandomForestStumpClassifier
from src.evaluator import ModelEvaluator
from src.ui.styles import get_custom_css

HEART_CSV = """ChestPain,BloodPressure,Cholesterol,FastingSugar,MaxHeartRate,ExerciseAngina,HeartDisease
Asymptomatic,High,High,Yes,Low,Yes,Positive
Asymptomatic,High,High,No,Low,Yes,Positive
Typical,Normal,Normal,No,High,No,Negative
NonAnginal,Normal,Normal,No,High,No,Negative
Asymptomatic,High,Normal,Yes,Low,Yes,Positive
Atypical,Normal,Normal,No,High,No,Negative
Asymptomatic,Normal,High,No,Low,Yes,Positive
NonAnginal,Normal,High,No,High,No,Negative
Asymptomatic,High,High,Yes,Normal,Yes,Positive
Atypical,Normal,Normal,No,Normal,No,Negative
Typical,High,Normal,No,High,No,Negative
Asymptomatic,High,High,No,Low,No,Positive
"""


class TestRandomForestDecisionStump:
    """Verify 1-level Decision Stump, Random Forest voting, and evaluation metrics."""

    def test_single_decision_stump_depth_one(self) -> None:
        df = DatasetLoader.load_from_csv_string(HEART_CSV)
        features, target = DatasetLoader.detect_features_and_target(df)

        stump = DecisionStumpTrainer.fit_stump(df, features, target, criterion="gini")
        assert stump.split_attribute in features
        assert stump.impurity_reduction > 0.0
        for branch_val, pred_cls in stump.branch_predictions.items():
            assert pred_cls in ("Positive", "Negative")

    def test_random_forest_bagging_and_majority_voting(self) -> None:
        df = DatasetLoader.load_from_csv_string(HEART_CSV)
        features, target = DatasetLoader.detect_features_and_target(df)

        rf = RandomForestStumpClassifier(
            n_estimators=15,
            max_features_mode="sqrt",
            criterion="gini",
            bootstrap=True,
            random_state=42,
        )
        rf.fit(df, features, target)

        assert len(rf.stumps) == 15
        for s in rf.stumps:
            assert len(s.candidate_attributes) == 2

        preds = rf.predict_dataframe(df)
        assert len(preds) == len(df)
        report = ModelEvaluator.evaluate(df[target].tolist(), preds, rf.classes_, positive_class="Positive")
        assert report.accuracy >= 0.85

    def test_evaluation_metrics_exact_formulas(self) -> None:
        # TP=90, FN=210 (P=300), FP=140, TN=9560 (N=9700), Total=10000
        # Exact mathematical accuracy = (90 + 9560) / 10000 = 9650 / 10000 = 0.9650
        y_true = ["yes"] * 300 + ["no"] * 9700
        y_pred = ["yes"] * 90 + ["no"] * 210 + ["yes"] * 140 + ["no"] * 9560

        rep = ModelEvaluator.evaluate(y_true, y_pred, classes=["yes", "no"], positive_class="yes", beta=2.0)
        assert rep.tp == 90
        assert rep.fn == 210
        assert rep.fp == 140
        assert rep.tn == 9560
        assert pytest.approx(rep.sensitivity_recall, abs=1e-4) == 0.3000
        assert pytest.approx(rep.specificity, abs=1e-4) == 0.9856
        assert pytest.approx(rep.accuracy, abs=1e-4) == 0.9650
        assert pytest.approx(rep.precision, abs=1e-4) == (90 / 230)

    def test_stratified_k_fold_cross_validation(self) -> None:
        df = DatasetLoader.load_from_csv_string(HEART_CSV)
        _, target = DatasetLoader.detect_features_and_target(df)
        splits = DatasetLoader.stratified_k_fold_indices(df, target, k=3)
        assert len(splits) == 3
        for train_idx, val_idx in splits:
            assert len(set(train_idx).intersection(set(val_idx))) == 0

    def test_predict_with_votes_breakdown(self) -> None:
        df = DatasetLoader.load_from_csv_string(HEART_CSV)
        features, target = DatasetLoader.detect_features_and_target(df)
        rf = RandomForestStumpClassifier(n_estimators=7, random_state=10)
        rf.fit(df, features, target)

        sample = df.iloc[0].to_dict()
        final_pred, vote_counts, details = rf.predict_with_votes(sample)
        assert sum(vote_counts.values()) == 7
        assert len(details) == 7
        assert final_pred in ("Positive", "Negative")

    def test_custom_css_valid(self) -> None:
        css = get_custom_css()
        assert "<style>" in css
        assert "Vazirmatn" in css
