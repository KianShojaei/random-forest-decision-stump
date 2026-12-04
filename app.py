"""Random Forest Classifier with Decision Stumps - Interactive Streamlit Web Application."""

from pathlib import Path
import sys
from typing import List
import pandas as pd
import streamlit as st
from streamlit import runtime

if not runtime.exists():
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", sys.argv[0]] + sys.argv[1:]
    sys.exit(stcli.main())

import config
from src.data_loader import DatasetLoader
from src.decision_stump import DecisionStumpTrainer
from src.evaluator import ModelEvaluator
from src.random_forest import RandomForestStumpClassifier
from src.ui import (
    get_custom_css,
    render_evaluation_and_comparison_tab,
    render_forest_stumps_and_importance_tab,
    render_formulas_reference,
    render_header,
    render_interactive_voting_tab,
    render_summary_kpis,
)

st.set_page_config(
    page_title="جنگل تصادفی با درخت تصمیم Decision Stump",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_custom_css(), unsafe_allow_html=True)


def main() -> None:
    with st.sidebar:
        st.markdown(
            '<h3 style="display:flex; align-items:center; gap:8px;"><span class="ms-icon">tune</span> تنظیمات دیتاست و جنگل تصادفی</h3>',
            unsafe_allow_html=True,
        )

        input_source = st.radio(
            "منبع مجموعه داده ورودی:",
            [
                "دیتاست‌های نمونه آماده",
                "آپلود فایل دیتاست دلخواه (CSV / TXT)",
                "ورود یا ویرایش دستی دیتاست",
            ],
        )

        raw_csv_text = ""
        dataset_title = ""

        if input_source == "دیتاست‌های نمونه آماده":
            preset_keys = list(config.PRESET_DATASETS.keys())
            selected_preset = st.selectbox(
                "انتخاب مجموعه داده:",
                options=preset_keys,
                format_func=lambda k: config.PRESET_DATASETS[k]["name"],
            )
            preset_info = config.PRESET_DATASETS[selected_preset]
            dataset_title = preset_info["name"].split("(")[0].strip()
            st.caption(preset_info["desc"])
            raw_csv_text = Path(preset_info["path"]).read_text(encoding="utf-8")

        elif input_source == "آپلود فایل دیتاست دلخواه (CSV / TXT)":
            uploaded = st.file_uploader("فایل CSV دیتاست را انتخاب کنید:", type=["csv", "txt"])
            if uploaded is not None:
                raw_csv_text = uploaded.getvalue().decode("utf-8", errors="ignore")
                dataset_title = f"فایل آپلودشده ({uploaded.name})"
            else:
                st.info("لطفاً یک فایل CSV آپلود کنید.")
                raw_csv_text = Path(config.PRESET_DATASETS["heart_disease"]["path"]).read_text(encoding="utf-8")
                dataset_title = "تشخیص بیماری قلبی"

        else:
            default_csv = Path(config.PRESET_DATASETS["heart_disease"]["path"]).read_text(encoding="utf-8")
            raw_csv_text = st.text_area("داده‌های CSV:", value=default_csv, height=160)
            dataset_title = "دیتاست سفارشی کاربر"

        try:
            df = DatasetLoader.load_from_csv_string(raw_csv_text)
        except Exception as e:
            st.error(f"خطا در خواندن دیتاست: {e}")
            return

        if df.empty or len(df.columns) < 2:
            st.error("مجموعه داده باید حداقل دارای ۲ ستون و ۲ سطر باشد.")
            return

        st.markdown("---")
        all_cols = list(df.columns)
        target_col = st.selectbox(
            "ستون کلاس هدف (Target Class):",
            options=all_cols,
            index=len(all_cols) - 1,
        )
        auto_features, _ = DatasetLoader.detect_features_and_target(df, target_col=target_col)
        feature_cols: List[str] = st.multiselect(
            "ستون‌های ویژگی (Features):",
            options=[c for c in all_cols if c != target_col],
            default=auto_features,
        )
        if not feature_cols:
            st.error("حداقل یک ستون ویژگی انتخاب کنید.")
            return

        classes_list = sorted(df[target_col].unique().tolist(), key=str)
        positive_class = st.selectbox(
            "کلاس مثبت مرجع (جهت محاسبه Precision / Recall / Sensitivity):",
            options=classes_list,
            index=0,
        )

        st.markdown("---")
        st.markdown(
            '<div style="font-weight:700; display:flex; align-items:center; gap:6px; margin-bottom:6px;"><span class="ms-icon">forest</span> پارامترهای Random Forest (Decision Stumps):</div>',
            unsafe_allow_html=True,
        )

        n_estimators = st.slider(
            "تعداد درخت‌های Decision Stump در جنگل (k):",
            min_value=3,
            max_value=51,
            value=15,
            step=2,
        )

        max_feat_mode = st.selectbox(
            "تعداد ویژگی‌های تصادفی در هر گره (Forest-RI):",
            options=["sqrt", "log2", "custom", "all"],
            format_func=lambda m: {
                "sqrt": "جذر تعداد کل ویژگی‌ها (√p - استاندارد Forest-RI)",
                "log2": "لگاریتم مبنای ۲ ویژگی‌ها (log2(p) + 1)",
                "custom": "تعیین دستی تعداد ویژگی‌های کاندیدا (F)",
                "all": "همه ویژگی‌ها (Bagging خالص)",
            }[m],
        )

        custom_f = None
        if max_feat_mode == "custom":
            custom_f = st.slider("تعداد ویژگی‌های کاندیدا (F):", 1, len(feature_cols), max(1, len(feature_cols) // 2))

        criterion = st.selectbox(
            "معیار ناخالصی Decision Stump:",
            options=["gini", "entropy"],
            format_func=lambda c: "Gini Index (شاخص جینی)" if c == "gini" else "Information Gain (آنتروپی)",
        )

        st.markdown("---")
        st.markdown(
            '<div style="font-weight:700; display:flex; align-items:center; gap:6px; margin-bottom:6px;"><span class="ms-icon">fact_check</span> روش ارزیابی مدل (Validation Method):</div>',
            unsafe_allow_html=True,
        )
        eval_method = st.radio(
            "انتخاب روش ارزیابی دقت:",
            [
                "Stratified K-Fold Cross-Validation",
                "Holdout Method (Train / Test Split)",
                "Full Dataset Evaluation (Resubstitution)",
            ],
        )

        k_folds = 5
        test_ratio = 0.3
        if eval_method.startswith("Stratified"):
            k_folds = st.slider("تعداد افرازها (k-Fold):", min_value=2, max_value=min(10, len(df)), value=min(5, len(df)))
        elif eval_method.startswith("Holdout"):
            test_pct = st.slider("درصد داده‌های آزمون (Test Split %):", min_value=15, max_value=50, value=30, step=5)
            test_ratio = test_pct / 100.0

        beta_val = float(st.slider("ضریب β برای معیار F_β:", min_value=0.5, max_value=3.0, value=1.0, step=0.5))

    # Train full Random Forest model on full dataset for interactive inspection & OOB
    full_rf = RandomForestStumpClassifier(
        n_estimators=n_estimators,
        max_features_mode=max_feat_mode,
        custom_max_features=custom_f,
        criterion=criterion,
        bootstrap=True,
        random_state=42,
    )
    full_rf.fit(df, feature_cols, target_col)

    # Run selected evaluation strategy comparing Random Forest vs Single Decision Stump
    fold_accuracies: List[float] = []
    if eval_method.startswith("Stratified"):
        splits = DatasetLoader.stratified_k_fold_indices(df, target_col, k=k_folds, random_state=42)
        y_true_all: List[str] = []
        y_pred_rf_all: List[str] = []
        y_pred_single_all: List[str] = []

        for fold_i, (tr_idx, val_idx) in enumerate(splits):
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)

            rf_fold = RandomForestStumpClassifier(
                n_estimators=n_estimators,
                max_features_mode=max_feat_mode,
                custom_max_features=custom_f,
                criterion=criterion,
                bootstrap=True,
                random_state=42 + fold_i,
            )
            rf_fold.fit(tr_df, feature_cols, target_col)
            fold_preds = rf_fold.predict_dataframe(val_df)

            single_stump = DecisionStumpTrainer.fit_stump(tr_df, feature_cols, target_col, criterion=criterion)
            single_preds = [single_stump.predict_one(row.to_dict()) for _, row in val_df.iterrows()]

            val_true = val_df[target_col].tolist()
            y_true_all.extend(val_true)
            y_pred_rf_all.extend(fold_preds)
            y_pred_single_all.extend(single_preds)

            fold_acc = sum(1 for yt, yp in zip(val_true, fold_preds) if yt == yp) / len(val_true)
            fold_accuracies.append(fold_acc)

        eval_short = f"{k_folds}-Fold Stratified CV"

    elif eval_method.startswith("Holdout"):
        tr_df, te_df = DatasetLoader.stratified_holdout_split(df, target_col, test_ratio=test_ratio, random_state=42)
        rf_hold = RandomForestStumpClassifier(
            n_estimators=n_estimators,
            max_features_mode=max_feat_mode,
            custom_max_features=custom_f,
            criterion=criterion,
            bootstrap=True,
            random_state=42,
        )
        rf_hold.fit(tr_df, feature_cols, target_col)
        y_true_all = te_df[target_col].tolist()
        y_pred_rf_all = rf_hold.predict_dataframe(te_df)

        single_stump = DecisionStumpTrainer.fit_stump(tr_df, feature_cols, target_col, criterion=criterion)
        y_pred_single_all = [single_stump.predict_one(row.to_dict()) for _, row in te_df.iterrows()]
        eval_short = f"Holdout ({int((1-test_ratio)*100)}/{int(test_ratio*100)})"

    else:
        y_true_all = df[target_col].tolist()
        y_pred_rf_all = full_rf.predict_dataframe(df)
        single_stump = DecisionStumpTrainer.fit_stump(df, feature_cols, target_col, criterion=criterion)
        y_pred_single_all = [single_stump.predict_one(row.to_dict()) for _, row in df.iterrows()]
        eval_short = "Full Dataset"

    rf_report = ModelEvaluator.evaluate(
        y_true=y_true_all,
        y_pred=y_pred_rf_all,
        classes=classes_list,
        positive_class=positive_class,
        beta=beta_val,
    )
    single_report = ModelEvaluator.evaluate(
        y_true=y_true_all,
        y_pred=y_pred_single_all,
        classes=classes_list,
        positive_class=positive_class,
        beta=beta_val,
    )

    render_header(
        dataset_title=dataset_title,
        n_trees=n_estimators,
        eval_method=eval_short,
        criterion=criterion,
    )

    render_summary_kpis(
        rf_report=rf_report,
        single_stump_report=single_report,
        oob_accuracy=full_rf.oob_accuracy,
        n_trees=n_estimators,
    )

    tab_eval, tab_forest, tab_vote, tab_data, tab_math = st.tabs([
        "ارزیابی مدل، ماتریس درهم‌ریختگی و مقایسه با تک‌درخت",
        f"کالبدشکافی {n_estimators} درخت Decision Stump و اهمیت ویژگی‌ها",
        "پیش‌بینی نمونه جدید و رأی‌گیری اکثریت (Majority Voting)",
        f"جدول مجموعه داده و نتایج پیش‌بینی ({len(df)} نمونه)",
        "مرجع فرمول‌های ریاضی",
    ])

    with tab_eval:
        render_evaluation_and_comparison_tab(
            rf_report=rf_report,
            single_report=single_report,
            beta_val=beta_val,
            fold_accuracies=fold_accuracies,
        )

    with tab_forest:
        render_forest_stumps_and_importance_tab(rf=full_rf)

    with tab_vote:
        render_interactive_voting_tab(rf=full_rf, feature_cols=feature_cols, target_col=target_col)

    with tab_data:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#16a34a;">table_chart</span> جدول مجموعه داده به همراه پیش‌بینی جنگل تصادفی و تک‌درخت پایه</h4>',
            unsafe_allow_html=True,
        )
        full_single = DecisionStumpTrainer.fit_stump(df, feature_cols, target_col, criterion=criterion)
        df_show = df[feature_cols + [target_col]].copy()
        df_show["RandomForest_Prediction"] = full_rf.predict_dataframe(df)
        df_show["SingleStump_Prediction"] = [full_single.predict_one(r.to_dict()) for _, r in df.iterrows()]
        st.dataframe(df_show, width="stretch", hide_index=True)

    with tab_math:
        render_formulas_reference()


if __name__ == "__main__":
    main()
