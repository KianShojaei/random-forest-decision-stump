"""Streamlit UI rendering components for Random Forest with Decision Stumps."""

import html
from typing import Dict, List
import pandas as pd
import streamlit as st

from src.decision_stump import DecisionStumpModel
from src.evaluator import EvaluationReport
from src.random_forest import RandomForestStumpClassifier


def render_header(dataset_title: str, n_trees: int, eval_method: str, criterion: str) -> None:
    """Render hero header banner with Material Symbols icons."""
    header_html = (
        '<div class="app-hero-header">'
        '<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">'
        '<div>'
        '<h1 style="display: flex; align-items: center; gap: 10px;">'
        '<span class="ms-icon" style="font-size: 2.1rem;">forest</span>'
        '<span>سامانه طبقه‌بندی جنگل تصادفی مبتنی بر Decision Stump</span>'
        '</h1>'
        '<p>ترکیب نمونه‌برداری Bootstrap (Bagging)، انتخاب تصادفی زیرفضای ویژگی‌ها (Forest-RI) و رأی‌گیری اکثریت بین درخت‌های تصمیم یک‌سطحی</p>'
        '</div>'
        '<div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">'
        f'<span class="hero-pill"><span class="ms-icon">dataset</span> {html.escape(dataset_title)}</span>'
        f'<span class="hero-pill"><span class="ms-icon">park</span> تعداد درخت‌ها: {n_trees} Stump</span>'
        f'<span class="hero-pill"><span class="ms-icon">fact_check</span> ارزیابی: {html.escape(eval_method)} ({criterion.upper()})</span>'
        '</div></div></div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_summary_kpis(
    rf_report: EvaluationReport,
    single_stump_report: EvaluationReport,
    oob_accuracy: float,
    n_trees: int,
) -> None:
    """Render top 4 KPI cards comparing Random Forest vs. Single Decision Stump."""
    gain_vs_single = (rf_report.accuracy - single_stump_report.accuracy) * 100.0
    gain_sign = "+" if gain_vs_single >= 0 else ""

    kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">دقت جنگل تصادفی (Random Forest)</span><span class="ms-icon" style="color:#16a34a;">verified</span></div>'
        f'<div class="kpi-value">{rf_report.accuracy*100:.1f}%</div>'
        f'<div class="kpi-sub">نرخ خطا (Error Rate): {rf_report.error_rate*100:.1f}%</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">دقت تک‌درخت پایه (Single Stump)</span><span class="ms-icon" style="color:#16a34a;">compare_arrows</span></div>'
        f'<div class="kpi-value">{single_stump_report.accuracy*100:.1f}%</div>'
        f'<div class="kpi-sub">بهبود دقت با جنگل تصادفی: {gain_sign}{gain_vs_single:.1f}%</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">دقت Out-of-Bag (OOB Accuracy)</span><span class="ms-icon" style="color:#16a34a;">inventory_2</span></div>'
        f'<div class="kpi-value">{oob_accuracy*100:.1f}%</div>'
        f'<div class="kpi-sub">ارزیابی روی نمونه‌های خارج از کیسه ({n_trees} درخت)</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">امتیاز F1-Score جنگل تصادفی</span><span class="ms-icon" style="color:#16a34a;">analytics</span></div>'
        f'<div class="kpi-value">{rf_report.f1_score*100:.1f}%</div>'
        f'<div class="kpi-sub">Precision: {rf_report.precision*100:.1f}% | Recall: {rf_report.sensitivity_recall*100:.1f}%</div>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)


def render_evaluation_and_comparison_tab(
    rf_report: EvaluationReport,
    single_report: EvaluationReport,
    beta_val: float,
    fold_accuracies: List[float],
) -> None:
    """Render Confusion Matrix, full evaluation metrics table, and Random Forest vs Single Stump comparison."""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(
            f'<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#16a34a;">grid_on</span> ماتریس درهم‌ریختگی جنگل تصادفی (Confusion Matrix — کلاس مثبت: {html.escape(rf_report.positive_class)})</h4>',
            unsafe_allow_html=True,
        )
        st.dataframe(rf_report.confusion_matrix_df, width="stretch", hide_index=True)

        st.markdown(
            f'<div style="font-size:0.86rem; opacity:0.85; margin-top:6px;">'
            f'<b>TP (مثبت حقیقی):</b> {rf_report.tp} &nbsp;|&nbsp; '
            f'<b>FN (منفی کاذب):</b> {rf_report.fn} &nbsp;|&nbsp; '
            f'<b>FP (مثبت کاذب):</b> {rf_report.fp} &nbsp;|&nbsp; '
            f'<b>TN (منفی حقیقی):</b> {rf_report.tn}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if fold_accuracies:
            st.markdown("---")
            st.markdown("**نتایج تفکیکی در هر Fold (Stratified Cross-Validation):**")
            fold_df = pd.DataFrame(
                [
                    {"شماره Fold": f"Fold #{i+1}", "دقت (Accuracy)": f"{acc*100:.2f}%"}
                    for i, acc in enumerate(fold_accuracies)
                ]
            )
            st.dataframe(fold_df, width="stretch", hide_index=True)

    with col2:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#0284c7;">leaderboard</span> مقایسه جامع متریک‌های ارزیابی: Random Forest در برابر Single Decision Stump</h4>',
            unsafe_allow_html=True,
        )
        comp_rows = [
            {
                "معیار ارزیابی (Metric)": "Accuracy (دقت کل = (TP+TN)/All)",
                "جنگل تصادفی (Random Forest)": f"{rf_report.accuracy:.4f} ({rf_report.accuracy*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.accuracy:.4f} ({single_report.accuracy*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": "Error Rate (نرخ خطا = 1 - Accuracy)",
                "جنگل تصادفی (Random Forest)": f"{rf_report.error_rate:.4f} ({rf_report.error_rate*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.error_rate:.4f} ({single_report.error_rate*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": "Sensitivity / Recall (حساسیت = TP/P)",
                "جنگل تصادفی (Random Forest)": f"{rf_report.sensitivity_recall:.4f} ({rf_report.sensitivity_recall*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.sensitivity_recall:.4f} ({single_report.sensitivity_recall*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": "Specificity (ویژگی = TN/N)",
                "جنگل تصادفی (Random Forest)": f"{rf_report.specificity:.4f} ({rf_report.specificity*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.specificity:.4f} ({single_report.specificity*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": "Precision (صحت = TP/(TP+FP))",
                "جنگل تصادفی (Random Forest)": f"{rf_report.precision:.4f} ({rf_report.precision*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.precision:.4f} ({single_report.precision*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": "F1-Score (میانگین همساز Precision و Recall)",
                "جنگل تصادفی (Random Forest)": f"{rf_report.f1_score:.4f} ({rf_report.f1_score*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.f1_score:.4f} ({single_report.f1_score*100:.1f}%)",
            },
            {
                "معیار ارزیابی (Metric)": f"F_β Measure (β = {beta_val:.1f})",
                "جنگل تصادفی (Random Forest)": f"{rf_report.f_beta_score:.4f} ({rf_report.f_beta_score*100:.1f}%)",
                "تک‌درخت پایه (Single Stump)": f"{single_report.f_beta_score:.4f} ({single_report.f_beta_score*100:.1f}%)",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


def render_stump_graphviz(stump: DecisionStumpModel) -> str:
    """Build Graphviz DOT string for a selected 1-level Decision Stump."""
    lines = [
        "digraph DecisionStump {",
        '  graph [rankdir=TB, bgcolor="transparent", fontname="Segoe UI, Tahoma", nodesep=0.45, ranksep=0.55];',
        '  node [fontname="Segoe UI, Tahoma", fontsize=11, style="filled,rounded", penwidth=1.5];',
        '  edge [fontname="Segoe UI, Tahoma", fontsize=10, color="#64748b", penwidth=1.3];',
        f'  root [shape=box, fillcolor="#dbeafe", color="#2563eb", fontcolor="#1e3a8a", label="Root Stump #{stump.stump_id}: {stump.split_attribute} ?\\nRoot Impurity = {stump.root_impurity:.3f}\\nSplit Impurity = {stump.split_impurity:.3f} (Δ = {stump.impurity_reduction:.3f})"];',
    ]
    for idx, (branch_val, pred_cls) in enumerate(stump.branch_predictions.items(), start=1):
        dist = stump.branch_distributions.get(branch_val, {})
        dist_str = ", ".join(f"{k}:{v}" for k, v in dist.items())
        lines.append(
            f'  leaf{idx} [shape=box, fillcolor="#dcfce7", color="#16a34a", fontcolor="#14532d", label="Leaf Class: {pred_cls}\\n[{dist_str}]"];'
        )
        lines.append(f'  root -> leaf{idx} [label="  {branch_val}  "];')
    lines.append("}")
    return "\n".join(lines)


def render_forest_stumps_and_importance_tab(rf: RandomForestStumpClassifier) -> None:
    """Render all k Decision Stumps in the Random Forest, Feature Importance table, and visual 1-level tree inspector."""
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#16a34a;">bar_chart</span> درجه اهمیت ویژگی‌ها در جنگل تصادفی (Feature Importance)</h4>',
            unsafe_allow_html=True,
        )
        imp_rows = []
        selection_counts = {col: 0 for col in rf.feature_names}
        for s in rf.stumps:
            selection_counts[s.split_attribute] = selection_counts.get(s.split_attribute, 0) + 1

        for feat, imp_val in rf.feature_importances_.items():
            imp_rows.append(
                {
                    "ویژگی (Feature)": feat,
                    "تعداد انتخاب به عنوان ریشه Stump": f"{selection_counts.get(feat, 0)} از {len(rf.stumps)} درخت",
                    "اهمیت نسبی (%)": f"{imp_val*100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(imp_rows), width="stretch", hide_index=True)

    with col2:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#0284c7;">schema</span> مشاهده گرافیکی هر یک از درخت‌های ۱-سطحی (Decision Stumps) در جنگل</h4>',
            unsafe_allow_html=True,
        )
        stump_options = [
            f"درخت M_{s.stump_id} — ویژگی ریشه: «{s.split_attribute}» (از بین کاندیداهای Forest-RI: {', '.join(s.candidate_attributes)})"
            for s in rf.stumps
        ]
        chosen_idx = st.selectbox("انتخاب درخت از داخل جنگل تصادفی:", range(len(rf.stumps)), format_func=lambda i: stump_options[i])
        chosen_stump = rf.stumps[chosen_idx]
        try:
            st.graphviz_chart(render_stump_graphviz(chosen_stump), width="stretch")
        except Exception:
            st.code(chosen_stump.format_rule_summary())

    st.markdown("---")
    st.markdown(
        f'<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#16a34a;">view_list</span> جدول کامل {len(rf.stumps)} درخت Decision Stump ساخته‌شده با نمونه‌برداری Bootstrap و Forest-RI</h4>',
        unsafe_allow_html=True,
    )
    df_logs = pd.DataFrame(rf.bootstrap_logs)
    st.dataframe(df_logs, width="stretch", hide_index=True)


def render_interactive_voting_tab(
    rf: RandomForestStumpClassifier,
    feature_cols: List[str],
    target_col: str,
) -> None:
    """Render dynamic prediction form showing how each Decision Stump in the forest votes."""
    st.markdown(
        '<h3 style="display:flex; align-items:center; gap:8px;"><span class="ms-icon" style="color:#16a34a;">how_to_vote</span> پیش‌بینی نمونه جدید و مشاهده رأی‌گیری اکثریت (Majority Voting) بین درخت‌های جنگل</h3>',
        unsafe_allow_html=True,
    )
    st.caption("مقادیر ویژگی‌های نمونه جدید را انتخاب کنید تا رأی تک‌تک Decision Stumpها و نتیجه نهایی شمارش آرا نمایش داده شود:")

    cols = st.columns(min(4, max(1, len(feature_cols))))
    user_sample: Dict[str, str] = {}

    for idx, feat in enumerate(feature_cols):
        domain_vals = rf.feature_domains.get(feat, [""])
        with cols[idx % len(cols)]:
            user_sample[feat] = st.selectbox(
                f"ویژگی «{feat}»:",
                options=domain_vals,
                key=f"rf_pred_{feat}",
            )

    final_pred, vote_counts, tree_votes = rf.predict_with_votes(user_sample)
    total_votes = len(rf.stumps)
    winner_votes = vote_counts.get(final_pred, 0)
    winner_pct = (winner_votes / total_votes * 100.0) if total_votes > 0 else 0.0

    vote_breakdown_str = " &nbsp;|&nbsp; ".join(
        f"کلاس <b>{html.escape(cls)}</b>: {cnt} رأی ({(cnt/total_votes)*100:.1f}%)"
        for cls, cnt in sorted(vote_counts.items(), key=lambda x: -x[1])
    )

    st.markdown(
        f'<div class="vote-box">'
        f'<div style="font-size:1.18rem; font-weight:900; color:#16a34a; margin-bottom:6px;">'
        f'پیش‌بینی نهایی جنگل تصادفی (M*) برای «{html.escape(target_col)}»: '
        f'<span style="background:rgba(22,163,74,0.2); padding:3px 14px; border-radius:8px;">{html.escape(final_pred)}</span> '
        f'({winner_votes} از {total_votes} رأی — {winner_pct:.1f}%)'
        f'</div>'
        f'<div style="font-size:0.92rem;"><b>شمارش کل آرا بین {total_votes} درخت Decision Stump:</b> {vote_breakdown_str}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### برگه رأی تک‌تک درخت‌های Decision Stump برای این نمونه:")
    st.dataframe(pd.DataFrame(tree_votes), width="stretch", hide_index=True)


def render_formulas_reference() -> None:
    """Render clean, pure-English LTR mathematical formulas for Random Forest, Decision Stumps, and Evaluation Metrics."""
    st.markdown('<div class="math-ltr-box"><h4>1. 1-Level Decision Stump & Forest-RI Random Subspace Selection</h4></div>', unsafe_allow_html=True)
    st.latex(r"\mathcal{F}_i \subset \text{Attributes}, \quad |\mathcal{F}_i| = F = \lfloor\sqrt{p}\rfloor, \qquad A_i^* = \arg\min_{A \in \mathcal{F}_i} \text{Gini}_A(D_i)")
    st.latex(r"\text{Gini}(D_i) = 1 - \sum_{j=1}^{m} p_j^2, \qquad \text{Gini}_A(D_i) = \sum_{v \in \text{Values}(A)} \frac{|D_{i,v}|}{|D_i|} \, \text{Gini}(D_{i,v})")

    st.markdown('<div class="math-ltr-box"><h4>2. Bootstrap Aggregation (Bagging) & Majority Voting</h4></div>', unsafe_allow_html=True)
    st.latex(r"M^*(\mathbf{x}) = \arg\max_{c \in \mathcal{C}} \sum_{i=1}^{k} \mathbb{I}\left(M_i(\mathbf{x}) = c\right)")

    st.markdown('<div class="math-ltr-box"><h4>3. Classifier Evaluation Metrics (Confusion Matrix, Sensitivity, Specificity, F-Beta)</h4></div>', unsafe_allow_html=True)
    st.latex(r"\text{Accuracy} = \frac{TP + TN}{P + N}, \qquad \text{Error Rate} = 1 - \text{Accuracy} = \frac{FP + FN}{P + N}")
    st.latex(r"\text{Sensitivity (Recall)} = \frac{TP}{P} = \frac{TP}{TP + FN}, \qquad \text{Specificity} = \frac{TN}{N} = \frac{TN}{TN + FP}")
    st.latex(r"\text{Precision} = \frac{TP}{TP + FP}, \qquad F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}")
    st.latex(r"F_\beta = \frac{(1 + \beta^2) \times \text{Precision} \times \text{Recall}}{\beta^2 \times \text{Precision} + \text{Recall}}")
