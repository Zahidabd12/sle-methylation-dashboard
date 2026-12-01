"""
SLE DNA Methylation Clinical Classification Dashboard (GSE249639)
Interactive leak-free clinical inference simulation for Systemic Lupus
Erythematosus (SLE) vs. Healthy Control using sorted monocyte methylation
beta-values.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from export_demo_artifacts import build_and_export_demo_artifacts

# ---------------------------------------------------------------------------
# Page Configuration & Design Tokens (Slate & Azure Medical Palette)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SLE Methylation Clinical Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "azure": "#0284C7",
    "azure_soft": "#E0F2FE",
    "azure_border": "#BAE6FD",
    "emerald": "#059669",
    "emerald_soft": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    "rose": "#E11D48",
    "rose_soft": "#FFF1F2",
    "rose_border": "#FECDD3",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
}

SUBSET_DESCRIPTIONS = {
    "cMO": "Classical Monocytes (CD14++ CD16-)",
    "iMO": "Intermediate Monocytes (CD14++ CD16+)",
    "ncMO": "Non-Classical Monocytes (CD14+ CD16++)",
}

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "model_artifact.joblib"
TEST_CSV_PATH = BASE_DIR / "held_out_test_samples.csv"


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            /* Force clean light Slate & Azure surfaces even if OS uses dark mode */
            html, body, .stApp {{
                background-color: {COLORS['bg']} !important;
                color: {COLORS['text_primary']} !important;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }}
            header[data-testid="stHeader"] {{
                background-color: {COLORS['bg']} !important;
                border-bottom: 1px solid {COLORS['border']};
            }}
            section[data-testid="stSidebar"] {{
                background-color: {COLORS['surface']} !important;
                border-right: 1px solid {COLORS['border']} !important;
            }}
            section[data-testid="stSidebar"] * {{
                color: {COLORS['text_primary']};
            }}
            section[data-testid="stSidebar"] .stCaption,
            section[data-testid="stSidebar"] small {{
                color: {COLORS['text_muted']} !important;
            }}
            #MainMenu, footer {{ visibility: hidden; }}
            .block-container {{
                padding-top: 2.2rem !important;
                padding-bottom: 2.2rem !important;
                max-width: 1320px;
            }}

            /* Header Banner */
            .header-card {{
                background: {COLORS['surface']};
                border: 1px solid {COLORS['border']};
                border-left: 4px solid {COLORS['azure']};
                border-radius: 12px;
                padding: 1.15rem 1.45rem;
                margin-bottom: 1rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.85rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }}
            .header-title {{
                font-size: 1.4rem;
                font-weight: 800;
                color: {COLORS['text_primary']};
                margin: 0;
                line-height: 1.25;
                letter-spacing: -0.02em;
            }}
            .header-sub {{
                font-size: 0.88rem;
                color: {COLORS['text_secondary']};
                margin: 0.25rem 0 0 0;
            }}
            .pill-row {{
                display: flex;
                gap: 0.5rem;
                flex-wrap: wrap;
                align-items: center;
            }}
            .pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                padding: 0.32rem 0.78rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid {COLORS['border']};
                background: {COLORS['bg']};
                color: {COLORS['text_secondary']};
                white-space: nowrap;
            }}
            .pill-azure {{
                background: {COLORS['azure_soft']};
                color: {COLORS['azure']};
                border-color: {COLORS['azure_border']};
            }}
            .pill-emerald {{
                background: {COLORS['emerald_soft']};
                color: {COLORS['emerald']};
                border-color: {COLORS['emerald_border']};
            }}

            /* Status Banner */
            .status-banner {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem;
                padding: 0.78rem 1.15rem;
                border-radius: 10px;
                font-weight: 700;
                font-size: 0.9rem;
                margin-bottom: 1rem;
                border: 1px solid transparent;
            }}
            .status-match {{
                background: {COLORS['emerald_soft']};
                color: {COLORS['emerald']};
                border-color: {COLORS['emerald_border']};
            }}
            .status-mismatch {{
                background: {COLORS['rose_soft']};
                color: {COLORS['rose']};
                border-color: {COLORS['rose_border']};
            }}
            .status-neutral {{
                background: #F1F5F9;
                color: {COLORS['text_secondary']};
                border-color: {COLORS['border']};
            }}

            /* Comparison Cards (Symmetrical Height) */
            .compare-card {{
                background: {COLORS['surface']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
                padding: 1.35rem 1.5rem;
                min-height: 252px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }}
            .card-kicker {{
                font-size: 0.74rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {COLORS['text_muted']};
                margin-bottom: 0.4rem;
            }}
            .diagnosis-value {{
                font-size: 1.75rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                margin: 0.05rem 0 0.2rem 0;
                line-height: 1.15;
            }}
            .diagnosis-sub {{
                font-size: 0.85rem;
                color: {COLORS['text_secondary']};
                margin-bottom: 0.55rem;
            }}
            .meta-grid {{
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.7rem 1rem;
                margin-top: 0.75rem;
                padding-top: 0.85rem;
                border-top: 1px solid {COLORS['border']};
            }}
            .meta-item-label {{
                font-size: 0.7rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: {COLORS['text_muted']};
            }}
            .meta-item-value {{
                font-size: 0.9rem;
                font-weight: 600;
                color: {COLORS['text_primary']};
                margin-top: 0.12rem;
            }}

            /* Probability Bar */
            .prob-track {{
                width: 100%;
                height: 9px;
                background: #E2E8F0;
                border-radius: 999px;
                overflow: hidden;
                margin: 0.35rem 0 0.15rem 0;
            }}
            .prob-fill {{
                height: 100%;
                border-radius: 999px;
            }}
            .prob-row {{
                display: flex;
                justify-content: space-between;
                align-items: baseline;
                font-size: 0.84rem;
                color: {COLORS['text_secondary']};
            }}

            /* Bottom Section Cards */
            .panel-card {{
                background: {COLORS['surface']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
                padding: 1.25rem 1.4rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }}
            .section-heading {{
                font-size: 1.02rem;
                font-weight: 700;
                color: {COLORS['text_primary']};
                margin: 0 0 0.2rem 0;
            }}
            .section-caption {{
                font-size: 0.82rem;
                color: {COLORS['text_muted']};
                margin: 0 0 0.85rem 0;
            }}

            /* Clean Medical CpG Table */
            .cpg-table-wrap {{
                width: 100%;
                overflow-x: auto;
            }}
            .cpg-table {{
                width: 100%;
                border-collapse: collapse !important;
                border: none !important;
                font-size: 0.83rem;
                margin: 0 !important;
            }}
            .cpg-table thead th {{
                text-align: left;
                padding: 0.5rem 0.45rem !important;
                background: {COLORS['bg']} !important;
                color: {COLORS['text_secondary']} !important;
                font-size: 0.7rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                border: none !important;
                border-bottom: 1.5px solid {COLORS['border']} !important;
                white-space: nowrap;
            }}
            .cpg-table thead th.num,
            .cpg-table tbody td.num {{
                text-align: right;
                font-variant-numeric: tabular-nums;
                white-space: nowrap;
            }}
            .cpg-table tbody td {{
                padding: 0.48rem 0.45rem !important;
                border: none !important;
                border-bottom: 1px solid #F1F5F9 !important;
                color: {COLORS['text_primary']};
                vertical-align: middle;
                background: transparent !important;
            }}
            .cpg-table tbody tr:last-child td {{
                border-bottom: none !important;
            }}
            .cpg-table tbody tr:hover td {{
                background: #F8FAFC !important;
            }}
            .gene-name {{
                font-weight: 700;
                color: {COLORS['text_primary']};
                font-size: 0.84rem;
                line-height: 1.2;
            }}
            .probe-code {{
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.72rem;
                color: {COLORS['text_muted']};
                line-height: 1.2;
            }}
            .badge-sle {{
                display: inline-block;
                padding: 0.14rem 0.48rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 700;
                background: {COLORS['rose_soft']};
                color: {COLORS['rose']};
                border: 1px solid {COLORS['rose_border']};
                white-space: nowrap;
            }}
            .badge-ctrl {{
                display: inline-block;
                padding: 0.14rem 0.48rem;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 700;
                background: {COLORS['emerald_soft']};
                color: {COLORS['emerald']};
                border: 1px solid {COLORS['emerald_border']};
                white-space: nowrap;
            }}
            .table-footnote {{
                font-size: 0.77rem;
                color: {COLORS['text_muted']};
                margin-top: 0.85rem;
                padding-top: 0.65rem;
                border-top: 1px solid #F1F5F9;
                line-height: 1.45;
            }}
            /* Soften Streamlit native bordered containers to match cards */
            div[data-testid="stVerticalBlockBorderWrapper"] {{
                background: {COLORS['surface']} !important;
                border: 1px solid {COLORS['border']} !important;
                border-radius: 12px !important;
                padding: 0.35rem 0.55rem !important;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact & Data Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model_artifact(path: Path) -> dict[str, Any]:
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_builtin_samples(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_clinical_label(raw_val: Any) -> str | None:
    """Normalize diverse ground-truth encodings into 'SLE', 'Healthy Control', or None."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None
    text = str(raw_val).strip()
    if not text or text.lower() in {"nan", "none", "null", "n/a", "unknown"}:
        return None
    upper = text.upper()
    if upper in {"SLE", "1", "1.0", "POSITIVE", "CASE", "LUPUS"}:
        return "SLE"
    if upper in {
        "HEALTHY CONTROL",
        "HEALTHY",
        "CONTROL",
        "HD",
        "HC",
        "0",
        "0.0",
        "NEGATIVE",
    }:
        return "Healthy Control"
    return text


def get_confidence_tier(sle_prob: float) -> tuple[str, str]:
    """Return (badge_label, hex_color) from predicted SLE probability."""
    margin = abs(sle_prob - 0.5)
    if margin >= 0.35:
        return "High Confidence", COLORS["azure"]
    if margin >= 0.18:
        return "Moderate Confidence", COLORS["text_secondary"]
    return "Borderline", COLORS["amber"]


# ---------------------------------------------------------------------------
# Leak-Free Inference & Per-Probe Explainability
# ---------------------------------------------------------------------------
def run_inference_and_explain(
    sample_row: pd.Series,
    artifact: dict[str, Any],
    model_name: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Transform a single sample using training-fold imputer & scaler only,
    compute predicted class & SLE probability, and extract per-probe
    contributions (exact log-odds for LR; exact TreeSHAP for XGBoost).
    """
    selected_cpgs: list[str] = artifact["selected_cpgs"]
    imputer = artifact["imputer"]
    scaler = artifact["scaler"]
    model = artifact["classifiers"][model_name]

    raw_betas = pd.to_numeric(sample_row[selected_cpgs], errors="coerce").values.astype(
        float
    )
    missing_mask = np.isnan(raw_betas)
    out_of_range = bool(
        np.any((~missing_mask) & ((raw_betas < 0.0) | (raw_betas > 1.0)))
    )

    x_imp = imputer.transform(raw_betas.reshape(1, -1))
    x_scaled = scaler.transform(x_imp)

    sle_prob = float(model.predict_proba(x_scaled)[0, 1])
    pred_int = int(sle_prob >= threshold)
    pred_label = artifact["class_labels"][pred_int]

    if hasattr(model, "coef_"):
        coefs = np.asarray(model.coef_).ravel()
        contributions = (x_scaled.ravel() * coefs).astype(float)
        explain_method = "Standardized Value × LR Coefficient (Log-Odds Contribution)"
    elif isinstance(model, xgb.XGBClassifier):
        booster = model.get_booster()
        dmat = xgb.DMatrix(x_scaled)
        shap_vals = booster.predict(dmat, pred_contribs=True)[0]
        contributions = np.asarray(shap_vals[:-1], dtype=float)
        explain_method = "Exact TreeSHAP Contribution (Log-Odds Impact)"
    else:
        contributions = np.zeros(len(selected_cpgs), dtype=float)
        explain_method = "Feature Contribution"

    return {
        "raw_betas": raw_betas,
        "imputed_betas": x_imp.ravel(),
        "scaled_values": x_scaled.ravel(),
        "missing_mask": missing_mask,
        "out_of_range": out_of_range,
        "sle_prob": sle_prob,
        "pred_label": pred_label,
        "contributions": contributions,
        "explain_method": explain_method,
    }


def build_contribution_chart(
    selected_cpgs: list[str],
    cpg_metadata: dict[str, dict[str, Any]],
    imputed_betas: np.ndarray,
    contributions: np.ndarray,
) -> go.Figure:
    """Render a clean horizontal bar chart of per-probe SLE contributions."""
    records = []
    for cpg_id, beta_val, contrib in zip(selected_cpgs, imputed_betas, contributions):
        gene = cpg_metadata.get(cpg_id, {}).get("gene", "Unknown")
        records.append(
            {
                "label": f"{gene} ({cpg_id})",
                "gene": gene,
                "cpg_id": cpg_id,
                "beta": float(beta_val),
                "contrib": float(contrib),
                "abs_contrib": abs(float(contrib)),
            }
        )

    df_plot = pd.DataFrame(records).sort_values("abs_contrib", ascending=True)
    bar_colors = [
        COLORS["rose"] if val >= 0 else COLORS["emerald"] for val in df_plot["contrib"]
    ]
    text_labels = [f"{val:+.3f}" for val in df_plot["contrib"]]

    fig = go.Figure(
        go.Bar(
            x=df_plot["contrib"],
            y=df_plot["label"],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            text=text_labels,
            textposition="outside",
            textfont=dict(size=11.5, color=COLORS["text_primary"]),
            cliponaxis=False,
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                "Patient β-value: %{customdata[2]:.4f}<br>"
                "SLE Log-Odds Impact: %{x:+.4f}<extra></extra>"
            ),
            customdata=df_plot[["gene", "cpg_id", "beta"]].values,
        )
    )

    max_abs = max(float(df_plot["abs_contrib"].max()), 0.25)
    pad = max_abs * 0.32

    fig.add_vline(x=0, line_width=1.5, line_color="#94A3B8")
    fig.update_layout(
        height=318,
        margin=dict(l=6, r=36, t=10, b=42),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(
            title="Log-Odds Impact  (← Healthy Control  |  SLE →)",
            title_font=dict(size=11.5, color=COLORS["text_secondary"]),
            tickfont=dict(size=11, color=COLORS["text_muted"]),
            range=[-(max_abs + pad), max_abs + pad],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(size=12, color=COLORS["text_primary"]),
            automargin=True,
        ),
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color=COLORS["text_primary"],
        ),
        showlegend=False,
    )
    return fig


def render_cpg_profile_html(
    selected_cpgs: list[str],
    cpg_metadata: dict[str, dict[str, Any]],
    imputed_betas: np.ndarray,
    missing_mask: np.ndarray,
    contributions: np.ndarray,
) -> str:
    """Render a crisp, zero-scroll medical HTML table for the selected CpG panel."""
    rows_html: list[str] = []
    for cpg_id, beta_val, is_missing, contrib in zip(
        selected_cpgs, imputed_betas, missing_mask, contributions
    ):
        meta = cpg_metadata.get(cpg_id, {})
        gene = html.escape(str(meta.get("gene", "—")))
        ctrl_ref = meta.get("healthy_mean_beta", np.nan)
        sle_ref = meta.get("sle_mean_beta", np.nan)
        direction = str(meta.get("direction", "Hypomethylated in SLE"))
        dir_short = "↓ Hypo" if "Hypo" in direction else "↑ Hyper"

        beta_str = f"{beta_val:.3f}*" if is_missing else f"{beta_val:.3f}"
        ctrl_str = f"{ctrl_ref:.3f}" if not np.isnan(ctrl_ref) else "—"
        sle_str = f"{sle_ref:.3f}" if not np.isnan(sle_ref) else "—"
        badge_html = (
            '<span class="badge-sle">→ SLE</span>'
            if contrib >= 0
            else '<span class="badge-ctrl">→ Control</span>'
        )

        rows_html.append(
            f'<tr>'
            f'<td><div class="gene-name">{gene}</div><div class="probe-code">{html.escape(cpg_id)}</div></td>'
            f'<td class="num"><strong>{beta_str}</strong></td>'
            f'<td class="num">{ctrl_str}</td>'
            f'<td class="num">{sle_str}</td>'
            f'<td style="white-space:nowrap;">{dir_short}</td>'
            f'<td style="text-align:right;">{badge_html}</td>'
            f'</tr>'
        )

    return (
        '<div class="cpg-table-wrap">'
        '<table class="cpg-table">'
        '<thead><tr>'
        '<th>Gene / Probe</th>'
        '<th class="num">Patient β</th>'
        '<th class="num">Ctrl β</th>'
        '<th class="num">SLE β</th>'
        '<th>SLE Dir.</th>'
        '<th class="num">Signal</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table>'
        '</div>'
        '<div class="table-footnote">'
        '<strong>β ∈ [0, 1]</strong> (0 = unmethylated, 1 = fully methylated). '
        'Reference <em>Ctrl β</em> and <em>SLE β</em> are computed strictly from the training fold.'
        '</div>'
    )


def run_batch_predictions(
    df_batch: pd.DataFrame,
    artifact: dict[str, Any],
    model_name: str,
    threshold: float,
) -> pd.DataFrame:
    """Run leak-free batch inference across all rows in an uploaded CSV."""
    selected_cpgs = artifact["selected_cpgs"]
    X_raw = df_batch[selected_cpgs].apply(pd.to_numeric, errors="coerce").values
    X_imp = artifact["imputer"].transform(X_raw)
    X_scaled = artifact["scaler"].transform(X_imp)

    probs = artifact["classifiers"][model_name].predict_proba(X_scaled)[:, 1]
    preds = [artifact["class_labels"][int(p >= threshold)] for p in probs]

    summary = pd.DataFrame(
        {
            "Sample ID": (
                df_batch["sample_id"].astype(str)
                if "sample_id" in df_batch.columns
                else [f"Row {i + 1}" for i in range(len(df_batch))]
            ),
            "Donor ID": (
                df_batch["donor_id"].astype(str)
                if "donor_id" in df_batch.columns
                else "Not Provided"
            ),
            "Subset": (
                df_batch["monocyte_subset"].astype(str)
                if "monocyte_subset" in df_batch.columns
                else "N/A"
            ),
            "Predicted": preds,
            "SLE Prob (%)": np.round(probs * 100.0, 1),
        }
    )

    if "actual_label" in df_batch.columns:
        actuals = [
            normalize_clinical_label(v) or "Not Provided"
            for v in df_batch["actual_label"]
        ]
        summary.insert(3, "Actual Label", actuals)
        summary["Status"] = [
            "Not Provided"
            if a == "Not Provided"
            else ("MATCH" if a == p else "MISMATCH")
            for a, p in zip(actuals, preds)
        ]

    return summary


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    # Ensure artifacts exist; allow 1-click generation if launched fresh
    if not ARTIFACT_PATH.exists() or not TEST_CSV_PATH.exists():
        st.warning(
            "Model artifact (`model_artifact.joblib`) or held-out test samples "
            "(`held_out_test_samples.csv`) were not found in the workspace."
        )
        if st.button("Generate Demo Artifacts Now", type="primary"):
            with st.spinner(
                "Training leak-free donor-grouped fold and exporting artifacts..."
            ):
                build_and_export_demo_artifacts(output_dir=BASE_DIR)
            st.rerun()
        st.info("Alternatively, run `python export_demo_artifacts.py` in your terminal.")
        st.stop()

    artifact = load_model_artifact(ARTIFACT_PATH)
    builtin_df = load_builtin_samples(TEST_CSV_PATH)
    selected_cpgs: list[str] = artifact["selected_cpgs"]
    cpg_metadata: dict[str, dict[str, Any]] = artifact["cpg_metadata"]
    training_summary: dict[str, Any] = artifact["training_summary"]

    # -----------------------------------------------------------------------
    # Sidebar: Input Source, Sample Picker, Model Toggle
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding-bottom: 0.6rem; border-bottom: 1px solid {COLORS['border']}; margin-bottom: 0.9rem;">
                <div style="font-size: 1.05rem; font-weight: 800; color: {COLORS['text_primary']};">
                    Clinical Inference Controls
                </div>
                <div style="font-size: 0.78rem; color: {COLORS['text_muted']}; margin-top: 0.15rem;">
                    GSE249639 • Leak-Free Fold Pipeline
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        model_names = list(artifact["classifiers"].keys())
        selected_model = st.radio(
            "Classification Model",
            options=model_names,
            index=0,
            help="Switch between models trained exclusively on the training fold.",
        )

        fold_m = training_summary["fold_metrics"].get(selected_model, {})
        if fold_m:
            st.caption(
                f"Held-out Fold {training_summary['fold_index']} — "
                f"ROC-AUC: **{fold_m['roc_auc']:.3f}** | "
                f"Acc: **{fold_m['accuracy'] * 100:.1f}%**"
            )

        st.divider()

        input_mode = st.radio(
            "Test Sample Source",
            options=["Built-in Held-Out Test Sample", "Upload Patient CSV"],
            index=0,
        )

        active_df: pd.DataFrame = builtin_df
        selected_row_idx: int = 0
        is_uploaded_batch: bool = False

        if input_mode == "Built-in Held-Out Test Sample":
            cohort_filter = st.radio(
                "Filter Test Fold",
                options=["All", "SLE", "Healthy Control"],
                index=0,
                horizontal=True,
            )
            filtered_df = (
                builtin_df
                if (cohort_filter is None or cohort_filter == "All")
                else builtin_df[builtin_df["actual_label"] == cohort_filter]
            ).reset_index(drop=True)

            if filtered_df.empty:
                st.warning("No samples match the selected filter.")
                st.stop()

            sample_options = [
                f"{row['donor_id']} | {row['monocyte_subset']} — {row['actual_label']}"
                for _, row in filtered_df.iterrows()
            ]
            selected_option = st.selectbox(
                "Select Built-in Held-Out Test Sample",
                options=sample_options,
                index=0,
                help="Unseen donors strictly excluded from model training and scaling.",
            )
            selected_row_idx = sample_options.index(selected_option)
            active_df = filtered_df

        else:
            uploaded_file = st.file_uploader(
                "Upload Test Sample CSV (β-values ∈ [0, 1])",
                type=["csv"],
                help=(
                    "Must include the 6 selected CpG columns. Optional columns: "
                    "actual_label, donor_id, monocyte_subset, sample_id."
                ),
            )
            st.download_button(
                label="Download Sample CSV Template",
                data=builtin_df.head(6).to_csv(index=False).encode("utf-8"),
                file_name="sle_test_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

            if uploaded_file is None:
                st.info("Upload a `.csv` file above to run inference.")
                st.stop()

            try:
                uploaded_df = pd.read_csv(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
                st.stop()

            if uploaded_df.empty:
                st.error("The uploaded CSV contains 0 rows.")
                st.stop()

            missing_cpgs = [c for c in selected_cpgs if c not in uploaded_df.columns]
            if missing_cpgs:
                st.error(
                    "Uploaded CSV is missing required CpG probe column(s): "
                    + ", ".join(f"`{c}`" for c in missing_cpgs)
                )
                st.stop()

            active_df = uploaded_df.reset_index(drop=True)
            is_uploaded_batch = len(active_df) > 1

            if len(active_df) > 1:
                row_labels = []
                for idx, r in active_df.iterrows():
                    sid = r.get("sample_id", f"Patient #{idx + 1}")
                    did = r.get("donor_id", "")
                    sub = r.get("monocyte_subset", "")
                    suffix = " | ".join(
                        str(x) for x in [did, sub] if pd.notna(x) and str(x).strip()
                    )
                    row_labels.append(f"{sid} ({suffix})" if suffix else str(sid))

                chosen_row = st.selectbox(
                    f"Inspect Patient ({len(active_df)} rows uploaded)",
                    options=row_labels,
                    index=0,
                )
                selected_row_idx = row_labels.index(chosen_row)

        with st.expander("Decision Threshold & Pipeline Audit", expanded=False):
            threshold = st.slider(
                "SLE Classification Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
            )
            st.markdown(
                f"""
                - **Feature Panel:** `{artifact['feature_selection_method']}`
                - **Train Fold:** {training_summary['n_train_samples']} samples ({training_summary['n_train_donors']} donors)
                - **Test Fold:** {training_summary['n_test_samples']} samples ({training_summary['n_test_donors']} donors)
                - **Train/Test Donor Overlap:** `{training_summary['donor_overlap']}` (Leak-Free)
                - **Data Source:** `{artifact['data_source']}`
                """
            )

    # -----------------------------------------------------------------------
    # Run Leak-Free Inference on Selected Patient
    # -----------------------------------------------------------------------
    sample_row = active_df.iloc[selected_row_idx]
    result = run_inference_and_explain(
        sample_row=sample_row,
        artifact=artifact,
        model_name=selected_model,
        threshold=threshold,
    )

    sample_id = html.escape(
        str(sample_row.get("sample_id", f"Sample #{selected_row_idx + 1}"))
    )
    donor_id = html.escape(
        str(sample_row["donor_id"])
        if "donor_id" in sample_row and pd.notna(sample_row["donor_id"])
        else "Not Provided"
    )
    monocyte_subset_raw = (
        str(sample_row["monocyte_subset"])
        if "monocyte_subset" in sample_row and pd.notna(sample_row["monocyte_subset"])
        else "Not Specified"
    )
    monocyte_subset = html.escape(monocyte_subset_raw)
    subset_full = html.escape(
        SUBSET_DESCRIPTIONS.get(monocyte_subset_raw, monocyte_subset_raw)
    )
    actual_label = normalize_clinical_label(sample_row.get("actual_label", None))

    pred_label = result["pred_label"]
    sle_prob = result["sle_prob"]
    sle_prob_pct = sle_prob * 100.0
    conf_label, conf_color = get_confidence_tier(sle_prob)

    # -----------------------------------------------------------------------
    # Header Bar
    # -----------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="header-card">
            <div>
                <div class="header-title">SLE DNA Methylation Clinical Classifier</div>
                <div class="header-sub">
                    Sorted Monocyte Epigenetic Inference Simulation &bull; GSE249639 ({len(selected_cpgs)}-CpG Panel)
                </div>
            </div>
            <div class="pill-row">
                <span class="pill pill-emerald">✓ Leak-Free Donor Split (0% Overlap)</span>
                <span class="pill pill-azure">Model: {html.escape(selected_model)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result["out_of_range"]:
        st.warning(
            "One or more input methylation values fall outside the expected β-value range [0, 1]. "
            "Verify that the uploaded file uses β-values rather than M-values."
        )
    if np.any(result["missing_mask"]):
        n_miss = int(np.sum(result["missing_mask"]))
        st.info(
            f"{n_miss} missing CpG value(s) detected and imputed using the training-fold median imputer (* marked in table)."
        )

    # -----------------------------------------------------------------------
    # Concordance / Validation Status Banner
    # -----------------------------------------------------------------------
    if actual_label is None:
        st.markdown(
            """
            <div class="status-banner status-neutral">
                <span>CLINICAL VERIFICATION: GROUND TRUTH NOT PROVIDED</span>
                <span>Inference Only (Unlabeled Sample)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif actual_label == pred_label:
        st.markdown(
            f"""
            <div class="status-banner status-match">
                <span>✓ MATCH / CORRECT CLASSIFICATION</span>
                <span>Predicted {html.escape(pred_label)} aligns with Actual Clinical Diagnosis ({html.escape(actual_label)})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-banner status-mismatch">
                <span>✕ MISMATCH DETECTED</span>
                <span>Model predicted {html.escape(pred_label)} (SLE Prob: {sle_prob_pct:.1f}%) vs. Actual Diagnosis ({html.escape(actual_label)})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Step 3A: Side-by-Side Comparison Cards (Actual vs. Predicted)
    # -----------------------------------------------------------------------
    col_actual, col_pred = st.columns(2, gap="medium")

    with col_actual:
        if actual_label == "SLE":
            actual_color = COLORS["rose"]
            actual_display = "SLE"
            actual_subtitle = "Systemic Lupus Erythematosus"
        elif actual_label == "Healthy Control":
            actual_color = COLORS["emerald"]
            actual_display = "Healthy Control"
            actual_subtitle = "Non-SLE Reference Donor"
        else:
            actual_color = COLORS["text_muted"]
            actual_display = "Ground Truth: Not Provided"
            actual_subtitle = "Unlabeled external test sample"

        age_str = (
            f"{int(sample_row['age'])} yrs"
            if "age" in sample_row and pd.notna(sample_row["age"])
            else "—"
        )
        sex_str = (
            html.escape(str(sample_row["sex"]))
            if "sex" in sample_row and pd.notna(sample_row["sex"])
            else "—"
        )

        st.markdown(
            f"""
            <div class="compare-card">
                <div>
                    <div class="card-kicker">Actual Clinical Diagnosis (Ground Truth)</div>
                    <div class="diagnosis-value" style="color: {actual_color};">{actual_display}</div>
                    <div class="diagnosis-sub">{actual_subtitle} &bull; Sample <strong>{sample_id}</strong></div>
                </div>
                <div class="meta-grid">
                    <div>
                        <div class="meta-item-label">Donor ID</div>
                        <div class="meta-item-value">{donor_id}</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Monocyte Subset</div>
                        <div class="meta-item-value">{monocyte_subset}</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Cell Population</div>
                        <div class="meta-item-value" style="font-size: 0.82rem; font-weight: 500;">{subset_full}</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Demographics</div>
                        <div class="meta-item-value" style="font-size: 0.85rem;">{sex_str} &bull; {age_str}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_pred:
        pred_color = COLORS["rose"] if pred_label == "SLE" else COLORS["emerald"]
        bar_color = COLORS["rose"] if sle_prob >= threshold else COLORS["emerald"]

        st.markdown(
            f"""
            <div class="compare-card">
                <div>
                    <div class="card-kicker">Model Prediction ({html.escape(selected_model)})</div>
                    <div class="diagnosis-value" style="color: {pred_color};">{html.escape(pred_label)}</div>
                    <div class="prob-row">
                        <span>Predicted SLE Probability</span>
                        <strong style="font-size: 1.02rem; color: {COLORS['text_primary']};">{sle_prob_pct:.1f}%</strong>
                    </div>
                    <div class="prob-track">
                        <div class="prob-fill" style="width: {min(max(sle_prob_pct, 1.5), 100.0):.1f}%; background: {bar_color};"></div>
                    </div>
                </div>
                <div class="meta-grid">
                    <div>
                        <div class="meta-item-label">Confidence Tier</div>
                        <div class="meta-item-value" style="color: {conf_color};">{conf_label}</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Decision Threshold</div>
                        <div class="meta-item-value">{threshold * 100:.0f}% SLE Prob.</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Healthy Control Prob.</div>
                        <div class="meta-item-value">{(1.0 - sle_prob) * 100:.1f}%</div>
                    </div>
                    <div>
                        <div class="meta-item-label">Preprocessing</div>
                        <div class="meta-item-value" style="font-size: 0.82rem; font-weight: 500;">Train-Fold Imputer + Scaler</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.05rem;'></div>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Step 3B: Explainability Chart & CpG Biomarker Panel Table
    # -----------------------------------------------------------------------
    col_chart, col_table = st.columns([1.0, 1.05], gap="medium")

    with col_chart:
        with st.container(border=True):
            st.markdown(
                "<div class='section-heading'>Per-Probe Feature Contribution</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='section-caption'>{html.escape(result['explain_method'])}</div>",
                unsafe_allow_html=True,
            )
            fig = build_contribution_chart(
                selected_cpgs=selected_cpgs,
                cpg_metadata=cpg_metadata,
                imputed_betas=result["imputed_betas"],
                contributions=result["contributions"],
            )
            st.plotly_chart(
                fig, use_container_width=True, config={"displayModeBar": False}
            )

    with col_table:
        table_html = render_cpg_profile_html(
            selected_cpgs=selected_cpgs,
            cpg_metadata=cpg_metadata,
            imputed_betas=result["imputed_betas"],
            missing_mask=result["missing_mask"],
            contributions=result["contributions"],
        )
        st.markdown(
            '<div class="panel-card" style="min-height: 414px;">'
            '<div class="section-heading">Selected CpG Methylation Profile</div>'
            '<div class="section-caption">'
            'Patient β-values compared against training-fold Control &amp; SLE reference means'
            '</div>'
            f'{table_html}'
            '</div>',
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Optional Multi-Row Batch Summary (for Uploaded Multi-Patient CSVs)
    # -----------------------------------------------------------------------
    if is_uploaded_batch:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        with st.expander(
            f"Batch Inference Summary ({len(active_df)} Uploaded Samples)",
            expanded=True,
        ):
            batch_df = run_batch_predictions(
                df_batch=active_df,
                artifact=artifact,
                model_name=selected_model,
                threshold=threshold,
            )
            st.dataframe(batch_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
