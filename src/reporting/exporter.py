"""Structured CSV and ReportLab PDF research report generation."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def export_report_csv(
    dataset_info: Dict[str, Any],
    comparison_df: pd.DataFrame,
    anomaly_summary: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Export experimental metrics and benchmark comparisons to UTF-8 CSV bytes."""
    buf = io.StringIO()
    buf.write("# NetTwin AI - Network Digital Twin Research Report\n")
    buf.write(f"# Generated (UTC): {datetime.now(timezone.utc).isoformat()}\n")
    buf.write(f"# Dataset: {dataset_info.get('dataset_name', 'Unknown')}\n")
    buf.write(f"# Source: {dataset_info.get('dataset_source', 'Unknown')}\n")
    buf.write(f"# Demonstration Data: {dataset_info.get('is_demonstration_data', False)}\n")
    buf.write(f"# Target Formulation: {dataset_info.get('formulation_note', '')}\n\n")

    if not comparison_df.empty:
        buf.write("## Forecasting & Paper Benchmark Comparison\n")
        comparison_df.to_csv(buf, index=False)
        buf.write("\n")

    if anomaly_summary:
        buf.write("## Anomaly Detection Summary\n")
        anom_df = pd.DataFrame([anomaly_summary])
        anom_df.to_csv(buf, index=False)

    return buf.getvalue().encode("utf-8")


def _render_chart_png(
    comparison_df: pd.DataFrame,
    y_actual: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    model_label: str = "Best Model",
) -> Optional[io.BytesIO]:
    """Render a clean Matplotlib summary figure for embedding in the PDF report."""
    has_ts = y_actual is not None and y_pred is not None and len(y_actual) > 0
    has_cmp = not comparison_df.empty
    if not has_ts and not has_cmp:
        return None

    fig, axes = plt.subplots(1, 2 if (has_ts and has_cmp) else 1, figsize=(10.5, 3.6), dpi=160)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    idx = 0
    if has_ts:
        ax = axes[idx]
        idx += 1
        n_show = min(200, len(y_actual))
        x = np.arange(n_show)
        ax.plot(x, y_actual[-n_show:, 0], label="Actual Packet Ratio", color="#174F82", linewidth=1.4)
        ax.plot(x, y_pred[-n_show:, 0], label=f"Predicted ({model_label})", color="#2677C9", linestyle="--", linewidth=1.3)
        ax.set_title("Packet Ratio: Actual vs Predicted (Tail Window)", fontsize=10, fontweight="bold", color="#174F82")
        ax.set_xlabel("Test Step")
        ax.set_ylabel("TCP/UDP Ratio")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    if has_cmp:
        ax = axes[idx]
        models = comparison_df["Model"].tolist()
        paper_mae = [v if isinstance(v, (int, float)) else np.nan for v in comparison_df["Paper Packet MAE"]]
        our_mae = [v if isinstance(v, (int, float)) else np.nan for v in comparison_df["Our Packet MAE"]]
        x_pos = np.arange(len(models))
        w = 0.36
        ax.bar(x_pos - w / 2, np.nan_to_num(paper_mae, nan=0.0), width=w, label="Paper Packet MAE", color="#9FC8F2")
        ax.bar(x_pos + w / 2, np.nan_to_num(our_mae, nan=0.0), width=w, label="Our Packet MAE", color="#2677C9")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=20, ha="right", fontsize=8)
        ax.set_title("Packet MAE: Original Paper vs Experimental", fontsize=10, fontweight="bold", color="#174F82")
        ax.set_ylabel("MAE")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", bbox_inches="tight")
    plt.close(fig)
    img_buf.seek(0)
    return img_buf


def export_report_pdf(
    dataset_info: Dict[str, Any],
    exp_config: Dict[str, Any],
    training_summary: List[Dict[str, Any]],
    comparison_df: pd.DataFrame,
    anomaly_summary: Optional[Dict[str, Any]] = None,
    comparability_warning: str = "",
    y_actual: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    best_model_name: str = "LSTM",
) -> bytes:
    """Build a polished multi-section academic PDF report using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NetTwinTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#174F82"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "NetTwinH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#2677C9"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "NetTwinBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#0F2942"),
    )

    story = []
    story.append(Paragraph("NetTwin AI — Network Digital Twin Research Report", title_style))
    story.append(
        Paragraph(
            f"Replication of Sengendo & Granelli (2026): <i>From Prediction to Protection</i> | "
            f"Generated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    if comparability_warning:
        story.append(Paragraph(f"<b>Methodological Note:</b> {comparability_warning}", body_style))
        story.append(Spacer(1, 6))

    # 1. Dataset Description
    story.append(Paragraph("1. Dataset Description & Target Formulation", h2_style))
    ds_rows = [
        ["Dataset Name", str(dataset_info.get("dataset_name", "N/A"))],
        ["Source", str(dataset_info.get("dataset_source", "N/A"))],
        ["Demonstration Data", "Yes (Synthetic)" if dataset_info.get("is_demonstration_data") else "No (User/Real CSV)"],
        ["Records / Features", f"{dataset_info.get('n_rows', 'N/A')} rows x {dataset_info.get('n_cols', 'N/A')} cols"],
        ["Target Formulation", str(dataset_info.get("formulation_note", "N/A"))],
    ]
    ds_tbl = Table(ds_rows, colWidths=[1.8 * inch, 5.2 * inch])
    ds_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF4FF")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F2942")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E5F7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ds_tbl)

    # 2. Experimental Configuration
    story.append(Paragraph("2. Experimental Configuration", h2_style))
    cfg_rows = [[str(k), str(v)] for k, v in exp_config.items()]
    if cfg_rows:
        cfg_tbl = Table([["Parameter", "Value"]] + cfg_rows, colWidths=[2.3 * inch, 4.7 * inch])
        cfg_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174F82")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E5F7")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(cfg_tbl)

    # 3. Model Training Summary
    if training_summary:
        story.append(Paragraph("3. Trained Models & Runtime Summary", h2_style))
        headers = list(training_summary[0].keys())
        t_rows = [headers] + [[str(item.get(h, "")) for h in headers] for item in training_summary]
        t_tbl = Table(t_rows, repeatRows=1)
        t_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2677C9")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E5F7")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(t_tbl)

    # 4. Forecasting Metrics & Original Paper Comparison
    if not comparison_df.empty:
        story.append(Paragraph("4. Forecasting Metrics & Original Paper Comparison", h2_style))
        cols_keep = [
            "Model",
            "Paper Packet MAE",
            "Our Packet MAE",
            "Paper Byte MAE",
            "Our Byte MAE",
            "Paper Packet RMSE",
            "Our Packet RMSE",
            "Paper Byte RMSE",
            "Our Byte RMSE",
        ]
        sub_df = comparison_df[[c for c in cols_keep if c in comparison_df.columns]]
        cmp_rows = [list(sub_df.columns)] + sub_df.astype(str).values.tolist()
        cmp_tbl = Table(cmp_rows, repeatRows=1)
        cmp_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174F82")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E5F7")),
                    ("PADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(cmp_tbl)

    # 5. Anomaly Detection Summary
    if anomaly_summary:
        story.append(Paragraph("5. Anomaly Detection Evaluation", h2_style))
        anom_rows = [[str(k), str(v)] for k, v in anomaly_summary.items()]
        a_tbl = Table([["Metric", "Value"]] + anom_rows, colWidths=[2.3 * inch, 4.7 * inch])
        a_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2677C9")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E5F7")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(a_tbl)

    # 6. Visual Charts
    chart_buf = _render_chart_png(comparison_df, y_actual=y_actual, y_pred=y_pred, model_label=best_model_name)
    if chart_buf is not None:
        story.append(Paragraph("6. Visual Comparison & Forecasting Trace", h2_style))
        story.append(Image(chart_buf, width=7.0 * inch, height=2.4 * inch))

    # 7. Research Limitations
    story.append(Paragraph("7. Research Integrity & Limitations", h2_style))
    limitations = [
        "Offline datasets are evaluated chronologically; live packet-capture deployment (NWDAF/UPF) is outside offline scope.",
        "Original paper benchmarks (Sengendo & Granelli, 2026) were measured on CESNET-TimeSeries24 (30,836 samples) and IoT-23; results on alternate or demonstration datasets are not directly comparable under identical conditions.",
        "Where protocol-specific TCP/UDP counters are absent, directional proxy ratios (orig/resp) are explicitly noted as an approximation.",
        "All scalers were fitted strictly on chronological training splits to prevent data leakage.",
    ]
    for item in limitations:
        story.append(Paragraph(f"• {item}", body_style))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
