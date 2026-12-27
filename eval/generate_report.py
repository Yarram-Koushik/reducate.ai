"""Generate polished Excel workbook and visual charts from genuine evaluation outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT_DIR = Path("deliverables")
FIG_DIR = OUT_DIR / "figures"


def generate_charts(summary: dict, df_dense: pd.DataFrame, df_hybrid: pd.DataFrame, df_prod: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    comp = summary["comparison"]
    labels = [c["configuration"].replace(" (", "\n(") for c in comp]
    overall = [c["overall_accuracy_pct"] for c in comp]
    easy = [c["easy_accuracy_pct"] for c in comp]
    hard = [c["hard_accuracy_pct"] for c in comp]
    hall = [c["hallucination_rate_pct"] for c in comp]

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=180)
    b1 = ax.bar(x - 1.5 * width, overall, width, label="Overall Accuracy (%)", color="#0F766E")
    b2 = ax.bar(x - 0.5 * width, easy, width, label="Easy Accuracy (%)", color="#2563EB")
    b3 = ax.bar(x + 0.5 * width, hard, width, label="Hard Accuracy (%)", color="#7C3AED")
    b4 = ax.bar(x + 1.5 * width, hall, width, label="Hallucination Rate (%)", color="#DC2626")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)", fontweight="bold")
    ax.set_title("Controlled Ablation on 25 Test Questions (qwen3.5:2b, Local Only)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "ablation_comparison.png")
    plt.close(fig)

    # Latency by category chart
    cats = ["easy", "hard", "unanswerable"]
    dense_lat = [df_dense[df_dense["category"] == c]["latency_s"].mean() for c in cats]
    hybrid_lat = [df_hybrid[df_hybrid["category"] == c]["latency_s"].mean() for c in cats]
    prod_lat = [df_prod[df_prod["category"] == c]["latency_s"].mean() for c in cats]

    x2 = np.arange(len(cats))
    w2 = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=180)
    l1 = ax.bar(x2 - w2, dense_lat, w2, label="Dense-Only", color="#64748B")
    l2 = ax.bar(x2, hybrid_lat, w2, label="Hybrid (RRF)", color="#0F766E")
    l3 = ax.bar(x2 + w2, prod_lat, w2, label="Hybrid + Confidence Gate", color="#0284C7")
    ax.set_xticks(x2)
    ax.set_xticklabels(["Easy (10 Qs)", "Hard (10 Qs)", "Unanswerable (5 Qs)"], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Response Latency (seconds)", fontweight="bold")
    ax.set_title("On-Device Latency by Question Type (Ryzen 5 + GTX 1650)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    for bars in [l1, l2, l3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "latency_by_category.png")
    plt.close(fig)


def build_excel(summary: dict, df_dense: pd.DataFrame, df_hybrid: pd.DataFrame, df_prod: pd.DataFrame) -> None:
    df_comp = pd.DataFrame(summary["comparison"])
    # Identify worst failures in Hybrid (or Production) sorted by correctness then term_recall
    failures = df_hybrid.sort_values(["correct", "term_recall", "retrieval_hit"], ascending=[True, True, True]).head(5)

    xlsx_path = OUT_DIR / "Evaluation_Report.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_comp.to_excel(writer, sheet_name="Before_After_Ablation", index=False)
        df_prod.to_excel(writer, sheet_name="25_Questions_Production", index=False)
        df_hybrid.to_excel(writer, sheet_name="25_Questions_Hybrid", index=False)
        df_dense.to_excel(writer, sheet_name="25_Questions_Dense_Baseline", index=False)
        failures.to_excel(writer, sheet_name="Lowest_Scoring_Cases", index=False)

        header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        pass_fill = PatternFill(start_color="ECFDF5", end_color="ECFDF5", fill_type="solid")
        fail_fill = PatternFill(start_color="FEF2F2", end_color="FEF2F2", fill_type="solid")

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            correct_col = headers.index("correct") + 1 if "correct" in headers else None

            for c_idx in range(1, ws.max_column + 1):
                cell = ws.cell(row=1, column=c_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

            for r_idx in range(2, ws.max_row + 1):
                row_pass = ws.cell(row=r_idx, column=correct_col).value if correct_col else None
                for c_idx in range(1, ws.max_column + 1):
                    cell = ws.cell(row=r_idx, column=c_idx)
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    if row_pass is True:
                        cell.fill = pass_fill
                    elif row_pass is False:
                        cell.fill = fail_fill

            for c_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(c_idx)
                max_len = max(
                    len(str(ws.cell(row=r, column=c_idx).value or ""))
                    for r in range(1, ws.max_row + 1)
                )
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 48)


def main() -> None:
    summary = json.loads((OUT_DIR / "eval_summary.json").read_text(encoding="utf-8"))
    df_dense = pd.read_csv(OUT_DIR / "eval_results_dense.csv")
    df_hybrid = pd.read_csv(OUT_DIR / "eval_results_hybrid.csv")
    df_prod = pd.read_csv(OUT_DIR / "eval_results_production.csv")
    generate_charts(summary, df_dense, df_hybrid, df_prod)
    build_excel(summary, df_dense, df_hybrid, df_prod)
    print("Generated Evaluation_Report.xlsx and figures.")


if __name__ == "__main__":
    main()
