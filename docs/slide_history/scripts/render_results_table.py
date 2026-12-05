"""Render the saved old-versus-corrected evaluation as a slide-ready PNG."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=PROJECT / "results/house_grounded_eval/2026-10-30/comparison.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT / "docs/slide_history/media/2026-11-08/corrected_model_results.png",
    )
    args = parser.parse_args()
    results = json.loads(args.input.read_text())
    if not results.get("complete"):
        raise ValueError("The evaluation comparison is incomplete")

    rows = []
    for label, key in [("Previous 20k", "old_20k"), ("Corrected 20k", "corrected_20k")]:
        result = results[key]
        count = result["episodes"]
        rows.append([
            label,
            f'{result["opened"]}/{count} ({100 * result["opening_rate"]:.1f}%)',
            f'{result["grasp_by_first_success"]}/{count} '
            f'({100 * result["grasp_by_first_success_rate"]:.1f}%)',
        ])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(12.8, 2.5), facecolor="white")
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Model", "Doors opened", "Grasp threshold by\nfirst opening success"],
        colWidths=[0.27, 0.25, 0.48],
        cellLoc="center", bbox=[0.01, 0.03, 0.98, 0.94],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(17)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.8)
        cell.PAD = 0.06
        if row == 0:
            cell.set_facecolor("#18344e")
            cell.set_text_props(color="white", fontsize=15, weight="semibold")
        else:
            cell.set_facecolor("#edf4fa" if row == 2 else "white")
            cell.set_text_props(color="#18344e")
        if col == 0:
            cell.get_text().set_ha("left")

    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
