"""
Analysis utilities: statistical significance tests, learning curves, confusion
matrices, and exported LaTeX-ready tables.

Usage:
    python code/analyze.py --results-dir results/ --out-dir figures/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from statsmodels.stats.contingency_tables import mcnemar


# -----------------------------------------------------------------------------
def mcnemar_test(preds_a, preds_b, truths):
    """
    McNemar's test comparing model A and model B on the same examples.
    Returns (statistic, p-value).
    """
    preds_a = np.asarray(preds_a); preds_b = np.asarray(preds_b); truths = np.asarray(truths)
    correct_a = preds_a == truths
    correct_b = preds_b == truths

    # Contingency table
    #           B correct   B wrong
    # A correct     n00        n01
    # A wrong       n10        n11
    n00 = int(((correct_a) & (correct_b)).sum())
    n01 = int(((correct_a) & (~correct_b)).sum())
    n10 = int(((~correct_a) & (correct_b)).sum())
    n11 = int(((~correct_a) & (~correct_b)).sum())

    table = [[n00, n01], [n10, n11]]
    # Use exact binomial when disagreements are few, otherwise chi-square
    result = mcnemar(table, exact=(n01 + n10) < 25, correction=True)
    return result.statistic, result.pvalue, table


# -----------------------------------------------------------------------------
def plot_learning_curves(history_files, labels, out_path):
    """Overlay validation accuracy curves for multiple runs."""
    plt.figure(figsize=(8, 5))
    for f, lab in zip(history_files, labels):
        with open(f) as fh:
            data = json.load(fh)
        hist = data["history"]
        epochs = [h["epoch"] for h in hist]
        acc = [h.get("val_accuracy", h.get("val_acc", 0)) for h in hist]
        plt.plot(epochs, acc, marker="o", label=lab)
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("Learning curves")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved learning curves to {out_path}")


# -----------------------------------------------------------------------------
def plot_confusion_matrix(preds_file, out_path, title="Confusion matrix"):
    with open(preds_file) as f:
        d = json.load(f)
    preds = d["predictions"]; truths = d["truths"]
    cm = confusion_matrix(truths, preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved confusion matrix to {out_path}")


# -----------------------------------------------------------------------------
def generate_latex_main_results(results_dir: Path, out_file: Path):
    """
    Scan results_dir for subdirectories containing results.json, and build a
    LaTeX tabular body for the main results table.
    """
    rows = []
    for sub in sorted(results_dir.iterdir()):
        if not sub.is_dir():
            continue
        res_file = sub / "results.json"
        if not res_file.exists():
            continue
        with open(res_file) as f:
            res = json.load(f)
        name = res.get("model", sub.name).split("/")[-1]
        tm = res["test_metrics"]
        rows.append((name, tm.get("accuracy", 0), tm.get("macro_f1", 0)))

    with open(out_file, "w") as f:
        f.write("% Auto-generated main results (paste into main.tex)\n")
        f.write("\\begin{tabular}{lcc}\n\\toprule\n")
        f.write("Model & Accuracy & Macro-F1 \\\\\n\\midrule\n")
        for name, acc, f1 in rows:
            f.write(f"{name} & {acc:.4f} & {f1:.4f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"  saved LaTeX table to {out_file}")


# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results",
                        help="Root directory containing one subdir per model run.")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--main-run", default="gacn_main",
                        help="Name of the AraBERT-GACN run (subdir of results-dir)")
    parser.add_argument("--baseline-runs", nargs="*", default=[],
                        help="Baseline subdirectory names for significance tests")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Main results table
    generate_latex_main_results(results_dir, out_dir / "main_results_table.tex")

    # 2) Learning curves (requires at least one history)
    runs = [d for d in results_dir.iterdir()
            if d.is_dir() and (d / "results.json").exists()]
    if runs:
        history_files = [r / "results.json" for r in runs]
        labels = [r.name for r in runs]
        plot_learning_curves(history_files, labels, out_dir / "learning_curves.png")

    # 3) Confusion matrix for the main model
    main_preds = results_dir / args.main_run / "test_predictions.json"
    if main_preds.exists():
        plot_confusion_matrix(main_preds, out_dir / "confusion_matrix.png",
                              title="AraBERT-GACN: confusion matrix on test set")

    # 4) McNemar significance tests
    if main_preds.exists():
        with open(main_preds) as f:
            main = json.load(f)
        print("\n=== McNemar significance tests (AraBERT-GACN vs baselines) ===")
        sig_lines = []
        for b in args.baseline_runs:
            bp = results_dir / b / "test_predictions.json"
            if not bp.exists():
                print(f"  [skip] {b}: predictions not found")
                continue
            with open(bp) as f:
                base = json.load(f)
            if base["truths"] != main["truths"]:
                print(f"  [warn] {b}: truth labels differ, cannot compare directly")
                continue
            stat, pval, table = mcnemar_test(main["predictions"], base["predictions"], main["truths"])
            print(f"  vs {b}: stat={stat:.3f}  p={pval:.2e}  table={table}")
            sig_lines.append(f"{b},{stat:.3f},{pval:.2e}")
        if sig_lines:
            with open(out_dir / "significance_tests.csv", "w") as f:
                f.write("baseline,statistic,pvalue\n" + "\n".join(sig_lines))
            print(f"  saved significance results to {out_dir/'significance_tests.csv'}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
