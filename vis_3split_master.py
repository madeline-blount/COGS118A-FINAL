"""
compare_splits_viz.py (UPDATED: pooled across splits)

What you asked for:
- Keep producing:
    master_table__split-20-80.csv/.png
    master_table__split-50-50.csv/.png
    master_table__split-80-20.csv/.png
- Add a final "pooled across splits" master table that averages each metric across the 3 split tables.
  Concretely: for each (Dataset, Model, Metric):
      pooled_mean = (mean_20 + mean_50 + mean_80) / 3
      pooled_sd   = std([mean_20, mean_50, mean_80])   # optional context (variation across splits)
  Cell format remains: "0.776 ± 0.008"
  but NOTE: the ± in the pooled table is SD *across split means*, not CV-fold SD.
- Bold the best value for EVERY metric within each Dataset (as before)

This version computes the pooled table directly from the per-split master CSVs it generated.
That matches your mental model: “take the value from each split table and average it”.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Config
# -----------------------------
METRICS = ["AUC", "ACCURACY", "PRECISION", "RECALL", "F1"]
SPLIT_ORDER = ["20/80", "50/50", "80/20"]
MODEL_ORDER = ["RF", "XGB", "ANN"]

# Your dataset result csvs (raw trial-level outputs)
RESULT_FILES = {
    "CDC": "cdc_3splits_results.csv",
    "WESAD": "wesad_results_3splits.csv",
    "Cardiopulmonary": "mixed_3split_results.csv",
}

OUTDIR = Path("comparison_outputs")
OUTDIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Utils for parsing/formatting table cells
# -----------------------------
def fmt_mean_std(mu, sd):
    if pd.isna(sd):
        return f"{mu:.3f}"
    return f"{mu:.3f} ± {sd:.3f}"

def parse_mean_from_cell(x):
    """
    Parse the mean from a cell like "0.776 ± 0.008" or "0.776".
    Returns float or np.nan.
    """
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    if s == "":
        return np.nan
    if "±" in s:
        s = s.split("±")[0].strip()
    try:
        return float(s)
    except Exception:
        return np.nan


# -----------------------------
# Summarize raw trial-level df -> per-split mean±sd table
# -----------------------------
def summarize_by_split(df: pd.DataFrame, metric_lower: str) -> pd.DataFrame:
    """
    Returns tidy:
      split_name | model | mean | std | n
    across trials for each (split_name, model)
    """
    needed = {"split_name", "model", metric_lower}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return (
        df.groupby(["split_name", "model"], as_index=False)[metric_lower]
          .agg(mean="mean", std="std", n="count")
    )


def build_master_table_for_split(dfs_by_dataset: dict, split_name: str) -> pd.DataFrame:
    """
    Builds one master table (for one split):
      Dataset | Model | AUC (mean ± sd) | ACCURACY (mean ± sd) | ...
    """
    rows = []
    for dataset, df in dfs_by_dataset.items():
        df = df.copy()
        df["split_name"] = df["split_name"].astype(str)
        df["model"] = df["model"].astype(str)

        merged = None
        for m in METRICS:
            m_lower = m.lower()
            if m_lower not in df.columns:
                continue

            s = summarize_by_split(df, m_lower)
            s = s[s["split_name"] == split_name].copy()
            s[f"{m} (mean ± sd)"] = s.apply(lambda r: fmt_mean_std(r["mean"], r["std"]), axis=1)
            s = s[["model", f"{m} (mean ± sd)"]]

            merged = s if merged is None else merged.merge(s, on="model", how="outer")

        if merged is None or merged.empty:
            continue

        merged.insert(0, "Dataset", dataset)
        merged["model"] = pd.Categorical(merged["model"], categories=MODEL_ORDER, ordered=True)
        merged = merged.sort_values("model").rename(columns={"model": "Model"})
        rows.append(merged)

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows, ignore_index=True)
    metric_cols = [c for c in out.columns if c not in ["Dataset", "Model"]]
    return out[["Dataset", "Model"] + metric_cols]


# -----------------------------
# Save table image with bold best per metric (within each Dataset)
# -----------------------------
def save_table_image_with_bold_bests(df, filename, dpi=300):
    if df.empty:
        raise ValueError("Table is empty; nothing to save.")
    if "Dataset" not in df.columns or "Model" not in df.columns:
        raise ValueError("Expected 'Dataset' and 'Model' columns.")

    metric_cols = [c for c in df.columns if c not in ["Dataset", "Model"]]
    if not metric_cols:
        raise ValueError("No metric columns found to highlight.")

    fig_w = max(10, 1.25 * len(df.columns))
    fig_h = max(4, 0.35 * (len(df) + 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(4.5)
    table.scale(1, 1)

    # header styling
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F2F2F2")

    col_index = {name: i for i, name in enumerate(df.columns)}

    for dataset in df["Dataset"].unique():
        ds_rows = df.index[df["Dataset"] == dataset].tolist()
        if not ds_rows:
            continue

        for mc in metric_cols:
            vals = np.array([parse_mean_from_cell(df.loc[r, mc]) for r in ds_rows], dtype=float)
            if np.all(~np.isfinite(vals)):
                continue
            best_r = ds_rows[int(np.nanargmax(vals))]
            table[(best_r + 1, col_index[mc])].set_text_props(weight="bold")

    plt.savefig(filename, bbox_inches="tight", dpi=dpi)
    plt.close()


# -----------------------------
# NEW: Pool/average across split master tables
# -----------------------------
def build_pooled_master_from_split_tables(split_tables: dict) -> pd.DataFrame:
    """
    split_tables: dict like {"20/80": df20, "50/50": df50, "80/20": df80}
    Each df has columns like:
      Dataset, Model, AUC (mean ± sd), ACCURACY (mean ± sd), ...

    Returns pooled table:
      Dataset, Model, AUC (pooled mean ± sd), ACCURACY (pooled mean ± sd), ...

    Where pooled mean is average of the three split means.
    And pooled sd is std dev of those three split means (optional context).
    """
    # Use the first table to determine metric columns
    any_df = next(iter(split_tables.values()))
    base_cols = ["Dataset", "Model"]
    metric_cols = [c for c in any_df.columns if c not in base_cols]

    # Build a long frame: Dataset, Model, split, metric_col, mean_value
    long_rows = []
    for split_name, sdf in split_tables.items():
        sdf = sdf.copy()
        for mc in metric_cols:
            tmp = sdf[["Dataset", "Model", mc]].copy()
            tmp["split_name"] = split_name
            tmp["metric_col"] = mc
            tmp["mean_value"] = tmp[mc].apply(parse_mean_from_cell)
            long_rows.append(tmp[["Dataset", "Model", "split_name", "metric_col", "mean_value"]])

    long_df = pd.concat(long_rows, ignore_index=True)

    # Aggregate across splits: average the split means and compute sd across split means
    pooled = (
        long_df.groupby(["Dataset", "Model", "metric_col"], as_index=False)["mean_value"]
               .agg(pooled_mean="mean", pooled_sd="std", n_splits="count")
    )

    # Pivot back wide, formatting cells
    out_parts = []
    for mc in metric_cols:
        sub = pooled[pooled["metric_col"] == mc].copy()
        # rename column from "...(mean ± sd)" to "...(pooled mean ± sd)"
        pooled_col = mc.replace("(mean ± sd)", "(pooled mean ± sd)")
        sub[pooled_col] = sub.apply(lambda r: fmt_mean_std(r["pooled_mean"], r["pooled_sd"]), axis=1)
        out_parts.append(sub[["Dataset", "Model", pooled_col]])

    # Merge all metric columns
    out = out_parts[0]
    for part in out_parts[1:]:
        out = out.merge(part, on=["Dataset", "Model"], how="outer")

    # stable ordering
    out["Model"] = pd.Categorical(out["Model"], categories=MODEL_ORDER, ordered=True)
    out = out.sort_values(["Dataset", "Model"]).reset_index(drop=True)

    return out


# -----------------------------
# Main
# -----------------------------
def main():
    # Load all raw results
    dfs_by_dataset = {}
    for dataset_name, path in RESULT_FILES.items():
        if not os.path.exists(path):
            print(f"[WARN] Missing file: {path} (skipping {dataset_name})")
            continue

        df = pd.read_csv(path)

        # If split_name missing but split_pool_frac exists, create split_name
        if "split_name" not in df.columns and "split_pool_frac" in df.columns:
            def frac_to_name(fr):
                a = int(round(float(fr) * 100))
                b = 100 - a
                return f"{a}/{b}"
            df["split_name"] = df["split_pool_frac"].apply(frac_to_name)

        dfs_by_dataset[dataset_name] = df

    if not dfs_by_dataset:
        print("[ERROR] No datasets loaded. Check RESULT_FILES paths.")
        return

    tables_dir = OUTDIR / "master_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build and save per-split master tables
    split_master_tables = {}
    for split_name in SPLIT_ORDER:
        master = build_master_table_for_split(dfs_by_dataset, split_name)
        if master.empty:
            print(f"[WARN] No rows for split {split_name}. Skipping.")
            continue

        split_master_tables[split_name] = master

        csv_path = tables_dir / f"master_table__split-{split_name.replace('/','-')}.csv"
        png_path = tables_dir / f"master_table__split-{split_name.replace('/','-')}.png"
        master.to_csv(csv_path, index=False)
        save_table_image_with_bold_bests(master, png_path, dpi=300)

        print(f"[OK] Saved per-split master table: {csv_path}")

    # 2) NEW: pooled across splits master table (average of split means)
    if len(split_master_tables) == 3:
        pooled = build_pooled_master_from_split_tables(split_master_tables)

        pooled_csv = tables_dir / "master_table__pooled-across-splits.csv"
        pooled_png = tables_dir / "master_table__pooled-across-splits.png"
        pooled.to_csv(pooled_csv, index=False)
        save_table_image_with_bold_bests(pooled, pooled_png, dpi=300)

        print("\n[OK] Saved pooled-across-splits master table:")
        print(f" - {pooled_csv}")
        print(f" - {pooled_png}")

        # 3) OPTIONAL: if you specifically want a quick “average accuracy only” table:
        acc_cols = [c for c in pooled.columns if c.startswith("ACCURACY")]
        if acc_cols:
            acc_only = pooled[["Dataset", "Model"] + acc_cols].copy()
            acc_only_csv = tables_dir / "master_table__pooled-accuracy-only.csv"
            acc_only_png = tables_dir / "master_table__pooled-accuracy-only.png"
            acc_only.to_csv(acc_only_csv, index=False)
            save_table_image_with_bold_bests(acc_only, acc_only_png, dpi=300)
            print("\n[OK] Also saved pooled accuracy-only table:")
            print(f" - {acc_only_csv}")
            print(f" - {acc_only_png}")
    else:
        print("[WARN] Not all 3 split tables were generated, so pooled table was skipped.")

    print(f"\nAll outputs saved under: {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()

