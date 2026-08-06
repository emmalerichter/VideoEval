import pandas as pd
import numpy as np 
from sklearn.metrics import cohen_kappa_score, confusion_matrix

working_dir = "/Users/emmal/Desktop/CODE/VideoEval/results/MergeResults/"

#config

merged_file = f"{working_dir}merged_to_model_nemotron.csv"

model_success_col = "success_model"

condition_col = "condition"

human_success_col = "success"

bin_group_col = "bin_group"   

id_cols = ["video_id"]

def summarise_success(df: pd.DataFrame, group_cols, success_col: str = "success"):
    """
    uses sample standard deviation (n-1 denominator)
    """
    def agg_func(x):
        n = len(x)
        mean_success = x.mean()
        sd = x.std(ddof=1)
        se = sd / np.sqrt(n)
        ci_upper = mean_success + 1.96 * se
        ci_lower = mean_success - 1.96 * se
        return pd.Series({
            "mean_success": mean_success,
            "se": se,
            "n": n,
            "confidence_interval_upper": ci_upper,
            "confidence_interval_lower": ci_lower,
        })
 
    result = (
        df.groupby(group_cols, dropna=False)[success_col]
        .apply(agg_func)
        .unstack()
        .reset_index()
    )
    return result


def report_agreement(df: pd.DataFrame, model_col: str, condition_col: str,
                      human_col: str = human_success_col):
    d = df.dropna(subset=[model_col, human_col]).copy()
    d[model_col] = pd.to_numeric(d[model_col], errors="coerce")
    d[human_col] = pd.to_numeric(d[human_col], errors="coerce")
    d = d.dropna(subset=[model_col, human_col]).copy()
 
    y_human = d[human_col].astype(int)
    y_model = d[model_col].astype(int)
 
    agree = (y_human == y_model).mean()
    kappa = cohen_kappa_score(y_human, y_model)
    cm = confusion_matrix(y_human, y_model, labels=[0, 1])
 
    print(f"\n=== Model vs human agreement (n={len(d)}) ===")
    print(f"  percent agreement : {agree:.3f}")
    print(f"  Cohen's kappa     : {kappa:.3f}")
    print(f"  confusion matrix (rows=human 0/1, cols=model 0/1):\n{cm}")
 
    print("\n  success rate by condition:")
    summary = (
        d.groupby(condition_col, dropna=False)[[human_col, model_col]]
        .mean()
        .rename(columns={human_col: "human", model_col: "model"})
        .reset_index()
    )
    print(summary.to_string(index=False))
 
    return d

def report_disagreements(df: pd.DataFrame, model_col: str, human_col: str,
                          condition_col: str = None, bin_group_col: str = None,
                          id_cols: list = None):

    d = df.dropna(subset=[model_col, human_col]).copy()
    d[model_col] = pd.to_numeric(d[model_col], errors="coerce")
    d[human_col] = pd.to_numeric(d[human_col], errors="coerce")
    d = d.dropna(subset=[model_col, human_col]).copy()
    d[model_col] = d[model_col].astype(int)
    d[human_col] = d[human_col].astype(int)
 
    d["disagree"] = d[model_col] != d[human_col]
 
    # Error type from the human's (ground truth) perspective:
    #   model_false_positive = model says success(1), human says failure(0)
    #   model_false_negative = model says failure(0), human says success(1)
    d["error_type"] = "agree"
    d.loc[(d["disagree"]) & (d[model_col] == 1) & (d[human_col] == 0), "error_type"] = "model_false_positive"
    d.loc[(d["disagree"]) & (d[model_col] == 0) & (d[human_col] == 1), "error_type"] = "model_false_negative"
 
    n_total = len(d)
    n_disagree = int(d["disagree"].sum())
    pct_disagree = n_disagree / n_total if n_total else float("nan")
 
    print(f"\n=== Disagreement summary (n={n_total}) ===")
    print(f"  total disagreements : {n_disagree} ({pct_disagree:.1%})")
    print("  breakdown by error type:")
    print(d["error_type"].value_counts().to_string())
 
    # Disagreement rate by condition
    if condition_col and condition_col in d.columns:
        print(f"\n  disagreement rate by {condition_col}:")
        by_cond = (
            d.groupby(condition_col, dropna=False)["disagree"]
            .agg(n_disagree="sum", n_total="count")
            .assign(pct_disagree=lambda x: x["n_disagree"] / x["n_total"])
            .reset_index()
        )
        print(by_cond.to_string(index=False))
 
        print(f"\n  error type breakdown by {condition_col}:")
        error_by_cond = (
            d.groupby([condition_col, "error_type"], dropna=False)
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        print(error_by_cond.to_string(index=False))
 
    # Disagreement rate by bin_group
    if bin_group_col and bin_group_col in d.columns:
        print(f"\n  disagreement rate by {bin_group_col}:")
        by_bin = (
            d.groupby(bin_group_col, dropna=False)["disagree"]
            .agg(n_disagree="sum", n_total="count")
            .assign(pct_disagree=lambda x: x["n_disagree"] / x["n_total"])
            .reset_index()
        )
        print(by_bin.to_string(index=False))
 
    # Disagreement rate by condition x bin_group
    if condition_col and bin_group_col and condition_col in d.columns and bin_group_col in d.columns:
        print(f"\n  disagreement rate by {condition_col} x {bin_group_col}:")
        by_cond_bin = (
            d.groupby([condition_col, bin_group_col], dropna=False)["disagree"]
            .agg(n_disagree="sum", n_total="count")
            .assign(pct_disagree=lambda x: x["n_disagree"] / x["n_total"])
            .reset_index()
        )
        print(by_cond_bin.to_string(index=False))
 
    # Show the actual disagreement rows for inspection
    disagreement_rows = d[d["disagree"]].copy()
    display_cols = (id_cols or []) + [c for c in [condition_col, bin_group_col] if c] \
        + [human_col, model_col, "error_type"]
    display_cols = [c for c in display_cols if c in disagreement_rows.columns]
 
    print(f"\n  sample of disagreement rows (showing up to 20 of {len(disagreement_rows)}):")
    print(disagreement_rows[display_cols].head(20).to_string(index=False))
 
    return disagreement_rows

def main():
    df = pd.read_csv(merged_file)
    print("\n=== Summary by condition ===")
    print(summarise_success(df, condition_col, success_col=human_success_col))
 
    print("\n=== Summary by bin_group ===")
    print(summarise_success(df, bin_group_col, success_col=human_success_col).drop(columns=["se"]))
 
    print("\n=== Summary by condition x bin_group ===")
    success_per_con_bin = summarise_success(df, [condition_col, bin_group_col], success_col=human_success_col)
    print(success_per_con_bin)
 
    report_agreement(df, model_col=model_success_col, condition_col=condition_col)
 
    disagreements = report_disagreements(
        df,
        model_col=model_success_col,
        human_col=human_success_col,
        condition_col=condition_col,
        bin_group_col=bin_group_col,
        id_cols=id_cols,
    )
 
    # Export disagreements if needed later
    disagreements.to_csv(f"{working_dir}disagreements_nemotron.csv", index=False)
 
 
if __name__ == "__main__":
    main()
 