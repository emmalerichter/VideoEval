import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

working_dir = "/Users/emmal/Desktop/CODE/VideoEval/results/MergeResults/"

#config

merged_file = f"{working_dir}merged_to_model.csv"

model_success_col = "success_model"

condition_col = "condition"

human_success_col = "success"


def report_agreement(df: pd.DataFrame, model_col: str, condition_col: str):
    d = df.dropna(subset=[model_col, human_success_col]).copy()
    d[model_col] = pd.to_numeric(d[model_col], errors="coerce")
    d[human_success_col] = pd.to_numeric(d[human_success_col], errors="coerce")
    d = d.dropna(subset=[model_col, human_success_col]).copy()

    y_human = d[human_success_col].astype(int)
    y_model = d[model_col].astype(int)

    agree = (y_human == y_model).mean()
    kappa = cohen_kappa_score(y_human, y_model)
    cm = confusion_matrix(y_human, y_model, labels=[0, 1])

    print(f"\nmodel vs human agreement (n={len(d)})")
    print(f"  percent agreement : {agree:.3f}")
    print(f"  Cohen's kappa     : {kappa:.3f}")
    print(f"  confusion matrix (rows=human 0/1, cols=model 0/1):\n{cm}")

    print("  success rate by condition:")
    summary = (
        d.groupby(condition_col, dropna=False)[[human_success_col, model_col]]
        .mean()
        .rename(columns={human_success_col: "human", model_col: "model"})
        .reset_index()
    )
    print(summary.to_string(index=False))


def main():
    df = pd.read_csv(merged_file)
    report_agreement(df, model_col=model_success_col, condition_col=condition_col)


if __name__ == "__main__":
    main()