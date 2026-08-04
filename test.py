working_dir = "/Users/emmal/Desktop/CODE/VideoEval/results/MergeResults/"
merged_file = f"{working_dir}merged_to_model_ER.csv"
import pandas as pd
df = pd.read_csv(merged_file)

print("Row count:", len(df))
print("\nUnmatched (model side NaN) by human condition:")
print(df.assign(unmatched=df["success_model"].isna())
        .groupby("condition")["unmatched"]
        .agg(["sum", "count"]))

print("\nUnique condition values, human vs model:")
print("human :", sorted(df["condition"].dropna().unique()))
print("model :", sorted(df["condition_model"].dropna().unique()))

print("\nDuplicate _merge_key check (would cause row fan-out):")
# rerun load() logic or check filename/video_name normalized dupes directly
print(df["video_name"].str.strip().str.lower().duplicated().sum())


print(df.groupby("condition")["success_model"].count())
print(df.groupby("condition")["success"].count())

# Python equivalent of the R summaries
fulldataAS = df.copy()
fulldataAS["success"] = pd.to_numeric(fulldataAS["success"], errors="coerce")
if "bin_group" not in fulldataAS.columns and "bin" in fulldataAS.columns:
    fulldataAS["bin_group"] = fulldataAS["bin"]

summary_by_condition = (
    fulldataAS.groupby("condition", dropna=False)
    .apply(lambda g: pd.Series({
        "mean_success": g["success"].mean(),
        "n": int(g["success"].count()),
        "se": g["success"].std(ddof=1) / (g["success"].count() ** 0.5) if g["success"].count() > 1 else float("nan"),
        "confidence_interval_upper": g["success"].mean() + 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
        "confidence_interval_lower": g["success"].mean() - 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
    }))
    .reset_index()
)
print("\nSuccess rates by condition:")
print(summary_by_condition.to_string(index=False))

summary_by_bin_group = (
    fulldataAS.groupby("bin_group", dropna=False)
    .apply(lambda g: pd.Series({
        "mean_success": g["success"].mean(),
        "n": int(g["success"].count()),
        "confidence_interval_upper": g["success"].mean() + 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
        "confidence_interval_lower": g["success"].mean() - 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
    }))
    .reset_index()
)
print("\nSuccess rates by bin_group:")
print(summary_by_bin_group.to_string(index=False))

success_per_con_bin = (
    fulldataAS.groupby(["condition", "bin_group"], dropna=False)
    .apply(lambda g: pd.Series({
        "mean_success": g["success"].mean(),
        "n": int(g["success"].count()),
        "se": g["success"].std(ddof=1) / (g["success"].count() ** 0.5) if g["success"].count() > 1 else float("nan"),
        "confidence_interval_upper": g["success"].mean() + 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
        "confidence_interval_lower": g["success"].mean() - 1.96 * (g["success"].std(ddof=1) / (g["success"].count() ** 0.5)) if g["success"].count() > 1 else float("nan"),
    }))
    .reset_index()
)
print("\nSuccess rates by condition and bin_group:")
print(success_per_con_bin.to_string(index=False))