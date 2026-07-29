import pandas as pd 
import re

working_dir = "/Users/emmal/Desktop/CODE/VideoEval/results/MergeResults/"

Human_File = f"{working_dir}MarkerMerged2.csv"
base_col = "video_name"
how = "left"
output_file = f"{working_dir}merged_to_model.csv"

VARIABLE_FILES = [
    {"path": f"{working_dir}results_detailed.csv", "key": "filename", "suffix": "model"},
    {"path": f"{working_dir}results_detailed_retry.csv", "key": "filename", "suffix": "model_retry"},
]

TRUTHY = {"true", "1", "yes", "y", "success"}
FALSY = {"false", "0", "no", "n", "failure"}

def load(path: str, key: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed: \d+$")]  # drop stray index cols
 
    # normalise the merge key so "Foo.mp4" == " foo " == "foo"
    df["_merge_key"] = df[key].astype(str).str.strip().str.lower().str.replace(
        r"\.(mp4|mov|avi|mkv)$", "", regex=True
    )
 
    # normalise True/False-style columns to 0/1, matching e.g. success = 1
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
        elif df[col].dtype == object:
            vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique())
            if vals and vals <= (TRUTHY | FALSY):
                df[col] = df[col].astype(str).str.strip().str.lower().map(
                    lambda v: 1 if v in TRUTHY else (0 if v in FALSY else pd.NA)
                )
    return df

def main():
    merged = load(Human_File, base_col)
    print(f"Base file: {Human_File} ({len(merged)} rows, {merged.shape[1]} cols)")
 
    for spec in VARIABLE_FILES:
        df = load(spec["path"], spec["key"])
 
        # avoid duplicate column names: suffix anything that already exists
        clashes = (set(df.columns) & set(merged.columns)) - {"_merge_key"}
        df = df.rename(columns={c: f"{c}_{spec['suffix']}" for c in clashes})
 
        matched = df["_merge_key"].isin(merged["_merge_key"]).sum()
        print(f"Merging: {spec['path']} ({len(df)} rows) -> {matched}/{len(df)} matched")
 
        merged = merged.merge(df, on="_merge_key", how=how)
 
    merged = merged.drop(columns=["_merge_key"])
    merged.to_csv(output_file, index=False)
    print(f"\nSaved: {output_file} ({merged.shape[0]} rows, {merged.shape[1]} cols)")
 
if __name__ == "__main__":
    main()
 