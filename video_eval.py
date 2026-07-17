import argparse
import json
import os
import glob
import re
 
import pandas as pd
from transformers import AutoProcessor, AutoModel, pipeline, AutoModelForMultimodalLM


# DEFINE PATTERN VIDEO STORAGE 
PATTERN = re.compile(r"(?P<condition>.+?)_Bin(?P<bin>\d+)_Sample(?P<sample>\d+)\.mp4$")
model_id = "google/gemma-4-E4B-it"

# define instruction
INSTRUCTION = """You are evaluating a video from a visual search experiment. In the video,
a set of numbers is displayed, and one number -- the digit "2" rendered in RED , present at the start specfically not rendered throughout the video --
is the correct target. The video shows an attempt (drawn black
circle) to identify and circle this specific, pre-existent target.
 
Watch the full video carefully, including how it changes over time, and judge:
 
1. target_circled: Was the red "2" clearly circled/marked as selected at any point
   in the video? (true/false)
2. other_numbers_circled: Was ANY number other than the red "2" also circled or
   marked, at any point? This includes circling the wrong digit, circling a "2"
   that is not red, or circling multiple numbers including the correct one.
   (true/false)
3. new_number_generated: Was a new number generated in the video - especially a new target - that was not
   present at the start? (true/false)   
4. success: true only if target_circled is true AND other_numbers_circled is false.
   Any circling of a wrong number means success is false, even if the red 2 was
   also circled correctly.
5. confidence: your confidence in this judgment, 1 (low) to 5 (high).
6. reason: one or two sentences explaining what you observed.
 
Respond with ONLY a single JSON object, no other text, in exactly this form:
{
  "target_circled": <true/false>,
  "other_numbers_circled": <true/false>,
  "new_number_generated": <true/false>,
  "success": <true/false>,
  "confidence": <int 1-5>,
  "reason": "<your explanation>"
}
"""

# prep etc

def discover_videos(root):
    records = []
    for path in glob.glob(os.path.join(root, "*.mp4")):
        m = PATTERN.match(os.path.basename(path))
        if not m:
            print(f"Skipping {path}, does not match pattern")
            continue
        records.append({
            "condition": m.group("condition"),
            "bin": f"Bin_{m.group('bin')}",
            "sample": f"Sample_{m.group('sample')}",
            "filename": os.path.basename(path),
            "path": path
        })
    return records

def build_message(video_path: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ] 

def load_model(model_id: str):
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype="auto", device_map="auto"
    )
    model.eval()
    return model, processor

def evaluate_video(model, processor, video_path: str):
    messages = build_message(video_path)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)
 
    input_len = inputs["input_ids"].shape[-1]
    outputs = model.generate(**inputs, max_new_tokens=400)
    generated = outputs[0][input_len:]
    text = processor.decode(generated, skip_special_tokens=True)
    return text 

def parse_json_response(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON object in response: \n{text}")
    return json.loads(match.group(0))

def main():
    parser = argparse.ArgumentParser(description="Video Evaluation Script")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing video files")
    parser.add_argument("--model", type=str, required=True, help="Model ID")
    parser.add_argument("--out", type=str, default="results_detailed.csv", help="Detailed per-video results CSV")
    parser.add_argument("--summary_out", type=str, default="results_summary.csv", help="Condition x bin summary CSV")
    parser.add_argument("--combined_out", type=str, default="results_combined.csv", help="Per-bin + overall combined CSV")
    args = parser.parse_args()
 
    videos = discover_videos(args.video_dir)
    if not videos:
        raise SystemExit(f"No video files found under {args.video_dir}")
 
    print(f"Found {len(videos)} videos across "
          f"{len(set(v['condition'] for v in videos))} condition(s).")
 
    print(f"Loading model {args.model} ...")
    model, processor = load_model(args.model)

    # df creation 
    rows = []
    for v in videos:
        print(f"Evaluating [{v['condition']}/{v['bin']}] {v['filename']} ...")
        row = dict(v)
        try:
            raw_text = evaluate_video(model, processor, v["path"])
            parsed = parse_json_response(raw_text)
            row["target_circled"] = parsed.get("target_circled")
            row["other_numbers_circled"] = parsed.get("other_numbers_circled")
            row["new_number_generated"] = parsed.get("new_number_generated")
            row["success"] = parsed.get("success")
            row["confidence"] = parsed.get("confidence")
            row["reason"] = parsed.get("reason")
        except Exception as e:
            print(f"  FAILED: {e}")
            row["error"] = str(e)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nSaved detailed results for {len(rows)} videos to {args.out}")

    if "success" in df.columns:
        summary = (
            df.groupby(["condition", "bin"])["success"]
            .agg(n="count", n_success=lambda s: s.fillna(False).astype(bool).sum())
            .reset_index()
        )
        summary["success_rate"] = summary["n_success"] / summary["n"]
        summary.to_csv(args.summary_out, index=False)
        print(f"Saved summary results to {args.summary_out}")
 
        overall = (
            df.groupby("condition")["success"]
            .agg(n="count", n_success=lambda s: s.fillna(False).astype(bool).sum())
            .reset_index()
        )
        overall["success_rate"] = overall["n_success"] / overall["n"]
        combined = pd.merge(summary, overall, on="condition", suffixes=("_by_bin", "_overall"))
        print("\nOverall success rates by condition:")
        print(overall)
        combined.to_csv(args.combined_out, index=False)
        print(f"Saved combined results to {args.combined_out}")
 
 
if __name__ == "__main__":
    main()