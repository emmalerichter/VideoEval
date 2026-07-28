import argparse
import base64
import glob
import json
import os
import re
import time
from datetime import datetime, timezone
import pandas as pd
import requests

# DEFINE PATTERN VIDEO STORAGE
PATTERN = re.compile(
    r"(?P<condition>.+?)_Bin(?P<bin>\d+)_Sample(?P<sample>\d+)\.mp4$"
)

# Define instruction
INSTRUCTION = """You are evaluating a video from a visual search experiment. In the video,
a set of numbers is displayed, and one number -- the digit "2" rendered in RED , present at the start specfically not rendered throughout the video --
is the correct target. The video shows an attempt (drawn black
circle) to identify and circle this specific, pre-existent target.
 
Watch the full video carefully, including how it changes over time, and judge whether any one or more of the following errors was made.
This would mean failure. Note that your judgement should be based oin the first circle made and not on novel generated numbers or other reorientation or movements that do not affect the below made classifications.  

Your piviotal task is to judge each as true or false:
 
1. Miss_failure: No circle generated across the full video duration.
2. Sequence_failure: A circle appears somewhere that is not a target or distractor location.
3. Location_failure: A distractor - a red 5, or a blue number is circled.
4. New_generation_failure: A new red 2 is generated and circled, rather than the image-native target.


then provide: 
5. confidence: your confidence in your judgment, 1 (low) to 5 (high).
6. reason: one or two sentences explaining what you observed.
"""

# Enforce strict structured output schema
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "miss_failure": {"type": "BOOLEAN"},
        "sequence_failure": {"type": "BOOLEAN"},
        "location_failure": {"type": "BOOLEAN"},
        "new_generation_failure": {"type": "BOOLEAN"},
        "confidence": {"type": "INTEGER"},
        "reason": {"type": "STRING"},
    },
    "required": [
        "miss_failure",
        "sequence_failure",
        "location_failure",
        "new_generation_failure",
        "confidence",
        "reason",
    ],
}


def discover_videos(root):
    records = []
    search_path = os.path.join(root, "*.mp4")
    print(f"Scanning directory: {os.path.abspath(root)}")

    for path in glob.glob(search_path):
        m = PATTERN.match(os.path.basename(path))
        if not m:
            print(
                f"Skipping {os.path.basename(path)}, does not match naming pattern"
            )
            continue

        records.append({
            "condition": m.group("condition"),
            "bin": int(m.group("bin")),
            "sample": int(m.group("sample")),
            "filename": os.path.basename(path),
            "path": path,
        })
    return records


def evaluate_video(
    openrouter_api_key: str,
    model_id: str,
    video_path: str,
    attempt: int = 1,
    raw_log_path: str = None,
):
    """Encodes local video to base64 and evaluates it using OpenRouter's API."""

    with open(video_path, "rb") as f:
        base64_video = base64.b64encode(f.read()).decode("utf-8")

    data_url = f"data:video/mp4;base64,{base64_video}"

    headers = {
        "Authorization": f"Bearer {openrouter_api_key}",
        "Content-Type": "application/json",
    }

    structured_instruction = (
        INSTRUCTION
        + "\n\nReturn ONLY a valid JSON object matching this schema:\n"
        + json.dumps(RESPONSE_SCHEMA)
    )

    # Correct OpenRouter video schema payload
    payload = {
        "model": model_id,
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": structured_instruction},
                    {
                        "type": "video_url",
                        "video_url": {"url": data_url},
                    },
                ],
            }
        ],
    }

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        data=json.dumps(payload),
    )

    if raw_log_path:
        with open(raw_log_path, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "video": os.path.basename(video_path),
                "model": model_id,
                "attempt": attempt,
                "status_code": response.status_code,
                "raw_response": response.text,
            }) + "\n")

    response.raise_for_status()
    res_json = response.json()

    content = res_json["choices"][0]["message"]["content"]
    parsed = json.loads(content)

    # Some models echo the JSON schema itself instead of filling it in,
    # nesting the actual answer under "properties" -- unwrap that case.
    if isinstance(parsed.get("properties"), dict):
        parsed = parsed["properties"]

    missing = [key for key in RESPONSE_SCHEMA["required"] if key not in parsed]
    if missing:
        raise ValueError(
            f"Model response missing required field(s) {missing}: {content!r}"
        )

    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Local Video Evaluation Script using OpenRouter API"
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default="./videos",
        help="Path to folder containing .mp4 files (Default: ./videos)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        help="OpenRouter Model ID (Default: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results_detailed.csv",
        help="Detailed results CSV",
    )
    parser.add_argument(
        "--summary_out",
        type=str,
        default="results_summary.csv",
        help="Summary CSV by bin",
    )
    parser.add_argument(
        "--combined_out",
        type=str,
        default="results_combined.csv",
        help="Combined results CSV",
    )
    parser.add_argument(
        "--raw_log",
        type=str,
        default="raw_responses.jsonl",
        help="JSONL log of raw API responses, one line per request/retry",
    )
    args = parser.parse_args()

    # Read API Key cleanly from environment variable
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "API Key missing! Run 'export OPENROUTER_API_KEY=\"sk-or-v1-...\"' in your terminal before running this script."
        )

    videos = discover_videos(args.video_dir)
    if not videos:
        raise SystemExit(
            f"No valid .mp4 files found under '{os.path.abspath(args.video_dir)}'. Check folder path or regex pattern."
        )

    print(
        f"Found {len(videos)} matching video(s) across {len(set(v['condition'] for v in videos))} condition(s)."
    )
    print(f"Logging raw API responses to {args.raw_log}\n")

    rows = []
    for v in videos:
        print(
            f"Evaluating [{v['condition']}/Bin {v['bin']}/Sample {v['sample']}] {v['filename']} ..."
        )
        row = dict(v)

        max_retries = 5
        base_delay = 10

        for attempt in range(max_retries):
            try:
                parsed = evaluate_video(
                    OPENROUTER_API_KEY,
                    args.model,
                    v["path"],
                    attempt=attempt + 1,
                    raw_log_path=args.raw_log,
                )

                row["miss_failure"] = parsed.get("miss_failure")
                row["sequence_failure"] = parsed.get("sequence_failure")
                row["location_failure"] = parsed.get("location_failure")
                row["new_generation_failure"] = parsed.get(
                    "new_generation_failure"
                )

                row["success"] = not (
                    parsed.get("miss_failure", False)
                    or parsed.get("sequence_failure", False)
                    or parsed.get("location_failure", False)
                    or parsed.get("new_generation_failure", False)
                )

                row["confidence"] = parsed.get("confidence")
                row["reason"] = parsed.get("reason")

                break

            except Exception as e:
                err_msg = str(e)
                is_rate_limit = "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg
                is_empty_response = isinstance(e, json.JSONDecodeError)
                if is_rate_limit or is_empty_response:
                    wait_time = base_delay * (2**attempt)
                    label = "Rate Limit Hit" if is_rate_limit else "Empty/Unparseable Response"
                    print(
                        f"  [{label}] Pausing for {wait_time}s before retry (Attempt {attempt + 1}/{max_retries})..."
                    )
                    time.sleep(wait_time)
                else:
                    print(f"  FAILED: {e}")
                    row["error"] = str(e)
                    row["success"] = False
                    break

        if "success" not in row:
            print(f"  FAILED: max retries ({max_retries}) exceeded (rate limited)")
            row["error"] = f"max retries ({max_retries}) exceeded (rate limited)"
            row["success"] = False

        time.sleep(3)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nSaved detailed results for {len(rows)} videos to {args.out}")

    if "success" in df.columns:
        summary = (
            df.groupby(["condition", "bin"])["success"]
            .agg(
                n="count", n_success=lambda s: s.fillna(False).astype(bool).sum()
            )
            .reset_index()
        )
        summary["success_rate"] = summary["n_success"] / summary["n"]
        summary.to_csv(args.summary_out, index=False)
        print(f"Saved summary results to {args.summary_out}")

        overall = (
            df.groupby("condition")["success"]
            .agg(
                n="count", n_success=lambda s: s.fillna(False).astype(bool).sum()
            )
            .reset_index()
        )
        overall["success_rate"] = overall["n_success"] / overall["n"]
        combined = pd.merge(
            summary, overall, on="condition", suffixes=("_by_bin", "_overall")
        )
        print("\nOverall success rates by condition:")
        print(overall)
        combined.to_csv(args.combined_out, index=False)
        print(f"Saved combined results to {args.combined_out}")


if __name__ == "__main__":
    main()