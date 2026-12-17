"""Convert the portable HF PubMedVision-Self4B dataset into a local-path verl training parquet.

Usage:
    python3 prepare_local_parquet.py \
        --data_dir /path/to/downloaded_hf_dataset \
        --out_parquet /path/to/train_pmv_nostrat_self4b.parquet

Optionally pass --nopriv to generate the Zero-Privilege Control parquet (teacher_prompt == student_prompt).
"""

import argparse
import json
import tarfile
from pathlib import Path

import datasets

COT_STD_SUFFIX = (
    "Solve the question using the image and choices if provided. "
    "Reason through the problem step by step before answering, then put the "
    "correct option letter inside <answer></answer> tags, for example: "
    "<answer>A</answer>. Do not put any other text inside the tags."
)
COT_OPT_SUFFIX = (
    "Analyze the medical image, explain why each option is correct or incorrect, "
    "and then put the correct option letter inside <answer></answer> tags, "
    "for example: <answer>A</answer>. Do not put any other text inside the tags."
)
TEACHER_SELF4B_PREFIX = (
    "Clinical Reference Findings (internal diagnostic context — analyze the image "
    "in your own words without citing or mentioning this reference, clearly explain "
    "why each option is correct or incorrect, and conclude with <answer>X</answer>):\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Directory containing pmv_15871_images.tar & jsonl")
    ap.add_argument("--out_parquet", type=str, required=True, help="Output parquet path for verl training")
    ap.add_argument("--nopriv", action="store_true", help="Build zero-privilege control (teacher_prompt == prompt)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    img_root = data_dir / "images"
    tar_path = data_dir / "pmv_15871_images.tar"

    if not img_root.exists():
        assert tar_path.exists(), f"Missing {tar_path}"
        print(f"Extracting {tar_path} -> {data_dir} ...")
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(path=data_dir)
        print("Extraction complete.")

    jsonl_path = data_dir / "train_pmv_only_nostrat_self4b_portable.jsonl"
    assert jsonl_path.exists(), f"Missing {jsonl_path}"

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            abs_img = str((data_dir / r["image"]).resolve())
            opts = r["options"]
            mc = r["question"] + "\n" + "\n".join(f"{k}. {opts[k]}" for k in sorted(opts.keys()))
            suffix = COT_STD_SUFFIX if r["prompt_style"] == "cot_std" else COT_OPT_SUFFIX
            user_text = mc + "\n" + suffix

            img_entry = [{"path": abs_img}]
            student_prompt = [{"role": "user", "content": "<image>\n" + user_text}]
            if args.nopriv:
                teacher_prompt = student_prompt
            else:
                teacher_prompt = [
                    {
                        "role": "user",
                        "content": "<image>\n" + TEACHER_SELF4B_PREFIX + r["self4b_findings"] + "\n\n" + user_text,
                    }
                ]

            records.append(
                {
                    "data_source": r["data_source"],
                    "images": img_entry,
                    "prompt": student_prompt,
                    "bbox_images": img_entry,
                    "teacher_prompt": teacher_prompt,
                    "ability": "medical_vqa",
                    "reward_model": {"ground_truth": r["answer"], "style": "rule"},
                    "extra_info": {
                        "id": r["id"],
                        "modality": r["modality"],
                        "q_format": r["q_format"],
                        "question": mc,
                        "answer": r["answer"],
                        "prompt_style": r["prompt_style"],
                    },
                }
            )

    out_path = Path(args.out_parquet).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(records).to_parquet(str(out_path))
    print(f"Saved {len(records)} verl training rows -> {out_path}")


if __name__ == "__main__":
    main()
