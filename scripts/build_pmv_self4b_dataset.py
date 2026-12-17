"""Build extra Pure PubMedVision-Only ablation parquets for Node 2 (112759):

  1. exp/train_pmv_only_strat_nopriv.parquet   : Exact same 6,144 stratified PMV rows,
                                                 teacher_prompt == student_prompt (Zero-Privilege Control!)
  2. exp/train_pmv_only_nostrat_self4b.parquet : ALL 15,871 verified PMV items (NO difficulty stratification!)
                                                 with 4B self-summarized 2-sentence visual findings (ZERO 27B!)

Supports 4-way shard generation (--gen_shard <0..3> --num_shards 4) for fast ~3 min 4B summarization
of the remaining ~9,727 PMV items not yet in self4b_privileged_findings_*.jsonl.
"""

import argparse
import json
import random
import re
from pathlib import Path

import datasets

WORKSPACE = Path("/data/projects/11620001/zhongqihuang/project/whu_jinzhao")
EXP_DIR = WORKSPACE / "exp"
MODEL_PATH = "/data/projects/11620001/huggingface/models/Qwen3-VL-4B-Instruct"
PMV_CAP_JSON = WORKSPACE / "data/pubmedvision/PubMedVision_Original_Caption.json"
SHARD_DIR = EXP_DIR / "self4b_pmv_all_shards"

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


def load_all_pmv():
    pmv_rows, seen = [], set()
    for p in [EXP_DIR / "med_opsd_v3_verified_pool.jsonl", EXP_DIR / "v4_delta_verified.jsonl"]:
        for line in open(p):
            r = json.loads(line)
            if r["source"].startswith("VGMED") or r.get("crop_image"):
                continue
            if r["id"] not in seen:
                seen.add(r["id"])
                pmv_rows.append(r)
    return pmv_rows


def load_cap_map(pmv_rows):
    needed = {"images/" + Path(r["student_image"]).name for r in pmv_rows}
    cap_map = {}
    with open(PMV_CAP_JSON) as f:
        for item in json.load(f):
            imgs = item.get("image", [])
            if isinstance(imgs, str):
                imgs = [imgs]
            for im in imgs:
                if im in needed and im not in cap_map:
                    cap_map[im] = item.get("Original_Caption", "").strip()
    return cap_map


def load_existing_s4():
    s4 = {}
    for fn in [
        EXP_DIR / "self4b_privileged_findings_v5.jsonl",
        EXP_DIR / "self4b_privileged_findings_pmv_extra.jsonl",
    ]:
        if fn.exists():
            for line in open(fn):
                rec = json.loads(line)
                s4[rec["id"]] = rec["self4b_findings"]
    if SHARD_DIR.exists():
        for fn in sorted(SHARD_DIR.glob("shard_*.jsonl")):
            for line in open(fn):
                rec = json.loads(line)
                s4[rec["id"]] = rec["self4b_findings"]
    return s4


def run_gen_shard(shard_id: int, num_shards: int):
    from PIL import Image
    from vllm import LLM, SamplingParams

    pmv_rows = load_all_pmv()
    cap_map = load_cap_map(pmv_rows)
    s4 = load_existing_s4()
    missing = [r for r in pmv_rows if r["id"] not in s4 and len(cap_map.get("images/" + Path(r["student_image"]).name, "")) >= 20]
    todo = [r for i, r in enumerate(missing) if i % num_shards == shard_id]
    print(f"[Shard {shard_id}/{num_shards}] missing_total={len(missing)}, shard_todo={len(todo)}", flush=True)
    if not todo:
        return

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHARD_DIR / f"shard_{shard_id}.jsonl"

    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=1,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.85,
        limit_mm_per_prompt={"image": 1},
    )
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=160)

    def load_img(p):
        img = Image.open(p).convert("RGB")
        w, h = img.size
        if max(w, h) > 1024:
            sc = 1024 / max(w, h)
            img = img.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.BICUBIC)
        return img

    BS = 256
    with open(out_path, "a") as out_f:
        for start in range(0, len(todo), BS):
            batch = todo[start : start + BS]
            reqs = []
            for r in batch:
                rel = "images/" + Path(r["student_image"]).name
                raw_cap = cap_map.get(rel, "")
                ans_text = r["options"].get(r["answer"], r.get("answer_text", ""))
                user_msg = (
                    "You are looking at a medical image together with its original peer-reviewed "
                    "figure caption from the clinical publication.\n"
                    f"Original figure caption: {raw_cap[:1200]}\n"
                    f"Clinical question: {r['question']}\n"
                    f"Confirmed clinical answer: {ans_text}\n\n"
                    "Summarize the key visual findings from the image and caption into exactly 2 concise, "
                    "objective clinical sentences (30-55 words total) relevant to this question. "
                    "Do NOT mention option letters (A/B/C/D), do NOT say 'caption' or 'answer', "
                    "and output ONLY the 2 clinical sentences."
                )
                prompt_str = tok.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_msg}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                reqs.append({"prompt": prompt_str, "multi_modal_data": {"image": [load_img(r["student_image"])]}})
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for r, out in zip(batch, outs):
                txt = re.sub(r"<think>.*?</think>", "", out.outputs[0].text, flags=re.DOTALL | re.IGNORECASE)
                txt = re.sub(r"\s+", " ", txt).strip()
                words = txt.split()
                if len(words) > 70:
                    txt = " ".join(words[:70]).rstrip(",;:") + "."
                if len(txt) < 15:
                    rel = "images/" + Path(r["student_image"]).name
                    txt = " ".join(cap_map.get(rel, "").split()[:65])
                out_f.write(json.dumps({"id": r["id"], "self4b_findings": txt}, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"[Shard {shard_id}] {min(start + BS, len(todo))}/{len(todo)} done", flush=True)


def build_parquets():
    # 1. Zero-Privilege Control: exact same 6,144 rows as train_pmv_only_strat_self4b.parquet, teacher_prompt == prompt
    out_np = EXP_DIR / "train_pmv_only_strat_nopriv.parquet"
    if not out_np.exists():
        ds = datasets.load_dataset("parquet", data_files=str(EXP_DIR / "train_pmv_only_strat_self4b.parquet"), split="train")
        recs = []
        for i in range(len(ds)):
            row = dict(ds[i])
            row["teacher_prompt"] = row["prompt"]
            recs.append(row)
        datasets.Dataset.from_list(recs).to_parquet(str(out_np))
        print(f"Saved Zero-Privilege Control ({len(recs)} rows) -> {out_np}")

    # 2. No-Stratification Full PMV (ALL 15,871 items) with 4B Self-Summarized Findings!
    out_ns = EXP_DIR / "train_pmv_only_nostrat_self4b.parquet"
    pmv_rows = load_all_pmv()
    cap_map = load_cap_map(pmv_rows)
    s4 = load_existing_s4()
    valid = [r for r in pmv_rows if len(cap_map.get("images/" + Path(r["student_image"]).name, "")) >= 20]
    rng = random.Random(2026)
    rng.shuffle(valid)

    recs_ns = []
    n_s4 = 0
    for i, r in enumerate(valid):
        opts = r["options"]
        mc = r["question"] + "\n" + "\n".join(f"{k}. {opts[k]}" for k in sorted(opts.keys()))
        style = "cot_std" if i % 2 == 0 else "cot_opt_analysis"
        suffix = COT_STD_SUFFIX if style == "cot_std" else COT_OPT_SUFFIX
        user_text = mc + "\n" + suffix
        img_entry = [{"path": r["student_image"]}]
        if r["id"] in s4:
            priv = s4[r["id"]]
            n_s4 += 1
        else:
            priv = " ".join(cap_map["images/" + Path(r["student_image"]).name].split()[:65])
        recs_ns.append({
            "data_source": r["source"],
            "images": img_entry,
            "prompt": [{"role": "user", "content": "<image>\n" + user_text}],
            "bbox_images": img_entry,
            "teacher_prompt": [{"role": "user", "content": "<image>\n" + TEACHER_SELF4B_PREFIX + priv + "\n\n" + user_text}],
            "ability": "medical_vqa",
            "reward_model": {"ground_truth": r["answer"], "style": "rule"},
            "extra_info": {
                "id": r["id"],
                "modality": r["modality"],
                "q_format": r["q_format"],
                "question": mc,
                "answer": r["answer"],
                "prompt_style": style,
            },
        })
    datasets.Dataset.from_list(recs_ns).to_parquet(str(out_ns))
    print(f"Saved No-Strat Full PMV Self4B ({len(recs_ns)} rows, {n_s4} 4B-summarized) -> {out_ns}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_shard", type=int, default=-1)
    ap.add_argument("--num_shards", type=int, default=4)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.gen_shard >= 0:
        run_gen_shard(args.gen_shard, args.num_shards)
    if args.build:
        build_parquets()


if __name__ == "__main__":
    main()
