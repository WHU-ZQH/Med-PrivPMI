"""Evaluate a multimodal model on the medical multimodal evaluation set with vLLM.

v3 of the eval script: based on eval_v2.py, but the prompt now asks the model
to reason step by step first and then put the correct option letter inside
<answer></answer> tags, and scoring extracts the last valid tagged answer.
Kept from eval_v2.py:

- test_id is not overwritten with the row index, so the duplicate filtering in
  the scorer (same as HuatuoGPT-Vision/scorer.py) actually works when the data
  provides test_id.
- Reference answers are validated before generation so bad data fails fast
  instead of crashing after the GPU run.
- Images are opened per chunk to bound host memory.
- finish_reason / parse_status / is_correct are recorded per sample, and
  answer-format and truncation rates are reported, so a low score caused by
  formatting failures is distinguishable from a model that got questions wrong.
"""

import argparse
import ast
import json
import re
import string
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

LETTERS = string.ascii_uppercase
ANSWER_TAG = re.compile(r"<answer>\s*([A-Z])\s*</answer>", re.I)
PROMPT_SUFFIX = (
    "Solve the question using the image and choices if provided. "
    "Reason through the problem step by step before answering, then put the "
    "correct option letter inside <answer></answer> tags, for example: "
    "<answer>A</answer>. Do not put any other text inside the tags."
)


def resolve_answer_label(sample):
    """Map the reference answer to its option letter; None means counted wrong."""
    options = sample["options"]
    if sample.get("question_type") == "open" or not options:
        return None
    answer = sample["answer"]
    if answer == "?":
        return None
    if isinstance(answer, str) and len(answer) == 1 and answer.upper() in LETTERS[: len(options)]:
        return answer.upper()
    if answer in options:
        return LETTERS[options.index(answer)]
    raise ValueError(f"answer {answer!r} not in options for test_id={sample['test_id']}")


def build_query(sample):
    option_lines = [
        f"{letter}. {option}" for letter, option in zip(LETTERS, sample["options"])
    ]
    return f"{sample['question']}\n{chr(10).join(option_lines)}\n{PROMPT_SUFFIX}"


def load_samples(data_path):
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))

    samples = []
    for index, original in enumerate(data, start=1):
        sample = dict(original)
        options = sample["options"]
        if isinstance(options, str):
            options = ast.literal_eval(options)
        sample["options"] = list(options)
        if len(sample["options"]) > len(LETTERS):
            raise ValueError(f"too many options for test_id={sample.get('test_id', index)}")
        sample.setdefault("test_id", index)
        sample["answer_label"] = resolve_answer_label(sample)
        sample["query"] = build_query(sample)
        samples.append(sample)
    return samples


def image_paths_of(sample):
    paths = sample.get("image") or []
    return [paths] if isinstance(paths, str) else list(paths)


def resolve_image_path(data_path, image_path):
    path = Path(image_path)
    if not path.is_absolute():
        path = Path(data_path).parent / path
    if not path.is_file():
        raise FileNotFoundError(f"image does not exist: {path}")
    return path


def make_request(sample, processor, data_path):
    images = []
    for image_path in image_paths_of(sample):
        with Image.open(resolve_image_path(data_path, image_path)) as image:
            images.append(image.convert("RGB"))
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": sample["query"]})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        # enable_thinking=False,
    )
    request = {"prompt": prompt}
    if images:
        request["multi_modal_data"] = {"image": images}
    return request


def parse_answer(text, valid_labels):
    """Return (label, status) with status in {'ok', 'bad_label', 'no_tag'}."""
    tagged = ANSWER_TAG.findall(text)
    if not tagged:
        return None, "no_tag"
    for letter in reversed(tagged):
        label = letter.upper()
        if label in valid_labels:
            return label, "ok"
    return None, "bad_label"


def print_diagnostics(results, open_skipped, duplicate_skipped, unanswered):
    parsed = [r for r in results if r["parse_status"] is not None]
    ok = sum(r["parse_status"] == "ok" for r in parsed)
    no_tag = sum(r["parse_status"] == "no_tag" for r in parsed)
    bad_label = sum(r["parse_status"] == "bad_label" for r in parsed)
    truncated = [r for r in parsed if r["finish_reason"] == "length"]
    truncated_unparsed = sum(r["parse_status"] != "ok" for r in truncated)
    ok_rate = ok / len(parsed) if parsed else 0.0
    print("\n====== Diagnostics ======")
    print(
        f"MCQ outputs: {len(parsed)} | answer parsed: {ok} ({ok_rate:.1%}) | "
        f"no <answer> tag: {no_tag} | invalid label: {bad_label}"
    )
    print(
        f"finish_reason=length: {len(truncated)} "
        f"(of which answer not parsed: {truncated_unparsed})"
    )
    print(
        f"skipped in scoring: open/empty options {open_skipped} | "
        f"duplicate test_id {duplicate_skipped}"
    )
    print(f"reference answer '?': {unanswered} (counted wrong)")


def score(results):
    """Same filtering and accuracy math as HuatuoGPT-Vision/scorer.py."""
    scored = []
    seen_test_ids = set()
    open_skipped = duplicate_skipped = 0
    for sample in results:
        if sample.get("question_type") == "open" or not sample["options"]:
            open_skipped += 1
            continue
        if sample["test_id"] in seen_test_ids:
            duplicate_skipped += 1
            continue
        seen_test_ids.add(sample["test_id"])
        scored.append(sample)

    dataset_counts = {}
    subset_counts = {}
    unanswered = 0
    for sample in scored:
        if sample["answer_label"] is None:
            unanswered += 1
        counts = dataset_counts.setdefault(sample["dataset"], [0, 0])
        counts[1] += 1
        counts[0] += sample["is_correct"]
        subset = sample.get("subset", "")
        if subset:
            subset_counts_entry = subset_counts.setdefault(
                f"{sample['dataset']}_{subset}", [0, 0]
            )
            subset_counts_entry[1] += 1
            subset_counts_entry[0] += sample["is_correct"]

    scores = {}
    for name, (correct, total) in dataset_counts.items():
        accuracy = correct / total
        print(f"【{name}】Accuracy：{accuracy:.4f}   question number:{total}")
        scores[name] = accuracy
    total_accuracy = (
        sum(correct for correct, _ in dataset_counts.values()) / len(scored)
        if scored
        else 0
    )
    print(
        "The total score for multiple-choice questions："
        f"{total_accuracy:.3f}   question number: {len(scored)}"
    )
    scores["The total score for multiple-choice questions"] = total_accuracy
    print("\n" + "-------" * 4)
    for name, (correct, total) in subset_counts.items():
        accuracy = correct / total
        print(f"【{name}】Accuracy：{accuracy:.4f}   question number:{total}")
        scores[name] = accuracy

    print_diagnostics(results, open_skipped, duplicate_skipped, unanswered)
    return scores


def evaluate(args):
    samples = load_samples(args.data_path)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        max_tokens=args.max_new_tokens
    )

    results = []
    chunks = [
        samples[i : i + args.batch_size] for i in range(0, len(samples), args.batch_size)
    ]
    for chunk in tqdm(chunks, desc="Evaluating"):
        requests = [make_request(sample, processor, args.data_path) for sample in chunk]
        outputs = llm.generate(requests, sampling_params=sampling_params)
        for sample, output in zip(chunk, outputs):
            completion = output.outputs[0]
            result = dict(sample)
            result["model_output"] = completion.text.strip()
            result["finish_reason"] = completion.finish_reason
            if sample.get("question_type") == "open" or not sample["options"]:
                result["pred_label"], result["parse_status"] = None, None
            else:
                valid_labels = set(LETTERS[: len(sample["options"])])
                result["pred_label"], result["parse_status"] = parse_answer(
                    result["model_output"], valid_labels
                )
            result["is_correct"] = (
                result["pred_label"] is not None
                and result["pred_label"] == sample["answer_label"]
            )
            results.append(result)

    model_name = Path(args.model_path.rstrip("/\\")).name
    task_name = f"{model_name}_{Path(args.data_path).stem}_v3"
    output_path = Path(args.output_path) if args.output_path else Path(f"{task_name}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    scores = score(results)
    score_path = output_path.with_name(f"{output_path.stem}_result.json")
    with score_path.open("w", encoding="utf-8") as file:
        json.dump(scores, file, ensure_ascii=False, indent=2)
    print(f"Test results: {output_path}")
    print(f"Question count: {len(results)}")
    print(f"Scores: {score_path}")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/dat99/priv/jhliu4/gjz/dataset/Medical_Multimodal_Evaluation_Data/medical_multimodel_evaluation_data.json")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--tensor_parallel_size", type=int, default=4)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
