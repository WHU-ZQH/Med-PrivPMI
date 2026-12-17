"""Evaluate medical multiple-choice questions with vLLM and an LLM judge.

Uses Vision-OPD's MCQ strategy: extract an answer and accept an exact matching
option first, then ask a judge LLM to assess the remaining responses. No
POPE- or MMVP-specific judging paths are included.
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import string
import threading
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

LETTERS = string.ascii_uppercase
PROMPT_SUFFIX = "Answer with the option's letter from the given choices directly."

JUDGE_PROMPT = (
    "Your task is to judge whether the response correctly answers the "
    "multiple-choice question.\n"
    "The question is: {question}\n"
    "The correct answer is: {answer}\n"
    "The model response is: {response}\n"
    "Compare the meaning of the response with the correct answer. "
    "Output exactly Yes if it is correct, otherwise output exactly No."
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
    return sample['question'] + '\n' + '\n'.join(option_lines) + '\n\n' + PROMPT_SUFFIX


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
        # do not add enable_thinking in Instruct model
    )
    request = {"prompt": prompt}
    if images:
        request["multi_modal_data"] = {"image": images}
    return request


def extract_answer(model_answer_raw):
    """Prefer an explicit answer tag, then Answer:, otherwise keep the response."""
    if not isinstance(model_answer_raw, str):
        return ""
    tagged = re.search(r"<answer>(.*?)</answer>", model_answer_raw, re.IGNORECASE | re.DOTALL)
    if tagged:
        return tagged.group(1).strip()
    answer_marker = re.search(r"Answer:", model_answer_raw, re.IGNORECASE)
    if answer_marker:
        return model_answer_raw[answer_marker.start():].strip()
    return model_answer_raw.strip()


def extract_first_option(text):
    """Extract an option letter using the same rule order as Vision-OPD."""
    if not text:
        return ""
    match = re.search(r"\(([A-Z])\)", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"([A-Z])[.)\s]", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.search(r"([A-Z])", text, re.IGNORECASE)
    return match.group(1).upper() if match else ""


def first_letter_match(answer, extracted_answer):
    predicted = extract_first_option(extracted_answer)
    return bool(predicted and predicted == answer)


def reference_answer_text(sample):
    answer = sample["answer_label"]
    if answer is None:
        return ""
    index = LETTERS.index(answer)
    return f"{answer}. {sample['options'][index]}"


def judge_via_api(prompts, args):
    """Judge unresolved MCQ responses through the configured OpenAI API."""
    if not prompts:
        return []

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the openai package to use the judge API") from exc

    thread_local = threading.local()

    def get_client():
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(
                api_key=args.judge_api_key,
                base_url=args.judge_api_base,
                timeout=600,
            )
            thread_local.client = client
        return client

    results = ["No"] * len(prompts)

    def call_one(index, prompt):
        for attempt in range(3):
            try:
                response = get_client().chat.completions.create(
                    model=args.judge_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=args.judge_max_tokens,
                )
                text = (response.choices[0].message.content or "").strip()
                match = re.search(r"\b(yes|no)\b", text, re.IGNORECASE)
                return index, match.group(1).capitalize() if match else "No"
            except Exception:
                if attempt < 2:
                    time.sleep(1)
        return index, "No"

    with ThreadPoolExecutor(max_workers=args.judge_workers) as executor:
        futures = [executor.submit(call_one, i, prompt) for i, prompt in enumerate(prompts)]
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Judge"):
            index, verdict = future.result()
            results[index] = verdict
    return results


def apply_mcq_judging(results, args):
    """Use exact option matching first and LLM judgment for remaining MCQs."""
    pending_indices = []
    prompts = []
    for index, result in enumerate(results):
        if result.get("question_type") == "open" or not result.get("options"):
            result["judge"] = None
            result["judge_source"] = None
            result["is_correct"] = False
            result["parse_status"] = None
            continue

        extracted = extract_answer(result.get("model_output", ""))
        result["extracted_answer"] = extracted
        predicted = extract_first_option(extracted)
        valid_labels = set(LETTERS[: len(result["options"])])
        result["pred_label"] = predicted if predicted in valid_labels else None
        result["parse_status"] = (
            "ok" if result["pred_label"] else "bad_label" if predicted else "no_letter"
        )
        reference = result.get("answer_label")
        if reference is None:
            result["judge"] = "No"
            result["judge_source"] = "missing_reference"
            result["is_correct"] = False
        elif first_letter_match(reference, extracted):
            result["judge"] = "Yes"
            result["judge_source"] = "first_letter"
            result["is_correct"] = True
        else:
            options = result["options"]
            option_lines = [f"{letter}. {option}" for letter, option in zip(LETTERS, options)]
            question = f"{result['question']}\n" + "\n".join(option_lines)
            prompts.append(JUDGE_PROMPT.format(
                question=question,
                answer=reference_answer_text(result),
                response=extracted,
            ))
            pending_indices.append(index)

    verdicts = judge_via_api(prompts, args)
    for index, verdict in zip(pending_indices, verdicts):
        results[index]["judge"] = verdict
        results[index]["judge_source"] = "llm"
        results[index]["is_correct"] = verdict == "Yes"
    print(f"LLM judge used: {len(prompts)} / {len(results)} samples")


def print_diagnostics(results, open_skipped, duplicate_skipped, unanswered):
    parsed = [r for r in results if r.get("parse_status") is not None]
    ok = sum(r["parse_status"] == "ok" for r in parsed)
    no_letter = sum(r["parse_status"] == "no_letter" for r in parsed)
    bad_label = sum(r["parse_status"] == "bad_label" for r in parsed)
    truncated = [r for r in parsed if r["finish_reason"] == "length"]
    truncated_unparsed = sum(r["parse_status"] != "ok" for r in truncated)
    ok_rate = ok / len(parsed) if parsed else 0.0
    print("\n====== Diagnostics ======")
    print(
        f"MCQ outputs: {len(parsed)} | answer parsed: {ok} ({ok_rate:.1%}) | "
        f"no letter: {no_letter} | invalid label: {bad_label}"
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
    """Score MCQ samples, skipping open questions and duplicate test IDs."""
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
    if not args.judge_api_base or not args.judge_model:
        raise ValueError("--judge_api_base and --judge_model are required for MCQ judge fallback")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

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
            results.append(result)

    apply_mcq_judging(results, args)

    model_name = Path(args.model_path.rstrip("/\\")).name
    task_name = f"{model_name}_{Path(args.data_path).stem}_v4"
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
    parser.add_argument("--judge_api_base", default=os.getenv("JUDGE_API_BASE"))
    parser.add_argument("--judge_api_key", default=os.getenv("JUDGE_API_KEY", "EMPTY"))
    parser.add_argument("--judge_model", default=os.getenv("JUDGE_MODEL"))
    parser.add_argument("--judge_max_tokens", type=int, default=8)
    parser.add_argument("--judge_workers", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
