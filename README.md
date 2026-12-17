# Med-PrivPMI: Privileged Pointwise Mutual Information Process Policy Optimization for Medical VQA CoT

Pure On-Policy, BBox-Free, Zero-External-Teacher (`Qwen3-VL-4B → 4B`) self-evolution for Medical VQA Chain-of-Thought reasoning.

> **详细中文技术报告、失败排查记录、全部消融结果与一键复现步骤请直接阅读 [`HANDOFF_REPORT.md`](./HANDOFF_REPORT.md)。**
>
> - **Private Dataset (15,871 pure PubMedVision + 4B Self-Findings)**: `https://huggingface.co/datasets/ZhongQihuang/Med-PrivPMI-Data`
> - **Private Models (`step48`, `step96`, `step96_soup`)**: `https://huggingface.co/ZhongQihuang/Qwen3-VL-4B-Med-PrivPMI`

## Headline Results (17,298 Pure-OOD Questions across 6 External Medical Benchmarks, `eval/eval_v3.py`)

| Model (All True-CoT Reward V8, 100% Pure PubMedVision, Zero 27B) | Total | Macro (6) | OmniMedVQA | PMC-VQA | PathVQA | SLAKE | VQA-RAD | MMMU_Med | Truncations | `≤20w` Shortcut |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-4B-Instruct` (Baseline CoT) | 68.32 | 62.71 | 73.24 | 49.40 | 63.71 | 73.08 | 63.75 | 53.10 | 1,064 | 0.0% |
| `Pure Tail-24 JSD-OPSD` (Legacy Vision-OPD) | 66.55 | 61.05 | 70.91 | 48.40 | 63.36 | 71.15 | 62.15 | 50.34 | 1,533 | 0.0% |
| `Priv-PMI No-Privilege Control` (Teacher = Student) | 69.93 | 63.93 | 74.68 | 52.40 | 65.38 | 73.80 | 62.15 | 55.17 | 576 | 0.0% |
| `Pure GRPO` (48 steps) | 70.74 | 66.34 | 75.06 | 52.80 | **67.25** | 75.72 | 66.53 | 60.69 | 443 | 0.0% |
| `Pure GRPO` (96 steps / Soup) | 71.00 / 70.97 | 65.23 / 65.49 | 75.86 / 75.63 | 52.45 / 52.75 | 66.75 / 66.95 | 73.08 / 75.24 | 62.55 / 63.75 | 60.69 / 58.62 | 393 / 387 | 0.0% |
| **`Priv-PMI` (48 steps)** | **72.85 (+4.53)** | **66.53 (+3.82)** | 78.97 | 53.20 | 64.99 | 75.72 | 64.94 | **61.38** | **19** | **0.0%** |
| **`Priv-PMI` (96 steps / Soup)** | **74.41 / 74.55 (+6.23)** | **66.47 / 66.08** | **81.70 / 81.90** | **53.35 / 53.50** | 64.19 / 64.13 | 73.08 / **75.48** | **66.53 / 64.94** | 60.00 / 56.55 | **5 / 6** | **0.0%** |

## Repository Structure
- `HANDOFF_REPORT.md` — Complete technical report, root-cause analysis, ablation tables, and step-by-step reproduction guide.
- `train/` — Runnable `verl` training framework with backward-compatible `Priv-PMI` implementation.
- `patches/verl_priv_pmi.patch` — Exact diff against base `verl` (only 4 modified files).
- `eval/eval_v3.py` — Official 17,298-question 6-benchmark CoT evaluation script.
- `scripts/med_cot_reward_v8_truecot.py` — Anti-shortcut True-CoT verifiable reward function.
- `scripts/prepare_local_parquet.py` — Converts the portable HF dataset (`pmv_15871_images.tar` + JSONL) into a local-path `verl` parquet.
- `scripts/merge_model_soup.py` — Same-trajectory Model Soup weight averaging script.
- `scripts/train_priv_pmi.sh` — Parameterized 1-click training, merging, soup, and evaluation script (supports 4B, 7B, 8B).
- `results/` — Consolidated JSON results (`all_results_summary.json` + individual `eval_json/*_v3_result.json`).
