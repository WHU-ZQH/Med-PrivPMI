"""CPU weight-space model merging (Model Soup / SWA) for HuggingFace safetensors checkpoints.

Averages weights linearly across checkpoints trained from the same Qwen3-VL-4B-Instruct
base initialization, copying tokenizer/processor/config files from the first checkpoint.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def merge_checkpoints(ckpt_paths, weights, out_dir):
    assert len(ckpt_paths) == len(weights)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    first = Path(ckpt_paths[0])

    # Copy all non-weight metadata files (config, tokenizer, processor, index json, etc.)
    for f in first.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, out_path / f.name)

    shard_files = sorted(p.name for p in first.glob("*.safetensors"))
    assert shard_files, f"No safetensors found in {first}"
    print(f"Merging {len(ckpt_paths)} checkpoints ({len(shard_files)} shards) -> {out_path}", flush=True)
    for p, w in zip(ckpt_paths, weights):
        print(f"  weight={w:.4f} : {p}", flush=True)

    for shard in shard_files:
        acc = None
        orig_dtypes = {}
        for ckpt, w in zip(ckpt_paths, weights):
            sd = load_file(str(Path(ckpt) / shard), device="cpu")
            if acc is None:
                acc = {}
                for k, v in sd.items():
                    orig_dtypes[k] = v.dtype
                    acc[k] = v.to(torch.float32) * w
            else:
                for k, v in sd.items():
                    acc[k].add_(v.to(torch.float32), alpha=w)
            del sd
        merged = {k: v.to(orig_dtypes[k]) for k, v in acc.items()}
        save_file(merged, str(out_path / shard), metadata={"format": "pt"})
        print(f"  Saved merged shard: {shard}", flush=True)
        del acc, merged

    with open(out_path / "soup_recipe.json", "w") as f:
        json.dump({"checkpoints": [str(p) for p in ckpt_paths], "weights": weights}, f, indent=2)
    print(f"DONE: {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    merge_checkpoints(args.ckpts, args.weights, args.out_dir)


if __name__ == "__main__":
    main()
