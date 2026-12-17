"""True-CoT Verifiable Medical Reward V8 (blocks CoT-skipping / bare <answer>X</answer> reward hacking!).

Why V8 over V7:
  - In V7, Pure GRPO discovered a reward-hacking shortcut: outputting bare '<answer>C</answer>'
    with 0 words of reasoning (49.8% of PMV-GRPO outputs!) to revert toward Direct accuracy.
  - V8 enforces a minimum reasoning length (words OUTSIDE <answer>...</answer> tags):
      * Missing <answer>X</answer> OR truncated: -0.75
      * Wrong letter: 0.00
      * Correct letter:
          - reason_words < 25  : +0.20 (heavily penalized shortcut -> blocks thinking-skipping!)
          - 25..45 words       : smooth ramp 0.20 -> 1.00
          - 45..240 words      : +1.00 (sweet spot: genuine concise clinical CoT!)
          - 240..420 words     : smooth ramp 1.00 -> 0.70
          - > 420 words        : +0.65
"""

import re

ANSWER_TAG = re.compile(r"<answer>\s*([A-H])\s*</answer>", re.IGNORECASE)
STRIP_TAG = re.compile(r"<answer>.*?</answer>", re.IGNORECASE | re.DOTALL)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if not solution_str:
        return -0.75

    truncated = False
    if isinstance(extra_info, dict):
        truncated = bool(extra_info.get("truncated", False))

    tags = ANSWER_TAG.findall(solution_str)
    if not tags or truncated:
        return -0.75

    pred = tags[-1].upper()
    gold = str(ground_truth).strip().upper()
    if pred != gold:
        return 0.0

    reason_text = STRIP_TAG.sub(" ", solution_str).strip()
    rwords = len(reason_text.split())
    if rwords < 25:
        return 0.20
    if rwords < 45:
        return 0.20 + 0.80 * ((rwords - 25) / 20.0)
    if rwords <= 240:
        return 1.0
    if rwords <= 420:
        return 1.0 - 0.30 * ((rwords - 240) / 180.0)
    return 0.65
