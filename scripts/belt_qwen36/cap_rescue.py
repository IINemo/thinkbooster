"""Force a final answer at the budget for length-capped chains that have none.

Same arguments as BELT's ``rl_controller.scripts.belt_natural_fallback``; run
it the same way (root package on PYTHONPATH, ``--prompt-contract qwen36``).
Output: ``cap_rescue.jsonl`` plus ``summary.json`` in ``--out-dir``.

Why: BELT never answers a chain that hits the thinking budget, so its End
label is "wrong" for every capped chain. On Qwen3.6 at 16,384 tokens that is
45% of the fit chains, and the last forced answer of those chains is right 79%
of the time. ThinkBooster's ``StrategyBELT`` instead closes thinking at the
limit and forces an answer. This tool gives each capped chain that answer, so
the labels can be built either way (``build_banks.py``).

Everything except the selection is BELT's fallback, unchanged: the request
builder (``natural_boxed_prompt`` appends ``</think>`` and ``\\boxed{`` to a
chain that never closed thinking), the 32-token limit, the stop at ``}``, the
grader and the seed key ``((qkey, rep, 's0chain'), 'natural')``. A chain is
either closed or capped, so these seed keys never collide with the natural
fallback's.
"""

import json
import sys
from pathlib import Path

from rl_controller.scripts import belt_natural_fallback as nf


def is_capped_without_answer(row: dict) -> bool:
    return row["outcome"] == "length" and row["answer"] is None


def stream_selected_as_natural(path, *, limit=None):
    """BELT's selection, with each selected capped row relabelled ``natural``.

    ``single_cot_probe.build_forced_natural_requests`` builds a request only for
    rows whose outcome is ``natural``. The relabel lets it build one for each
    capped chain; ``outcome`` is not written to the output rows.
    """
    selected, digest, stats = _stream_selected(path, limit=limit)
    for row in selected:
        row["outcome"] = "natural"
    return selected, digest, stats


_stream_selected = nf.stream_selected


def main(argv=None) -> int:
    nf.is_selected = is_capped_without_answer
    nf.stream_selected = stream_selected_as_natural
    nf.OUT_NAME = "cap_rescue.jsonl"
    rc = nf.main(argv)
    args = nf.parse_args(argv)
    summary = Path(args.out_dir) / "summary.json"
    if rc == 0 and summary.exists():
        s = json.loads(summary.read_text())
        s["selection"] = "outcome == 'length' and answer is None (cap_rescue.py)"
        summary.write_text(json.dumps(s, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
