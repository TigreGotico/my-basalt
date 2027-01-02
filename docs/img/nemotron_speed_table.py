"""Writes the speed tables of docs/models/nemotron-3.md, with the revision of each measurement, from the result file.

    python3 docs/img/nemotron_speed_table.py          write
    python3 docs/img/nemotron_speed_table.py --check  fail when the page differs from the result file
"""
import json
import re
import sys

from speed_table import ROOT

RESULT = ROOT / "benchmarks/results/nemotron-3-speed-rtx5090.json"
PAGE = ROOT / "docs/models/nemotron-3.md"
BEGIN, END = "<!-- nemotron-speed:begin -->", "<!-- nemotron-speed:end -->"


def mean(values):
    return f"{round(sum(values) / len(values)):,}"


def tables(result):
    by_prompt, by_text = result["by_prompt"], result["by_text"]
    columns = by_prompt["columns"]
    out = [f"{result['unit'].capitalize()} of the Cascade 3 30B NVFP4 file, on {result['hardware']}.", "",
           by_prompt["method"], "",
           "| Prompt tokens | " + " | ".join(c["name"] for c in columns) + " |",
           "| ---: |" + " ---: |" * len(columns)]
    for i, tokens in enumerate(by_prompt["prompt_tokens"]):
        out.append(f"| {tokens:,} | " + " | ".join(mean([run[i] for run in c["runs"]]) for c in columns) + " |")
    out += ["", "Measured at: " + "; ".join(f"{c['name']}, commit `{c['revision']}` with `{c['flags']}`" for c in columns) + ".",
            "", f"Dolerite with its [DFlash 2 drafter](#drafter) and without it (`--spec 0`), at commit `{by_text['revision']}`. "
                + by_text["method"], "",
            "| Text | Plain | With the drafter |", "| :--- | ---: | ---: |"]
    out += [f"| {r['text']} | {mean(r['plain'])} | {mean(r['drafter'])} |" for r in by_text["rows"]]
    return "\n".join(out)


def render(text, result):
    return re.sub(f"{BEGIN}.*?{END}", lambda _: f"{BEGIN}\n{tables(result)}\n{END}", text, flags=re.S)


def stale():
    """The page when it differs from the result file, and its markers when it lacks them."""
    text = PAGE.read_text(encoding="utf-8")
    page = str(PAGE.relative_to(ROOT))
    if not re.search(f"{BEGIN}.*?{END}", text, re.S):
        return [f"{page}: no table markers"]
    return [] if render(text, json.loads(RESULT.read_text(encoding="utf-8"))) == text else [page]


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            sys.exit(f"differs from {RESULT.relative_to(ROOT)}: {', '.join(bad)}")
    else:
        PAGE.write_text(render(PAGE.read_text(encoding="utf-8"), json.loads(RESULT.read_text(encoding="utf-8"))), encoding="utf-8")
