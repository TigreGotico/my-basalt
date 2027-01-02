"""The fork's own pages agree with the tree, and the speed table and figures with the result file."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs/img"), str(ROOT / "tools")]

import check_docs  # noqa: E402
import model_files_table  # noqa: E402
import nemotron_speed_table  # noqa: E402
import speed_table  # noqa: E402

PAGES = ["README.md", "AGENTS.md"]
PAGES += [f"docs/{p}.md" for p in ("index", "choosing-a-file", "quickstart", "fork", "benchmarks", "about", "install", "platforms", "building",
                                 "models/index")]
PAGES += [f"docs/models/{m}.md" for m in ("dory2", "ergo", "flint", "glm54", "ling-3-3-flash", "minimax-m3-1-flash", "nemotron-3",
                                         "step-3-7-flash", "step-5-preview", "xing41")]
PAGES += [f"docs/precision/{m}.md" for m in ("dory2", "flint", "nemotron-3")]


def test_pages():
    assert [f"{page}: {p}" for page in PAGES for p in check_docs.problems(ROOT / page)] == []


def test_speed_follows_the_result_file():
    assert speed_table.stale() == []


def test_nemotron_speed_follows_its_result_file():
    assert nemotron_speed_table.stale() == []


def test_file_tables_give_the_speeds_of_the_result_file():
    speeds = {r["model"]: r["dolerite"] for r in json.loads(speed_table.RESULT.read_text(encoding="utf-8"))["rows"]}
    guides = json.loads(model_files_table.DATA.read_text(encoding="utf-8"))
    for guide, file, model in (
            ("nemotron-3", "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt", "Nemotron Cascade 3 30B"),
            ("step-3-7-flash", "Step-3.7-Flash-UD-IQ3_XXS.basalt", "Step 3.7 Flash"),
            ("xing41", "IQ2_XS GGUF", "Xing4.1 Flash 285B"),
            ("ling-3-3-flash", "IQ3_M GGUF", "Ling 3.3 Flash 560B")):
        row = next(r for r in guides[guide]["rows"] if r["file"] == file)
        assert (row["speed"]["write"], row["speed"]["read"]) == (speeds[model]["write"], speeds[model]["read"])


def test_file_tables_follow_files_json():
    assert model_files_table.stale() == []
    for guide in json.loads(model_files_table.DATA.read_text(encoding="utf-8")).values():
        for row in guide["rows"]:
            for value in (row[k] for k in ("speed", "quality", "card") if k in row):
                assert value["engine"] in ("dolerite", "basalt", "llama.cpp") and value["hardware"]
