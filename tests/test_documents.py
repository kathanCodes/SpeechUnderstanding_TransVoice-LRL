import json
from pathlib import Path

import pytest

from transvoice import cli, report
from transvoice.experiments.examples import pattern_module
from transvoice.pipeline import settings

ROOT = Path(__file__).parent.parent
METRICS = json.loads((ROOT / cli.METRICS).read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", cli.DOCUMENTS, ids=str)
def test_the_tables_show_the_current_results(path):
    assert report.update(ROOT / path, METRICS, check=True)


def test_the_settings_are_those_of_the_evaluation():
    tuned = settings()
    for code, found in METRICS["listening"].items():
        assert tuned["listening"][code] == found["tuned"]
    assert tuned["voting"] == {key: METRICS["voting"][key] for key in ("transcripts", "translations")}


def test_the_demo_page_has_all_sounds_and_the_right_pattern():
    examples = json.loads((ROOT / "web/examples.json").read_text(encoding="utf-8"))
    assert len(examples) == 12
    for example in examples:
        for kind in ("original", "standard", "own"):
            assert (ROOT / f"web/sounds/{example['name']}-{kind}.mp3").exists()
    assert (ROOT / "web/pattern.js").read_text(encoding="utf-8") == pattern_module()
