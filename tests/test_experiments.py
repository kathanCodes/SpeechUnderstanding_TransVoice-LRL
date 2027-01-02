import json

import numpy as np
import pytest

from transvoice import metrics, watermark
from transvoice.ctc import beam_search
from transvoice.experiments import as_said, errors
from transvoice.experiments.decoding import decode
from transvoice.experiments.speaking import SAMPLES, STRENGTHS, TREATMENTS
from transvoice.experiments.summary import summarise
from transvoice.experiments.translating import elect, tune
from transvoice.languages import DIRECTIONS, get
from transvoice.lm import CharacterLM

WORDS = ["पानी", "घर", "दिन", "रात", "नदी", "पेड़", "फूल", "गाँव", "बाजार", "किताब", "सड़क", "खेत", "आकाश"]


def sentence(rng):
    return " ".join(rng.choice(WORDS, 8))


def damaged(line, share, rng):
    """Replace a share of the words."""
    return " ".join(rng.choice(WORDS) if rng.random() < share else word for word in line.split())


def unit(vector):
    return (vector / np.linalg.norm(vector)).round(4).tolist()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Invented results in which every step does as well as its numbers say."""
    folder, rng = tmp_path_factory.mktemp("runs"), np.random.default_rng(0)
    lines = {split: [sentence(rng) for _ in range(n)] for split, n in (("dev", 10), ("test", 40))}

    def save(name, content):
        (folder / f"{name}.json").write_text(json.dumps(content))

    def heard(line, number):
        clip = {
            "sentence": number,
            "file": f"{number}.wav",
            "written": line,
            "gender": "MALE",
            "seconds": 5.0,
        }
        texts = {"greedy": damaged(line, 0.3, rng), "search": damaged(line, 0.25, rng)}
        return clip | texts | {"heard": [[damaged(line, 0.1, rng), -float(i)] for i in range(3)]}

    for code in ("asm", "ory", "hin"):
        clips = {split: [heard(line, i) for i, line in enumerate(lines[split])] for split in lines}
        rest = {"tuned": {"lm_weight": 0.5, "bonus": 1.0}, "tried": [], "text": [], "orders": []}
        rest |= {"sentences_in_encyclopedia": 0, "seconds_per_second": 0.5}
        save(f"listening-{code}", {"language": code, "clips": clips, **rest})
    for source, target in DIRECTIONS:
        clips = {
            split: [
                {
                    "reference": line,
                    "translated": {"written": damaged(line, 0.1, rng), "greedy": damaged(line, 0.5, rng)},
                    "several": [[damaged(line, 0.3, rng), -float(i), -0.5] for i in range(6)],
                    "single": [[damaged(line, 0.4, rng), 0.0, -0.5 - i / 10] for i in range(6)],
                }
                for line in lines[split]
            ]
            for split in lines
        }
        save(f"translating-{source}-{target}", {"source": source, "target": target, "clips": clips})

        def examined(line, person, closeness, share):
            """A voice between that of the person (1) and the same stranger for everyone (0)."""
            text = damaged(line, share, rng)
            mixture = closeness * person + (1 - closeness) * np.eye(192)[-1]
            return {"voice": unit(mixture), "greedy": text, "heard": text}

        variants = ["synthetic", "without the upper band"]
        variants += [*(f"strength {s}" for s in STRENGTHS), *(f"sample {n}" for n in SAMPLES)]
        spoken = {"dev": [], "test": []}
        for line in lines["dev"]:
            person = rng.normal(size=192) / 192**0.5
            tried = {name: examined(line, person, 0.3, 0.2) for name in variants}
            spoken["dev"].append({"said": line, "recording": unit(person)} | tried)
        for i, line in enumerate(lines["test"]):
            if i % 4 == 0:  # everyone read four sentences
                person = rng.normal(size=192) / 192**0.5
            spoken["test"].append(
                {
                    "said": line,
                    "gender": "MALE",
                    "unspeakable": "",
                    "seconds": [5.0, 4.0],
                    "recording": unit(person + rng.normal(size=192) / 50),
                    "halves": [unit(person), unit(person)],
                    "synthetic": examined(line, person, 0.0, 0.1),
                    "own": examined(line, person, 0.6, 0.3),
                    "mark": {name: 2.0 if name == "faster" else 12.0 for name in TREATMENTS},
                    "mark_in_recording": 2.5,
                }
            )
        save(f"speaking-{source}-{target}", {"source": source, "target": target, "clips": spoken})
    save("comparing-asm-hin", {"translated": lines["test"], "seconds_per_sentence": 5.0})
    return folder


def test_the_summary_says_what_is_in_the_results(runs):
    found = summarise(runs)
    listening = found["listening"]["asm"]
    assert listening["recordings"] == 40
    words = {name: value[0] for name, value in listening["word_errors"].items()}
    assert words["greedy"] > words["search"] > words["language_model"]
    assert listening["fewer_word_errors"][0] == pytest.approx(
        100 * (words["language_model"] / words["greedy"] - 1)
    )
    assert listening["letter_errors_best_of_list"] < listening["letter_errors"]["language_model"][0]

    chrf = found["translating"]["asm-hin"]["chrf"]
    assert chrf["end_to_end"][0] == pytest.approx(100)  # in this invention it repeats the references
    assert chrf["written"][0] > chrf["vote"][0] > chrf["language_model"][0] > chrf["greedy"][0]
    gain = found["translating"]["asm-hin"]["gains"]["vote - language_model"]
    assert gain[0] == pytest.approx(chrf["vote"][0] - chrf["language_model"][0])
    assert gain[1] < gain[0] < gain[2]
    assert "end_to_end" not in found["translating"]["hin-ory"]["chrf"]  # this file is missing

    speaking = found["speaking"]["hin-asm"]
    closeness = {name: value[0] for name, value in speaking["similarity"].items()}
    assert closeness["same_speaker"] == pytest.approx(1, abs=0.01)
    assert closeness["own"] > 0.7 > 0.1 > abs(closeness["synthetic"])
    assert abs(closeness["other_speaker"]) < 0.05  # recordings of the same person don't count as strangers
    assert speaking["identified"]["own"][0] == 100
    assert speaking["identified"]["synthetic"][0] < 30
    assert speaking["strangers_accepted"] < 5
    assert speaking["letter_errors"]["own"][0] > speaking["letter_errors"]["synthetic"][0]
    assert speaking["mark_found"]["opus"] == 100
    assert speaking["mark_found"]["faster"] == 0
    assert speaking["false_alarms"] == 0
    assert set(speaking["dev"]) >= {"synthetic", "strength 1.0", "sample 2.0"}


def test_the_vote_is_tuned_on_the_development_sentences(runs):
    results = [json.loads((runs / f"translating-{s}-{t}.json").read_text()) for s, t in DIRECTIONS]
    chosen, tried = tune(results, "several")
    best = max(tried, key=lambda row: row["chrf"])
    assert chosen == {key: best[key] for key in chosen}
    assert len(elect(results[0]["clips"]["test"], "several", **chosen)) == 40


def test_decoding_in_several_processes_gives_the_same_texts():
    alphabet = "ab "
    lm = CharacterLM.train(["ab ab", "aab"], alphabet, 3)
    rng = np.random.default_rng(0)
    emissions = [np.log(rng.dirichlet(np.ones(4), size=12)).astype(np.float32) for _ in range(5)]
    settings = [{"lm_weight": 0.3}, {"lm_weight": 1.0, "bonus": 0.5}]
    found = decode(emissions, alphabet, lm, settings, jobs=2)
    for options, lists in zip(settings, found, strict=True):
        for e, hypotheses in zip(emissions, lists, strict=True):
            assert hypotheses == beam_search(e, alphabet, lm, **options)


def test_numbers_count_as_the_words_that_were_said():
    hindi = get("hin")
    assert as_said("15 दिन।", hindi) == as_said("पंद्रह दिन", hindi)
    assert metrics.error_rate(errors(["15 दिन।"], ["पंद्रह दिन"], hindi)) == 0


def test_the_chance_of_a_finding_falls_with_the_evidence():
    assert watermark.chance(0) == 1
    assert watermark.chance(5.8) > watermark.CHANCE > watermark.chance(5.95)
