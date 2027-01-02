"""The command line. `transvoice --help` lists the commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transvoice import __version__, audio, watermark
from transvoice.languages import DIRECTIONS, LANGUAGES, get

# The modules with the big networks are imported where they are needed, so that `--help` is quick.

RUNS = Path("runs")
METRICS = Path("reports/metrics.json")
FIGURES = Path("reports/figures")
DOCUMENTS = (Path("README.md"), Path("MODEL_CARD.md"), Path("docs/REPORT.md"))
# Sentences for the demo page, chosen by the score of their translation: for each direction two near the
# middle, and one among the worst 5 %
EXAMPLES = {
    ("asm", "hin"): [1744, 1736, 1974],
    ("ory", "hin"): [2004, 1792, 1895],
    ("hin", "asm"): [1815, 1708, 1762],
    ("hin", "ory"): [1808, 1949, 1939],
}


def translate(options: argparse.Namespace) -> None:
    from transvoice.pipeline import TransVoice

    source, target = get(options.source), get(options.target)
    wave = audio.load(options.recording)
    print("Loading the models. The first time they have to be downloaded (about 7 GB).", file=sys.stderr)
    own_voice = options.voice == "own"
    result = TransVoice(source, target, adapter=options.adapter)(wave, own_voice)
    if not result.parts:
        sys.exit("No speech was found in this recording.")
    audio.save(options.output, result.speech(own_voice))
    print(f"{source.name}: {result.transcript}\n{target.name}: {result.translation}")
    steps = ", ".join(f"{step} {seconds:.0f} s" for step, seconds in result.seconds.items())
    print(f"Saved {options.output} ({steps})", file=sys.stderr)


def app(options: argparse.Namespace) -> None:
    try:
        from transvoice.app import build
    except ModuleNotFoundError:
        sys.exit('The app needs one more package: pip install ".[app]"')
    build().launch(server_port=options.port, inbrowser=True)


def check(options: argparse.Namespace) -> None:
    for path in options.recordings:
        finding = watermark.find(audio.load(path), options.key)
        verdict = "synthetic speech of this project" if finding.marked else "no mark found"
        print(f"{path}: {verdict} (evidence {finding.evidence:.1f}, chance {finding.chance:.1g})")


def evaluate(options: argparse.Namespace) -> None:
    folder, limit = options.folder, options.limit
    codes = [get(name).code for name in options.languages]
    if len(codes) != (1 if options.step == "listening" else 2):
        sys.exit("Name one language for `listening`, and a source and a target for the other steps.")

    def read(step: str, *names: str) -> dict:
        return json.loads((folder / f"{'-'.join((step, *names))}.json").read_text(encoding="utf-8"))

    if options.step == "listening":
        from transvoice.experiments import listening

        result = listening.run(get(codes[0]), limit, options.jobs, options.adapter)
    elif options.step == "translating":
        from transvoice.experiments import SPLITS, clips, translating

        source, target = map(get, codes)
        references = {split: [clip.written for clip in clips(target, split, limit)] for split in SPLITS}
        result = translating.run(source, target, read("listening", codes[0]), references)
    elif options.step == "speaking":
        from transvoice.experiments import speaking

        result = speaking.run(*codes, [read("translating", *pair) for pair in DIRECTIONS], limit)
    else:
        from transvoice.experiments import comparing

        result = comparing.run(*map(get, codes), limit)

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{'-'.join((options.step, *codes))}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"Saved {path}")


def report(options: argparse.Namespace) -> None:
    from transvoice import report

    if options.runs:
        from transvoice.experiments.summary import summarise

        metrics = _short(summarise(options.runs))
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    current = [report.update(path, metrics, options.check) for path in DOCUMENTS]
    if options.check:
        if not all(current):
            sys.exit("The tables do not match reports/metrics.json. Run `transvoice report`.")
        print("The tables match reports/metrics.json.")
        return
    from transvoice import figures  # drawing needs matplotlib, nothing else does

    for path in figures.draw(metrics, FIGURES):
        print(path)


def _short(value):
    """Six digits are plenty."""
    if isinstance(value, dict):
        return {key: _short(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_short(item) for item in value]
    return float(f"{value:.6g}") if isinstance(value, float) else value


def examples(options: argparse.Namespace) -> None:
    from transvoice.experiments.examples import make

    make(EXAMPLES, options.output)


def train(options: argparse.Namespace) -> None:
    from transvoice import data, training
    from transvoice.recogniser import Recogniser

    language = get(options.language)
    if language.fleurs is None:
        sys.exit(f"There are no recordings to learn {language.name} from.")
    examples = {}
    for split in ("train", "dev"):
        clips = data.clips(language, split)[: options.limit]
        waves = data.recordings(language, split, [clip.file for clip in clips])
        examples[split] = [(waves[clip.file], clip.written) for clip in clips]
    plan = training.Plan(epochs=options.epochs, batch=options.batch)
    folder = options.output or RUNS / f"adapter-{language.code}"
    path = training.train(Recogniser(language), examples["train"], examples["dev"], plan, folder)
    print(f"Saved {path} and {folder / 'log.jsonl'}")


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="transvoice", description=sys.modules["transvoice"].__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(required=True, metavar="command")
    names = ", ".join(language.name.lower() for language in LANGUAGES.values())

    command = commands.add_parser("translate", help="translate a recording and keep the voice")
    command.add_argument("recording", type=Path, help="a .wav, .flac, .mp3 or .ogg file")
    command.add_argument("--from", dest="source", required=True, metavar="LANGUAGE", help=names)
    command.add_argument("--to", dest="target", required=True, metavar="LANGUAGE", help=names)
    command.add_argument("--output", type=Path, default=Path("translation.wav"))
    command.add_argument("--voice", choices=("own", "standard"), default="own", help="default: own")
    command.add_argument("--adapter", type=Path, help="a recogniser adapter made by `transvoice train`")
    command.set_defaults(run=translate)

    command = commands.add_parser("app", help="speak into the microphone and hear the translation")
    command.add_argument("--port", type=int, default=7860)
    command.set_defaults(run=app)

    command = commands.add_parser("check", help="find out whether a recording carries the watermark")
    command.add_argument("recordings", type=Path, nargs="+")
    command.add_argument("--key", help="default: TRANSVOICE_WATERMARK_KEY or the public key")
    command.set_defaults(run=check)

    command = commands.add_parser("evaluate", help="repeat a step of the evaluation")
    command.add_argument("step", choices=("listening", "translating", "speaking", "comparing"))
    command.add_argument("languages", nargs="+", metavar="LANGUAGE", help="source and target")
    command.add_argument("--folder", type=Path, default=RUNS, help="for the results, default: runs")
    command.add_argument("--limit", type=int, help="use only the first sentences")
    command.add_argument("--jobs", type=int, default=4, help="processes for the beam search, default: 4")
    command.add_argument("--adapter", type=Path, help="for `listening`: made by `transvoice train`")
    command.set_defaults(run=evaluate)

    command = commands.add_parser("report", help="draw the figures and fill the tables of the documents")
    command.add_argument("--runs", type=Path, help="first summarise the results in this folder")
    command.add_argument("--check", action="store_true", help="only tell whether the tables are right")
    command.set_defaults(run=report)

    command = commands.add_parser("examples", help="make the sounds and texts of the demo page")
    command.add_argument("--output", type=Path, default=Path("web"))
    command.set_defaults(run=examples)

    command = commands.add_parser("train", help="teach the recogniser more (needs a graphics card)")
    command.add_argument("language")
    command.add_argument("--epochs", type=int, default=4)
    command.add_argument("--batch", type=int, default=4, help="recordings at once, default: 4")
    command.add_argument("--limit", type=int, help="use only the first recordings")
    command.add_argument("--output", type=Path, help="folder, default: runs/adapter-<language>")
    command.set_defaults(run=train)

    options = parser.parse_args(arguments)
    try:
        options.run(options)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
