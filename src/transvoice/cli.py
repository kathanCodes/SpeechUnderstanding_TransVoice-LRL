"""The command line: `transvoice translate`, `check` and `evaluate`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transvoice import __version__, audio, watermark
from transvoice.languages import DIRECTIONS, LANGUAGES, get

# The modules with the big networks are imported where they are needed, so that `--help` is quick.

RUNS = Path("runs")


def translate(options: argparse.Namespace) -> None:
    from transvoice.pipeline import TransVoice

    source, target = get(options.source), get(options.target)
    wave = audio.load(options.recording)
    print("Loading the models. The first time they have to be downloaded (about 7 GB).", file=sys.stderr)
    result = TransVoice(source, target)(wave, own_voice=options.voice == "own")
    if not result.parts:
        sys.exit("No speech was found in this recording.")
    audio.save(options.output, result.speech)
    print(f"{source.name}: {result.transcript}\n{target.name}: {result.translation}")
    steps = ", ".join(f"{step} {seconds:.0f} s" for step, seconds in result.seconds.items())
    print(f"Saved {options.output} ({steps})", file=sys.stderr)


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

        result = listening.run(get(codes[0]), limit, options.jobs)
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
    command.set_defaults(run=translate)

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
    command.set_defaults(run=evaluate)

    options = parser.parse_args(arguments)
    try:
        options.run(options)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
