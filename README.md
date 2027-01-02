# TransVoice-LRL

[![CI](https://github.com/kathanCodes/SpeechUnderstanding_TransVoice-LRL/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kathanCodes/SpeechUnderstanding_TransVoice-LRL/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/live%20demo-Vercel-000000?logo=vercel)](https://kathan-transvoice.vercel.app)
![Python](https://img.shields.io/badge/python-3.12%E2%80%933.14-3776ab?logo=python&logoColor=white)
![Graphics card](https://img.shields.io/badge/graphics%20card-not%20needed-b4232a)

Speak Hindi, and hear yourself in Assamese or Odia, or the other way round. TransVoice listens to a recording, translates it, and says the translation in the voice of the person who spoke. Assamese and Odia are *low-resource languages* (LRL) with about 53 million native speakers that even SeamlessM4T, a well-known open speech translator, can't speak.

**Live demo with sound:** https://kathan-transvoice.vercel.app

[![The demo page: a Hindi recording on the left, its Assamese translation in the same voice on the right](docs/demo.webp)](https://kathan-transvoice.vercel.app)

> **About this repository.** It was created in April 2026 for a Speech Understanding project. The code was written in January 2027. The neural networks are published models; what is between and around them is written from scratch.

## Results

Measured on 250 sentences for each direction. Brackets show 95 % intervals.

**A language model that learns from Wikipedia in six seconds removes a third of the wrong words.**

<!-- table:listening -->

| Wrong words in % | Assamese | Hindi | Odia |
| --- | ---: | ---: | ---: |
| Recogniser alone | 33.8 (31.9–35.7) | 21.3 (19.8–22.6) | 38.0 (35.8–40.1) |
| … with beam search | 33.7 (31.8–35.7) | 21.3 (19.8–22.8) | 38.0 (35.7–40.1) |
| **… and language model** | **21.4 (19.7–23.1)** | **14.4 (13.0–15.5)** | **25.3 (23.4–27.2)** |

<!-- /table -->

**The chain of networks beats SeamlessM4T medium in every direction** (chrF++, higher is better).

<!-- table:translating -->

| chrF++ | Assamese → Hindi | Odia → Hindi | Hindi → Assamese | Hindi → Odia |
| --- | ---: | ---: | ---: | ---: |
| The written sentence, without any recognition errors | 43.5 (41.7–45.0) | 47.6 (45.8–49.3) | 36.8 (35.5–38.1) | 43.0 (41.7–44.4) |
| Recogniser alone | 38.0 (36.4–39.6) | 41.3 (39.6–42.8) | 33.7 (32.5–34.9) | 38.5 (37.2–39.9) |
| … with language model | 40.2 (38.4–41.8) | 43.8 (42.3–45.3) | 34.8 (33.5–36.0) | 39.4 (38.2–40.7) |
| … and a vote over 32 translations of one transcript | 40.9 (39.1–42.5) | 44.5 (42.9–46.0) | 34.9 (33.4–36.3) | 40.0 (38.8–41.4) |
| **… and a vote over 4 translations of 8 transcripts** | **40.7 (39.1–42.4)** | **44.2 (42.7–45.7)** | **34.4 (33.0–35.7)** | **40.4 (39.0–41.8)** |
| SeamlessM4T medium, in one step | 34.1 (32.6–35.5) | 35.9 (34.6–37.2) | 32.4 (31.0–33.8) | 35.2 (34.0–36.5) |

<!-- /table -->

**The voice survives, and it costs some clarity.** An independent network judges whose voice it is.

<!-- table:speaking -->

|  | Assamese → Hindi | Odia → Hindi | Hindi → Assamese | Hindi → Odia |
| --- | ---: | ---: | ---: | ---: |
| Similarity to another person | 0.15 (0.14–0.17) | 0.27 (0.26–0.27) | 0.22 (0.22–0.23) | 0.22 (0.22–0.23) |
| … of the standard voice | 0.07 (0.06–0.08) | 0.07 (0.06–0.08) | 0.11 (0.10–0.12) | 0.11 (0.10–0.13) |
| **… of the speaker's voice** | **0.38 (0.37–0.39)** | **0.38 (0.37–0.39)** | **0.35 (0.34–0.37)** | **0.40 (0.39–0.42)** |
| … of two halves of the recording | 0.76 (0.75–0.77) | 0.71 (0.70–0.73) | 0.78 (0.77–0.79) | 0.78 (0.77–0.79) |
| Right speaker found among all, in % | 90 (87–94) | 86 (81–90) | 60 (54–66) | 66 (61–72) |
| … with the standard voice | 35 (29–41) | 36 (30–42) | 10 (7–14) | 7 (4–10) |
| Wrong letters in %, standard voice | 8.2 (7.6–8.8) | 8.3 (7.7–8.8) | 14.1 (11.2–17.4) | 11.0 (9.9–12.3) |
| Wrong letters in %, speaker's voice | 9.7 (9.0–10.3) | 10.4 (9.7–11.3) | 21.4 (18.2–25.1) | 14.4 (12.7–16.5) |
| chrF++ of the speech, standard voice | 37.6 (36.0–39.0) | 40.6 (39.2–41.9) | 31.9 (30.5–33.2) | 36.5 (35.3–37.8) |
| chrF++ of the speech, speaker's voice | 37.2 (35.7–38.6) | 40.1 (38.6–41.4) | 30.3 (29.0–31.5) | 35.7 (34.5–37.1) |

<!-- /table -->

**What didn't work:** the project started with the idea that the eight best transcripts should vote on the translation, so that recognition errors are outvoted. It brings nothing beyond a vote over versions of a single transcript. All experiments, figures and limits are in the [report](docs/REPORT.md).

![chrF++ after each step: the written sentence, the recogniser, the language model, the vote, and the synthetic speech](reports/figures/meaning.svg)

## Features

| Part | What it does |
| ---- | ------------ |
| `transvoice.ctc`, `.lm` | Prefix beam search and a letter language model with modified Kneser–Ney smoothing, from scratch in NumPy. |
| `transvoice.mbr`, `.metrics` | Minimum Bayes risk voting, error rates, chrF++ and bootstrap intervals, checked against the official tools. |
| `transvoice.voice` | OpenVoice's converter, written anew in PyTorch: a normalising flow that takes one voice out and, run backwards, puts another one in. |
| `transvoice.speaker` | ECAPA-TDNN, written anew as an independent judge; equal to SpeechBrain up to 0.0000004. |
| `transvoice.watermark` | An inaudible mark in all synthetic speech, found in 99.8 % of the files after compression as in messengers. |
| `transvoice.text` | Writes numbers and abbreviations as words, which the synthetic voices would silently skip. |
| `web/` | The demo. It checks files for the watermark in the browser, without uploading them. |

## Tech stack

| Layer | Choice |
| ----- | ------ |
| Networks | PyTorch, Transformers, CTranslate2 (8 bit) |
| Models | MMS (recognition and voices), NLLB-200, OpenVoice V2 |
| Algorithms | NumPy, SciPy |
| Interfaces | command line, Gradio, static web page |
| Quality | pytest, Ruff, Playwright, axe-core, GitHub Actions |
| Hosting | Vercel (free plan, static files) |

## Architecture

```mermaid
flowchart LR
    A["Recording"] --> B["Recogniser<br/>MMS"] --> C["Beam search"]
    L["Language model<br/>from Wikipedia"] --> C
    C -->|"8 transcripts"| D["Translator<br/>NLLB-200"] -->|"32 versions"| E["Vote"]
    E --> G["Numbers to words,<br/>MMS voice"] --> H["Voice converter"]
    A -->|"sample of the voice"| H
    H --> I["Watermark"] --> J["Translation in<br/>the speaker's voice"]
```

## Quick start

```bash
git clone https://github.com/kathanCodes/SpeechUnderstanding_TransVoice-LRL.git
cd SpeechUnderstanding_TransVoice-LRL
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app]"

transvoice app                                                  # speak into the microphone
transvoice translate speech.wav --from hindi --to assamese      # or translate a file
```

It needs 8 GB of memory and downloads about 7 GB of models at the first use. Everything else is in [SETUP.md](SETUP.md).

## Project structure

```
SpeechUnderstanding_TransVoice-LRL/
├── src/transvoice/
│   ├── pipeline.py         # the whole way, from recording to translation
│   ├── ctc.py, lm.py       # beam search and language model
│   ├── mbr.py, metrics.py  # vote and measures
│   ├── voice.py            # voice converter
│   ├── watermark.py        # marks synthetic speech and finds the mark
│   ├── training.py         # trains the recogniser for one language
│   ├── app.py, cli.py      # local app and command line
│   └── experiments/        # the evaluation, step by step
├── notebooks/              # training on a free graphics card
├── web/                    # the demo page
├── reports/                # all numbers and figures
├── tests/
└── docs/REPORT.md
```

## Testing

`pytest` runs 97 tests with tiny networks in 15 seconds, without any download. The page has 8 unit tests and 14 browser tests. All run on every push. The [evaluation workflow](.github/workflows/evaluate.yml) repeats all measurements on GitHub in about five hours.

## Deployment

Vercel publishes the folder `web` on every push to `main` (free plan). See [SETUP.md](SETUP.md#deployment).

## Roadmap

- [ ] Train the recogniser's adapters with the [notebook](notebooks/train_adapter.ipynb) (written, not yet run)
- [ ] Ratings by native speakers
- [ ] Find the watermark at other speeds

## Documentation

- [SETUP.md](SETUP.md): how to install, run, test and deploy
- [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): methods, experiments, limits and references
- [MODEL_CARD.md](MODEL_CARD.md): what the system is for, and what it is not for

## Licence and use

The speech and translation models are licensed for **non-commercial use** (CC BY-NC 4.0); OpenVoice has the MIT licence. The recordings of the demo are from FLEURS (CC BY 4.0). No open-source licence is granted for the code of this repository.

Use only your own voice, or that of someone who agreed.

## Author

Kathan Zula (B23CM1063) · GitHub [@kathanCodes](https://github.com/kathanCodes)
