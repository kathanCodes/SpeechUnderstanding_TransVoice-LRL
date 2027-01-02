# Setup

How to install, run, test and deploy the project. For an overview, see the [README](README.md).

## Requirements

| Tool | Version | Needed for |
| ---- | ------- | ---------- |
| Python | 3.12+ | everything except the demo page (3.12 and 3.14 tested in CI) |
| Node.js | 20+ | only to run or test the demo page on your computer |

| Resource | For translating | For repeating the experiments |
| -------- | --------------- | ----------------------------- |
| Memory | 8 GB | 16 GB |
| Disk | 9 GB | 20 GB |
| Graphics card | not needed | not needed |

## Install

```bash
git clone https://github.com/kathanCodes/SpeechUnderstanding_TransVoice-LRL.git
cd SpeechUnderstanding_TransVoice-LRL
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# PyTorch for the processor. Without this line you get the much larger version for graphics cards.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app]"
```

There are no accounts or keys to set up. The models are downloaded at the first use (about 7 GB, kept in `~/.cache/huggingface`).

| Optional part | What for |
| ------------- | -------- |
| `.[app]` | the local page with a microphone |
| `.[report]` | drawing the figures |
| `.[evaluate]` | the comparison with SeamlessM4T |
| `.[dev]` | tests and linting |

## Run

Run all commands in the main folder of the repository.

| Command | What it does |
| ------- | ------------ |
| `transvoice app` | opens a page on your computer: speak, and hear yourself in another language |
| `transvoice translate speech.wav --from hindi --to assamese` | translates a recording, saves `translation.wav` |
| `transvoice check translation.wav` | tells whether a recording carries the watermark |
| `transvoice --help` | lists all commands; `transvoice translate --help` lists the options of one |

Recordings can be `.wav`, `.flac`, `.mp3` or `.ogg` files of any length. Long ones are cut at pauses.

The first translation takes some minutes longer than the next ones: the models are downloaded, the translator is converted to 8-bit numbers, and the language model is learned from Wikipedia. After that, a recording takes about as long as it lasts, plus half a minute for loading.

**Languages.** Assamese, Odia and Hindi were measured. Maithili, Awadhi, Chhattisgarhi and Magahi work as well, but there are no parallel recordings to measure how well.

### Environment variables

None are required.

| Variable | Meaning | Default |
| -------- | ------- | ------- |
| `TRANSVOICE_WATERMARK_KEY` | The secret pattern of the watermark. With the default, everybody can find the mark. | `transvoice` |
| `HF_HOME` | Where the downloaded models are kept. | `~/.cache/huggingface` |

### From Python

```python
from transvoice import audio
from transvoice.languages import get
from transvoice.pipeline import TransVoice

interpreter = TransVoice(get("hindi"), get("assamese"))
result = interpreter(audio.load("speech.wav"))

print(result.transcript)
print(result.translation)
audio.save("translation.mp3", result.speech())
```

### Demo page

```bash
cd web
npm start        # http://localhost:4190
```

The page is static. Any web server works, but this one also sends the security headers of `vercel.json`.

## Repeat the experiments

The evaluation takes about 20 hours of computing. The workflow [`evaluate.yml`](.github/workflows/evaluate.yml) splits it into 15 jobs, which GitHub runs for free in public repositories.

1. Fork the repository.
2. Open **Actions → Evaluate → Run workflow**. Enter `3` as the number of sentences for a quick try, or leave it empty.
3. The results arrive on the branch `evaluation-results`:

```bash
git fetch origin evaluation-results
git restore --source origin/evaluation-results --worktree runs
transvoice report --runs runs    # writes reports/metrics.json, draws the figures, fills the tables
```

Each step can also be run alone, for example `transvoice evaluate listening odia --limit 5`.

### Train the recogniser

[`notebooks/train_adapter.ipynb`](notebooks/train_adapter.ipynb) trains the adapter of one language on a free graphics card of Google Colab. The same on your own computer: `transvoice train assamese`.

## Tests

| Command (folder) | What it checks |
| ---------------- | -------------- |
| `pytest` | all methods, with tiny networks; needs no download, takes about 15 s |
| `ruff check .` | Python lint |
| `ruff format --check .` | Python formatting |
| `npm test` (`web`) | the page finds the same evidence for the watermark as the Python code |
| `npm run test:e2e` (`web`) | the page in a browser, desktop and phone, with an accessibility scan |

For the last two, run `npm ci` once. For the browser tests, run `npx playwright install chromium` once as well.

## Deployment

### Vercel (free)

The project `kathan-transvoice` publishes the folder `web` on every push to `main`. To create it from scratch: Vercel → **Add New → Project** → this repository → set **Root Directory** to `web` → **Deploy**. [`web/vercel.json`](web/vercel.json) says that there is no build step and sets the security headers.

`transvoice examples` makes the sounds and texts of the page again.

### Hugging Face Spaces

The local app also runs on a Space with the Gradio SDK, with `app_file` set to a file that calls `transvoice.app.build().launch()`. It needs 16 GB of memory. This has not been tested.

## Troubleshooting

| Symptom | Cause / fix |
| ------- | ----------- |
| The program stops without a message, or with `Killed` | The memory is full. Close other programs; translating needs about 6 GB. |
| `Format not recognised` | The sound library can't read this file type, for example `.m4a`. Convert it: `ffmpeg -i speech.m4a speech.wav`. |
| `No speech was found in this recording.` | The recording is empty or nearly silent. |
| A download stops with an error | Run the command again; finished files are kept. |
| `The app needs one more package` | `pip install -e ".[app]"` |
| The microphone doesn't work in the app | Browsers only allow it on `localhost` or `https` pages. Use the address that the command prints. |
| `The tables do not match reports/metrics.json` | Run `transvoice report` and commit the changed documents. |
| Port 7860 or 4190 is in use | `transvoice app --port 7870`, or `PORT=5000 npm start` |
| Playwright: `Executable doesn't exist` | `npx playwright install chromium` |
