# TransVoice-LRL: Speech Translation for Low-Resource Languages that Keeps the Speaker's Voice

**Project report** · Kathan Zula (B23CM1063) · January 2027

## Abstract

Assamese and Odia have about 53 million native speakers, but even SeamlessM4T, a well-known open speech translator, can't speak them. This project connects published networks for recognition, translation and speech synthesis into a system that translates between these languages and Hindi, in the voice of the person who spoke. It was measured on 250 parallel sentences in four directions. A language model of letters, which learns from Wikipedia in seconds, removes 33 to 37 % of the wrong words. The cascade is better than SeamlessM4T medium in every direction (by 2.0 to 8.3 points of chrF++). Translating eight transcripts instead of one and letting the results vote, the idea that the project started with, brings nothing beyond a vote over translations of a single transcript. The speaker's voice survives: with only the recording itself as a sample, its similarity to the speaker rises from about 0.1 to 0.38. This costs little clarity in Hindi, but a noticeable amount in Assamese. An inaudible watermark is found in 99.8 % of the files after compression as in messengers, without a false alarm in 750 real recordings.

## 1 Introduction

### 1.1 Background

Assamese and Odia are official languages of India with about 15 and 38 million native speakers (Census of India, 2011). For speech technology they are *low-resource languages*: there are few recordings, little text, and often no finished product. SeamlessM4T, a well-known open model for speech translation, shows the gap. It understands both languages and writes translations into them, but it can speak only 35 languages, and these two are not among them [1].

The usual alternative is a cascade: a recogniser writes down what was said, a translator translates the text, and a synthesiser reads it aloud. Each part exists for hundreds of languages [2, 3]. A cascade has two well-known weaknesses:

1. **Errors multiply.** The translator takes every misheard word at face value, although the recogniser "knew" how unsure it was.
2. **The person disappears.** Every speaker ends up with the same synthetic voice.

### 1.2 Objectives

This project builds such a cascade for Assamese, Odia and Hindi, and asks three questions:

- **Q1.** How much meaning is lost at each step, and how much of it can be won back *without training a neural network*?
- **Q2.** Can the translation be spoken in the speaker's own voice if the only sample of this voice is the recording itself? What does that cost in clarity?
- **Q3.** Can speech in a real person's voice be marked so that it stays recognisable as synthetic?

### 1.3 Scope

The neural networks are published models. What is written from scratch is everything between and around them: the language model, the search, the vote, the measures, and the watermark. Two networks, the voice converter and the speaker encoder that judges it, were written anew in PyTorch and load the published weights. Translation is measured in four directions: Assamese and Odia into Hindi, and back.

The project is for research. The speech models are licensed for non-commercial use only.

## 2 System Overview

```mermaid
flowchart LR
    A["Recording"] --> B["Recogniser<br/>MMS, 1 billion weights"]
    B -->|"letter probabilities"| C["Beam search"]
    L["Language model<br/>learned from Wikipedia"] --> C
    C -->|"8 transcripts"| D["Translator<br/>NLLB-200"]
    D -->|"32 translations"| E["Vote"]
    E --> F["Numbers to words"] --> G["Synthesiser<br/>MMS voice"]
    G --> H["Voice converter<br/>reversible flow"]
    A -->|"sample of the voice"| H
    H --> I["Watermark"] --> J["Translation in<br/>the speaker's voice"]
```

*Figure 1. The path of a recording through the system.*

### 2.1 Listening

The recogniser of Meta's MMS project [2] is a wav2vec 2.0 network that gives, for every 20 ms of sound, a probability for each letter and for "no new letter" (the blank). Many paths through this table spell the same text, and the probability of a text is the sum over all of them (CTC [4]). Reading off the most probable letter at every step is fast, but ignores all alternatives and knows nothing about the language.

This project searches for the text $s$ that maximises

$$\log P_{\text{CTC}}(s \mid x) + \alpha \log P_{\text{LM}}(s) + \beta \, |s|$$

with a prefix beam search [5]: it extends the 64 most promising beginnings step by step and adds up the paths that lead to the same one. $P_{\text{LM}}$ is a language model of letters, and $\beta$ makes up for its preference for short texts.

**The language model** predicts each letter from the six before it. It is an n-gram model with modified Kneser–Ney smoothing [6, 7], the strongest classical method:

$$P(c \mid h) = \frac{\max(a(hc) - D, 0)}{a(h)} + \gamma(h) \, P(c \mid h')$$

Here $a$ counts how often a sequence occurs (for shorter contexts: in how many different contexts it occurs), $D$ is a discount estimated from the counts, $h'$ is the context without its first letter, and $\gamma(h)$ hands on the mass that was discounted. Letters instead of words were chosen because these languages form words by joining endings, so a small text never contains all of them.

Each sequence is stored as one 64-bit integer. Counting becomes sorting, and all continuations of a context are neighbours in memory. NumPy trains the model on 32 million letters in about six seconds.

### 2.2 Translating

NLLB-200 [3] (600 million weights, run with 8-bit numbers in CTranslate2) translates not one but the eight best transcripts $s_i$, each into four versions $y_{ij}$. Each version is a guess with the probability $p_{ij} \propto P(s_i \mid x)^{1/T_1} P(y_{ij} \mid s_i)^{1/T_2}$. The winner is the version that agrees most with all others:

$$\hat{y} = \arg\max_{y} \sum_{i,j} p_{ij} \; \text{chrF}(y, y_{ij})$$

This is *minimum Bayes risk* decoding [8, 9], applied to the uncertainty of the recogniser: a word that only one transcript contains finds little support. That recognition and translation should be decided together is an old idea [10]; here it needs neither a common model nor any training.

### 2.3 Speaking

The MMS voices [2] are VITS networks [11], one for each language. They know hardly any digits and no Latin letters, and skip both *without a warning*: "in 1945" is spoken as "in". About a fifth of the test sentences contain digits. So numbers, signs and abbreviations are written out as words first.

### 2.4 Changing the voice

The tone colour converter of OpenVoice [12] turns the sound into a sequence $z$, sends it through a *normalising flow* $f$ (a network that can be inverted exactly), and turns it back into sound with a HiFi-GAN decoder [13]:

$$z_{\text{new}} = f^{-1}_{\text{speaker}}\big(f_{\text{synthetic}}(z)\big)$$

Forwards, the flow takes the synthetic voice out. Backwards, it puts the speaker's voice in. Both voices are described by 256 numbers that another small network reads from a sample. The language doesn't matter, so the sample can be the recording that is being translated.

Both sounds must have a normal loudness: at the level of the quietest test recordings, the conversion fails. The converter was trained on sound up to 11 kHz, but the synthesisers stop at 8 kHz, so the empty band is filled with a quiet mirror image of the band below it. Section 6.4 shows that this makes no measurable difference.

### 2.5 The watermark

The sound is divided into cells of 20 ms × 200 Hz. A key decides for each cell whether it becomes 0.8 dB louder or softer (*spread spectrum* [14]). To find the mark, the loudness $c$ of every cell is compared with its neighbours in time and frequency, which removes most of what the speech itself does, and correlated with the signs $p$ of the key:

$$e = \max_{\text{shift}} \frac{\sum_k c_k \, p_{k + \text{shift}}}{\sqrt{\sum_k c_k^2}}$$

If the signs have nothing to do with the sound, each term under the maximum has a standard normal distribution. So the chance of a false alarm is known: $e > 5.9$ happens once in a million recordings.

### 2.6 Technology

| Layer | Choice |
| ----- | ------ |
| Networks | PyTorch, Transformers, CTranslate2 |
| Algorithms | NumPy, SciPy |
| Data | FLEURS [15] (test), Wikipedia (language model) |
| Local app | Gradio |
| Demo page | HTML, CSS and JavaScript without a framework or build step |
| Quality | pytest, Ruff, Playwright, axe-core, GitHub Actions |

## 3 Features and Current Status

| Feature | Status |
| ------- | ------ |
| Translate recordings of any length between Assamese, Odia and Hindi | Works, measured |
| Maithili, Awadhi, Chhattisgarhi, Magahi | Offered, not measured |
| Speaker's voice or standard voice | Works, measured |
| Watermark, and a check on the command line and in the browser | Works, measured |
| Local app with a microphone | Works |
| Demo page with twelve examples | Works, tested on desktop and phone |
| Training the recogniser's adapter on a graphics card | Written and tested with a tiny network; **not yet run with the real one** |
| Evaluation that anyone can repeat on GitHub | Works, 15 jobs, 5 hours |

## 4 Issues Identified and Resolutions

| Issue | Consequence | Resolution |
| ----- | ----------- | ---------- |
| The synthetic voices skip digits and Latin letters without a warning. | 14 to 18 % of the translated sentences contain digits and would lose them. | Numbers, signs and abbreviations are written as words. 0.2 % of the letters are still unknown. |
| Many Assamese texts end a sentence with a currency sign (U+09F7) that looks like a full stop. | It counted as a letter. | Lookalikes are replaced before any other step. |
| The translator needed 3 s per sentence. | Comparing 32 versions was not practical. | 8-bit numbers in CTranslate2: 0.36 s at the same quality. |
| The pipeline turned the speech down to the level of quiet recordings before it changed the voice. | The voice was hardly reached, and the experiments didn't show it because they took another path. | Everything is brought to a normal loudness, and both use the same code. |
| The first watermark was found in only 8 of 36 files. | Useless as a safeguard. | Smaller cells, and a comparison with neighbouring bands, which tripled the evidence. |
| "Another reader of the same sentence" was often the same person, although FLEURS describes different readers. | The reference for strangers was wrong. | Voices are compared with all recordings instead (section 6.4). |

## 5 Industry Expectations and Improvements Implemented

| Expectation | Implementation |
| ----------- | -------------- |
| Reproducible results | Fixed versions of all models, data and libraries; fixed random numbers; the tables and figures are made from one file |
| Checked against references | Language model against the textbook formula, beam search against all possible paths, error rates against jiwer, chrF++ against sacreBLEU, speaker encoder against SpeechBrain |
| No tuning on test data | All settings were chosen on 123 separate sentences |
| Uncertainty | 95 % intervals from redrawn sentences for every result |
| Responsible use | The voice always comes from the recording itself, every output carries a watermark, and the demo labels synthetic speech |
| Runs without special hardware | No graphics card; about as long as the recording lasts |
| Automatic checks | Lint, 97 Python tests, 8 JavaScript tests and 14 browser tests on every push |

## 6 Testing and Evaluation

### 6.1 Setup

FLEURS [15] contains the same sentences, translated by people and read aloud, in all three languages. The test uses the 250 test sentences that exist in each of them, with one recording per sentence and language (about 50 minutes each). Another 123 sentences served to choose the settings. Brackets show 95 % intervals. Numbers are compared as words, because that is what was said.

### 6.2 Listening

![Wrong words before and after the language model, for each language](../reports/figures/listening.svg)

<!-- table:listening -->

| Wrong words in % | Assamese | Hindi | Odia |
| --- | ---: | ---: | ---: |
| Recogniser alone | 33.8 (31.9–35.7) | 21.3 (19.8–22.6) | 38.0 (35.8–40.1) |
| … with beam search | 33.7 (31.8–35.7) | 21.3 (19.8–22.8) | 38.0 (35.7–40.1) |
| **… and language model** | **21.4 (19.7–23.1)** | **14.4 (13.0–15.5)** | **25.3 (23.4–27.2)** |

<!-- /table -->

The beam search alone changes nothing. Together with the language model it removes a third of the wrong words in all three languages. None of the test sentences occurs in the text that the model learned from.

The text need not be large. A million letters, about 500 pages, give two thirds of the effect. With 100,000 letters the model still helps in Assamese and Odia, but no longer in Hindi. So the method is open to languages with a small Wikipedia.

![Wrong letters against the amount of text, one line for each language](../reports/figures/text_needed.svg)

<!-- table:letters -->

| Wrong letters in % | Recogniser alone | Beam search | Language model | Best of 8 |
| --- | ---: | ---: | ---: | ---: |
| Assamese | 9.0 (8.3–9.6) | 8.9 (8.3–9.6) | 6.1 (5.5–6.7) | 5.0 |
| Hindi | 6.9 (6.2–7.5) | 6.9 (6.2–7.5) | 5.2 (4.5–5.8) | 4.0 |
| Odia | 9.8 (9.0–10.7) | 9.8 (8.9–10.7) | 6.8 (6.0–7.6) | 5.8 |

<!-- /table -->

The last column is the best of the eight transcripts, chosen by someone who knows the answer. It shows how much a better choice could still win: about a fifth of the remaining errors.

### 6.3 Translating

chrF++ [16] measures from 0 to 100 how much of the letter and word sequences agree with the translation made by a person.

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

<!-- table:gains -->

| Difference in chrF++ | Assamese → Hindi | Odia → Hindi | Hindi → Assamese | Hindi → Odia |
| --- | ---: | ---: | ---: | ---: |
| Language model instead of the recogniser alone | +2.1 (+1.4 to +2.9) | +2.6 (+1.8 to +3.4) | +1.0 (+0.3 to +1.7) | +0.9 (+0.1 to +1.6) |
| Vote instead of the best translation | +0.6 (+0.1 to +1.1) | +0.4 (−0.1 to +0.8) | −0.4 (−1.3 to +0.4) | +0.9 (+0.2 to +1.7) |
| Vote over 8 transcripts instead of one | −0.1 (−0.7 to +0.4) | −0.3 (−0.8 to +0.2) | −0.6 (−1.5 to +0.1) | +0.3 (−0.4 to +1.1) |
| Still lost compared with the written sentence | +2.7 (+1.8 to +3.6) | +3.4 (+2.3 to +4.5) | +2.4 (+1.4 to +3.4) | +2.7 (+1.7 to +3.7) |
| This cascade instead of SeamlessM4T medium | +6.6 (+5.5 to +7.8) | +8.3 (+7.1 to +9.4) | +2.0 (+0.6 to +3.4) | +5.1 (+4.0 to +6.3) |

<!-- /table -->

- **Recognition errors cost 3 to 6 points, and the language model wins 1 to 3 of them back.** The larger part of the distance to a perfect result is the translator's: even the written sentence reaches only 37 to 48 points.
- **The vote helps little, and not for the expected reason.** It gains up to 0.9 points and loses 0.4 in one direction. Above all, voting over eight transcripts is *not* better than voting over the same number of translations of one transcript. The uncertainty of the recogniser, which was the reason for the vote, carries no usable information here. Probably the transcripts differ too little, and the translator smooths small errors by itself.
- **The cascade beats the single network** SeamlessM4T medium in all directions. It is also larger (1.6 against 1.2 billion weights), and newer versions of SeamlessM4T are stronger than the one that fits on the computers used here.

![chrF++ after each step, for the four directions](../reports/figures/meaning.svg)

### 6.4 Speaking

An independent network, ECAPA-TDNN [17], judges whose voice it is. It was not used for the conversion.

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

![Similarity to the speaker of strangers, the standard voice, the converted voice and the speaker](../reports/figures/voices.svg)

- **The voice is carried over.** The similarity rises from about 0.1 to 0.35–0.40. In 60 to 90 % of the cases, the most similar of the 250 recordings belongs to the right person, against 7 to 36 % with the standard voice. (FLEURS has few speakers, so a random guess is often right as well. And it doesn't name them: two recordings count as the same person if their similarity is above 0.5. In Odia, where all voices are similar, this border is not sharp.)
- **It is not a perfect copy.** Two halves of the same recording reach 0.71 to 0.78.
- **Clarity is the price.** In Hindi, 1.5 to 2.1 more letters in 100 are misunderstood; in Assamese 7.3.
- **Two to four seconds of the voice are almost enough.** On the 120 development sentences, 2 s reach a similarity of 0.32, 4 s 0.38 and 8 s 0.41.
- **Exaggerating the voice doesn't help:** it costs clarity and brings hardly any similarity. Filling the empty upper band has no measurable effect.

![Wrong letters against similarity for four strengths of the voice](../reports/figures/trade_off.svg)

### 6.5 The watermark

<!-- table:watermark -->

| What happened to the file | Mark found, in % | Evidence (5.9 is enough) |
| --- | ---: | ---: |
| Nothing | 99.9 | 15.5 |
| Opus, as in messengers | 99.8 | 12.7 |
| MP3 | 99.9 | 14.2 |
| Telephone quality (8,000 samples per second) | 99.9 | 13.0 |
| First 1.3 seconds cut off | 99.4 | 13.3 |
| Noise, 20 dB below the speech | 73.3 | 7.0 |
| Played 2 % faster | 0.0 | 2.5 |

<!-- /table -->

There was no false alarm in the 750 real recordings. Playing the sound 2 % faster removes the mark, and loud noise weakens it.

## 7 Deployment

The demo page is static and runs on Vercel's free plan: https://kathan-transvoice.vercel.app. It plays examples that were made in advance; the check for the watermark runs in the browser, and no file is uploaded. The full system needs about 6 GB of memory, more than free servers offer. So it runs locally, on the command line or as a small web app (see [SETUP.md](../SETUP.md)).

## 8 Limitations and Future Work

- **No person has judged the results.** All measures are automatic. "Understood" means understood by a recogniser, from the same family as the synthetic voices. Native speakers should rate clarity, correctness and voice before anyone relies on the system.
- **Read speech only.** FLEURS consists of sentences from encyclopedias and news, read aloud. Conversations, dialects and noisy places are harder.
- **The emotion gets lost.** The voice converter keeps the melody of the synthetic voice, not that of the speaker.
- **The watermark is no protection against attackers** who know the key or change the speed.
- **Next steps:** train the recogniser's adapters (the notebook is ready), give the language model more text, search for the mark at different speeds, and use a larger translator, which has the most to gain.

## References

1. Seamless Communication, L. Barrault, Y.-A. Chung, M. C. Meglioli et al. SeamlessM4T: Massively Multilingual & Multimodal Machine Translation. [arXiv:2308.11596](https://arxiv.org/abs/2308.11596), 2023.
2. V. Pratap, A. Tjandra, B. Shi, P. Tomasello et al. Scaling Speech Technology to 1,000+ Languages. [arXiv:2305.13516](https://arxiv.org/abs/2305.13516), 2023.
3. NLLB Team. Scaling neural machine translation to 200 languages. *Nature* 630, 841–846, 2024. [doi:10.1038/s41586-024-07335-x](https://doi.org/10.1038/s41586-024-07335-x)
4. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. *ICML*, 369–376, 2006. [doi:10.1145/1143844.1143891](https://doi.org/10.1145/1143844.1143891)
5. A. Y. Hannun, A. L. Maas, D. Jurafsky, A. Y. Ng. First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs. [arXiv:1408.2873](https://arxiv.org/abs/1408.2873), 2014.
6. R. Kneser, H. Ney. Improved backing-off for M-gram language modeling. *ICASSP* 1, 181–184, 1995. [doi:10.1109/icassp.1995.479394](https://doi.org/10.1109/icassp.1995.479394)
7. S. F. Chen, J. Goodman. An empirical study of smoothing techniques for language modeling. *Computer Speech & Language* 13(4), 359–393, 1999. [doi:10.1006/csla.1999.0128](https://doi.org/10.1006/csla.1999.0128)
8. S. Kumar, W. Byrne. Minimum Bayes-Risk Decoding for Statistical Machine Translation. *HLT-NAACL*, 169–176, 2004. [N04-1022](https://aclanthology.org/N04-1022/)
9. M. Freitag, D. Grangier, Q. Tan, B. Liang. High Quality Rather than High Model Probability: Minimum Bayes Risk Decoding with Neural Metrics. *TACL* 10, 811–825, 2022. [doi:10.1162/tacl_a_00491](https://doi.org/10.1162/tacl_a_00491)
10. H. Ney. Speech translation: coupling of recognition and translation. *ICASSP*, 517–520, 1999. [doi:10.1109/icassp.1999.758176](https://doi.org/10.1109/icassp.1999.758176)
11. J. Kim, J. Kong, J. Son. Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech. *ICML*, 2021. [arXiv:2106.06103](https://arxiv.org/abs/2106.06103)
12. Z. Qin, W. Zhao, X. Yu, X. Sun. OpenVoice: Versatile Instant Voice Cloning. [arXiv:2312.01479](https://arxiv.org/abs/2312.01479), 2023.
13. J. Kong, J. Kim, J. Bae. HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis. *NeurIPS*, 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
14. D. Kirovski, H. S. Malvar. Spread-spectrum watermarking of audio signals. *IEEE Transactions on Signal Processing* 51(4), 1020–1033, 2003. [doi:10.1109/tsp.2003.809384](https://doi.org/10.1109/tsp.2003.809384)
15. A. Conneau, M. Ma, S. Khanuja, Y. Zhang et al. FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech. *IEEE SLT*, 798–805, 2023. [doi:10.1109/slt54892.2023.10023141](https://doi.org/10.1109/slt54892.2023.10023141)
16. M. Popović. chrF++: words helping character n-grams. *WMT*, 612–618, 2017. [doi:10.18653/v1/w17-4770](https://doi.org/10.18653/v1/w17-4770)
17. B. Desplanques, J. Thienpondt, K. Demuynck. ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification. *Interspeech*, 3830–3834, 2020. [doi:10.21437/interspeech.2020-2650](https://doi.org/10.21437/interspeech.2020-2650)
