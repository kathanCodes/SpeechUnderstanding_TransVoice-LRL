# Model card: TransVoice-LRL

## What it is

A chain of published networks that translates speech between Hindi and Assamese or Odia, and keeps the speaker's voice.

| Step | Model | Licence |
| ---- | ----- | ------- |
| Recogniser | [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) | CC BY-NC 4.0 |
| Language model | own, learned from Wikipedia | text: CC BY-SA |
| Translator | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC BY-NC 4.0 |
| Synthesiser | [facebook/mms-tts-*](https://huggingface.co/facebook/mms-tts) | CC BY-NC 4.0 |
| Voice converter | [myshell-ai/OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) | MIT |

## Intended use

Research, teaching and trying out. The voice is always taken from the recording that is translated.

**Not intended for**

- speaking in someone's name without their consent, or deceiving anyone;
- medical, legal or other important conversations: many translations contain errors;
- commercial use, which the licences of the models exclude.

## Quality

Tested with 250 read sentences of FLEURS for each direction (95 % intervals in brackets).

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

## Known limits

- Conversations, dialects and noise were not tested. Neither were Maithili, Awadhi, Chhattisgarhi and Magahi.
- The speaker's voice makes the speech less clear, most of all in Assamese.
- FLEURS has few speakers per language. Nearly all Odia recordings are of women, so nothing is known about men's voices there.
- No person has rated the results.

## Safeguards

All synthetic speech carries an inaudible mark. `transvoice check` and the [demo page](https://kathan-transvoice.vercel.app) find it.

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

The mark of the default key is public. It is no protection against someone who wants to remove it.
