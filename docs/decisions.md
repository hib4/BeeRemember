# Decision log

One entry per decision, newest at the bottom. Agents: read this before changing any technology choice, and add an entry when you make one.

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| 2026-12-05 | Flutter | Chosen for the app | Hiba |
| 2026-12-05 | Android first, iOS only if time allows | One platform is enough for the brief within one term | Proposed, Hiba to confirm |
| 2026-12-05 | whisper.cpp for on-device ASR | Runs locally on phones, supports quantized Whisper models | Concept doc |
| 2026-12-05 | Fine-tune openai/whisper-small on Indonesian, whisper-base as fallback | Small Whisper models are weak on Indonesian without fine-tuning | Hiba |
| 2026-12-05 | Manual speaker buttons, no diarization | Diarization is too heavy for the phone and the timeline | Proposed, Hiba to confirm |
| 2026-12-06 | Use FLEURS `id_id` in its Parquet form (`parquet-data/id_id/*`), pinned to revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | These are the files the dataset card's `id_id` config points to; they load with `datasets` without a loading script, and pinning makes reruns identical | Hiba (approved plan) |
| 2026-12-06 | Download only safetensors weights for openai/whisper-small and whisper-base (skip duplicate `pytorch_model.bin`, TF and Flax files) | Same weights in other formats; saves about 3 GB of Drive space | Hiba (approved plan) |
| 2026-12-06 | cahya/whisper-small-id kept for comparison only, never as our model | Its model card says it was fine-tuned on Common Voice, Magic Data, TITML and google/fleurs, so its scores on FLEURS or Common Voice test data are not a fair comparison | Hiba (approved plan) |

## Downloaded sources

Downloaded with `model/train/00_colab_setup.ipynb` in Colab to Google Drive `MyDrive/BeeRemember/`. Summary output received 2026-12-06. The exact run date, library versions and per-file byte counts are in `MyDrive/BeeRemember/datasets/README.md` and in each folder's `.download_record.json` on Drive. Sizes below are as printed by that run (binary units). Licenses were checked on each page on 2026-12-06 and read again from the Hub card metadata during the run.

| Item | Location | Revision / commit | Size (run output) | License | Status |
|---|---|---|---|---|---|
| google/fleurs `id_id` (Parquet + card) | Drive `datasets/fleurs_id` | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | 2.7 GiB | CC-BY-4.0 | OK |
| openai/whisper-small | Drive `models/whisper-small` | `973afd24965f72e36ca33b3055d56a652f456b4d` | 926.4 MiB | Apache-2.0 | OK |
| openai/whisper-base | Drive `models/whisper-base` | `e37978b90ca9030d5170a5c07aadb050351a65bb` | 281.1 MiB | Apache-2.0 | OK |
| cahya/whisper-small-id (comparison only) | Drive `models/cahya-whisper-small-id` | `fe26a483c5856c771264e35c96e65fb64e39ca46` | 924.2 MiB | "cc" on the card, version not stated | OK |
| ggml-org/whisper.cpp | Colab `/content/whisper.cpp` (not persistent) | `197887742188b0ca0368e350b6815e57a80e1375` | 50.6 MiB | MIT | OK |
| snakers4/silero-vad | Colab `/content/silero-vad` (not persistent) | `446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4` | 40.0 MiB | MIT (LICENSE file; the README badge text says CC BY-NC) | OK |
| Common Voice Indonesian | Drive `datasets/common_voice_id` (manual upload) | not recorded | not recorded | not recorded | not downloaded by the notebook |

## Open questions

- Can Common Voice Indonesian be downloaded from Mozilla Data Collective? License?
- TITML-IDN license, if used as fallback.
- cahya/whisper-small-id: the card says only "cc" with no version. Fine for a private comparison; check before quoting its outputs in the report.
- Does the lecturer accept a fine-tuned third-party model as a "local model"?
- Test phone: brand, RAM, chipset.
- Where to recruit 5+ target users.
