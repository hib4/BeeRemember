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
| 2026-12-06 | Common Voice Scripted Speech 27.0 Indonesian is downloaded by hand from Mozilla Data Collective (MDC) and uploaded to Drive; the notebook only checks the archive (cell 9b), it does not download it | Hiba's choice. MDC needs an account and acceptance of the dataset terms before download. Manual steps are below; the SHA-256 recorded by cell 9b identifies the exact file | Hiba |
| 2026-12-06 | TITML-IDN is not used | Its NII page says "For research purpose only" and it ships on 1 DVD through an application. Common Voice (CC0-1.0) and FLEURS (CC-BY-4.0) are enough for Phase 2 | Agent, Hiba to confirm |
| 2026-12-06 | Text normalization frozen (`eval/normalization.md`, `eval/scripts/normalize.py`): lowercase, punctuation removed except word-internal hyphen/apostrophe, numbers to Indonesian words, fillers removed, false starts removed, repeats kept, fixed abbreviation map, `[...]`/`(...)` tags removed | Same rules for every model and condition; fillers removed because Whisper drops them and they do not matter to the user | Hiba |
| 2026-12-06 | Evaluation test set: the public ASR-IndoCSC corpus (MagicHub) instead of self-recorded interviews. Evaluation only, never training | Hiba cannot record consented interviews. ASR-IndoCSC is the closest free match found: real spontaneous two-person Indonesian conversation recorded on a phone indoors, and not part of Common Voice or FLEURS. Costs: no real FGD or code-mixed test data (those conditions are reported as not run); the noise condition will be simulated by mixing noise in; fewer speakers than planned | Hiba |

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
| Common Voice Scripted Speech 27.0 Indonesian (`cv-corpus-27.0-2026-09-11/id`) | Drive `datasets/common_voice_id` (manual upload) | MDC dataset `cmu5wcato00cknq07yjnu14e0`; archive SHA-256 `d25a6b734ed0e317515eb1264fa03a925a4638aa12f275abb31637e8504d28fa` | 1,531,290,920 bytes (1.4 GiB) | CC0-1.0 | OK (cell 9b) |

## Common Voice Scripted Speech 27.0 Indonesian

Read from the MDC page https://mozilladatacollective.com/datasets/cmu5wcato00cknq07yjnu14e0 on 2026-12-06. These are the listing's own numbers, not our measurements; our counts come from cell 9b.

- Title: "Common Voice Scripted Speech 27.0 - Indonesian". Steward: Mozilla Common Voice. Release date on the page: 9/17/2026.
- License: Creative Commons Zero v1.0 Universal (CC0-1.0).
- Terms on the page: "It is forbidden to attempt to determine the identity of speakers in the Common Voice datasets." "It is forbidden to re-host or re-share this dataset." So the Drive folder stays private and the data is never put in this repo or shared.
- Listing: 60923 clips, 67.53 hours (34.25 hours validated), 678 speakers, MP3, file `common-voice-scripted-speech-27-0-indone-27d20112.tar.gz`, 1.43 GB.

How to download it again (manual, no command, by choice):
1. Sign in at https://mozilladatacollective.com and open the dataset page above.
2. Accept the dataset terms and click Download.
3. Upload the `.tar.gz` unchanged to Drive `MyDrive/BeeRemember/datasets/common_voice_id/` (the only `.tar.gz` there).
4. Run cells 1, 2, 4, 9b, 10 and 11 of `model/train/00_colab_setup.ipynb`. Cell 9b must print `[CV] OK`, and its SHA-256 must match the one recorded here.

Our check (cell 9b of `model/train/00_colab_setup.ipynb`, run in Colab on 2026-12-06; output read from the notebook the user saved locally). Hours are summed from the archive's `clip_durations.tsv`.

- Archive: `Common Voice Scripted Speech 27.0 - Indonesian.tar.gz`, 1,531,290,920 bytes, SHA-256 `d25a6b734ed0e317515eb1264fa03a925a4638aa12f275abb31637e8504d28fa`.
- 60,935 archive members, 60,923 mp3 files (matches the listing's 60923 clips). No unsafe member names. Corpus folder `cv-corpus-27.0-2026-09-11/id/`.
- No rows without an mp3 or without a duration, in any split.
- Speakers shared between splits: train-dev 0, train-test 0, dev-test 0.

| Split | Rows | Speakers | Hours |
|---|---|---|---|
| train | 4,999 | 4 | 7.73 |
| dev | 3,497 | 44 | 4.03 |
| test | 3,711 | 419 | 4.27 |
| validated | 30,901 | 470 | 36.40 |
| invalidated | 2,835 | 192 | 2.76 |
| other | 27,187 | 488 | 28.37 |

Notes for Phase 2 (observations, nothing decided yet):
- validated + invalidated + other = 67.53 h, the same as the listing's total. Our validated sum (36.40 h) is higher than the listing's "34.25 hours validated"; the reason is not known.
- The official `train` split has only 4 speakers (7.73 h). Training on it alone would give little speaker variety. The validated clips of speakers not in dev or test are a possible larger training set; decide and record this in Phase 2.

## TITML-IDN (not used)

Read from https://research.nii.ac.jp/src/en/TITML-IDN.html on 2026-12-06: Licensing "For research purpose only", "No fee", distribution media "1 DVD", 20 speakers, 16 kHz WAV, DOI 10.32130/src.TITML-IDN. The application process is on the page's "Obtaining" link (not read). Not needed while Common Voice and FLEURS are available.

## ASR-IndoCSC (evaluation test set, never used for training)

Read from the MagicHub page https://magichub.com/datasets/indonesian-conversational-speech-corpus/ on 2026-12-06. These are the page's own numbers; our counts come from notebook cell 9c.

- Title: "ASR-IndoCSC: An Indonesian Conversational Speech Corpus". Publisher: Magic Data Technology (MagicHub).
- License: the page says "This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License" and also shows the label "Magic Data open-source license". Non-commercial use only; adapted audio (for example noise-mixed copies) is not shared with anyone, and the data is never put in this repo.
- Page: 4.54 hours, "seven conversations between two pairs of speakers", spontaneous themed conversation, recorded on mobile, indoor, 16 kHz 16-bit mono WAV with UTF-8 TXT transcripts, 322 MB. Sign-in needed to download.
- cahya/whisper-small-id: its card says it was trained on "Magic Data" without naming the set. Its ASR-IndoCSC score may be unfairly high; say so next to its numbers.

How to download it again (manual):
1. Sign in at https://magichub.com and open the page above.
2. Download the zip and upload it unchanged to Drive `MyDrive/BeeRemember/datasets/indocsc/` (the only `.zip` there). The uploaded file is `Indonesian_Conversational_Speech_Corpus.zip`.
3. Run cells 1, 2, 4, 9c, 10 and 11 of `model/train/00_colab_setup.ipynb`. Cell 9c must print `[IndoCSC] OK`, and its SHA-256 must match the one recorded here.

Our check (cell 9c of `model/train/00_colab_setup.ipynb`, run in Colab on 2026-12-06; output read from the notebook the user saved locally): `[IndoCSC] OK`.

- Archive: `Indonesian_Conversational_Speech_Corpus.zip`, 337,407,463 bytes, SHA-256 `eea4e68ed3200c3d28c875844cf6adf41b6477c3a49834487fcb6a889eb25013`.
- 31 files: 14 WAV, 14 TXT transcripts (one per WAV, none missing), plus `README.txt`, `SPKINFO.txt`, `AUDIOINFO.txt`. All WAV files are 16000 Hz, 1 channel, 16 bit.
- Each conversation has **two WAV files, one per speaker** (`GroupID_ConversationID_0_SpeakerID.wav`). 14 files = 7 conversations (5 of about 20.2 min, 2 of about 23.3 min). Sum of all WAV durations: 4.91 h; actual conversation time is about half of that (about 2.5 h, from the per-file minutes). The page's 4.54 h is lower than 4.91 h; the reason is not known (perhaps only transcribed speech is counted).
- 4 speakers (2 pairs), listed in `SPKINFO.txt` as aged 21 to 25, all from Solo, Central Java, recorded on OPPO A9 and HUAWEI P9 phones. Topics in `AUDIOINFO.txt` include Family, Food and Movies/TV.
- Transcript format: one line per segment, `[start,end]<TAB>SPEAKER_ID<TAB>gender<TAB>text`, times in seconds. The first sample lines show informal speech with some Javanese words, so it is not purely standard Indonesian.
- `README.txt` in the archive: "the data are for your personal and non-commercial use. No part of the data may be distributed or reproduced in any form or any means without permission from the copyright holder." This is stricter than the page's CC BY-NC-ND label: do not quote its transcripts in results files or the report without checking first (see open questions).
- Notes for Phase 4: score each speaker's WAV against its own TXT, segment by segment, using the timestamps. Only 4 young speakers from one city, so results say little about other accents; state this as a limitation.

## Open questions

- ASR-IndoCSC: may the report quote short transcript examples for error analysis? Its README forbids reproducing any part without permission (open@magicdatatech.com). Until answered, describe errors without quoting its text.
- Noise source for the Phase 4 noise condition (and its license).
- cahya/whisper-small-id: the card says only "cc" with no version. Fine for a private comparison; check before quoting its outputs in the report.
- Test phone: brand, RAM, chipset.
- Where to recruit 5+ target users.
