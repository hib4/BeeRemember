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
| 2026-12-06 | All model work (data preparation, training, evaluation runs) runs on Colab Pro, driven from VS Code with the Google Colab extension. All datasets, prepared data, checkpoints and run logs are stored on Google Drive `MyDrive/BeeRemember/`, never in git. This replaces "free Colab or Kaggle GPU". AGENTS.md rule 1 now also allows running our own model on our own Colab runtime for training and evaluation (never an external speech-to-text API) | Hiba's choice. The Colab runtime cannot see files on the laptop, so the `.env` (HF token) is copied to Drive and each notebook carries its own code (see 2026-12-07). The extension mounts Drive with its "Colab: Mount Google Drive to Server..." command (googlecolab/colab-vscode wiki User Guide, read 2026-12-06) | Hiba |
| 2026-12-06 | Phase 2 training data: Common Voice 27.0 **validated** clips, minus every clip from a CV `dev` speaker and every clip whose sentence also appears in CV `dev`, plus FLEURS `id_id` train. Validation: CV `dev` plus FLEURS `id_id` validation. CV `test` speakers go into training. FLEURS `id_id` test is not used | The official CV `train` split has only 4 speakers (7.73 h). Our test set is ASR-IndoCSC, so CV `test` is not needed for evaluation and its 419 speakers add variety. Removing dev speakers and dev sentences keeps validation WER honest. Hours and counts are measured by `model/train/scripts/prepare.py` and recorded below after it runs | Hiba |
| 2026-12-07 | Each Colab notebook carries its own code: `model/train/scripts/build_notebooks.py` copies each script (e.g. `prepare.py`) into a notebook cell, with the script's SHA-256, which the run saves in its record. The `.py` files stay the source and are tested locally; `test_notebooks.py` fails if a notebook is out of date | The Colab runtime cannot see the laptop. Copying code to Drive by hand was rejected, and running code in the Colab kernel from Claude Code (IDE connection) did not respond. A generated cell needs no copying and cannot drift from the tested code | Hiba |
| 2026-12-07 | Phase 2 training setup (`model/train/scripts/train.py`, `configs/whisper-small.json`): starting settings from the Hugging Face Whisper fine-tuning recipe (lr 1e-5, 500 warmup steps, batch 16, 4000 steps, activation checkpointing, bf16 if the GPU supports it else fp16). Evaluate and save every 1000 steps, keep 2 checkpoints, pick the best by WER on a fixed subset of valid (300 CV dev + 300 FLEURS validation clips, seed 42). Zero-shot whisper-small is scored on the same subset first; the best checkpoint is then scored on all of valid, per source. Audio is decoded with soundfile and resampled to 16 kHz with soxr; data is read with pyarrow into a plain PyTorch Dataset (no `datasets` library) | Recipe values are a known starting point, not tuned. 1000 instead of 500 steps between saves halves the number of multi-GB checkpoint writes to Drive. soundfile/soxr avoid matching torchcodec to Colab's torch version. Pipeline checked locally with openai/whisper-tiny (revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`): 2 steps, save, resume (`test_train.py`); its numbers are not results | Agent, Hiba to confirm |
| 2026-12-07 | `precision: auto` picks bf16 only if the GPU has it in hardware (A100, L4), else fp16 (T4): `torch.cuda.is_bf16_supported(including_emulation=False)` | The first session on a Tesla T4 ran in bf16 because torch's default check also counts emulated bf16 (read in torch 2.15's source), which is much slower than fp16 on a T4. Found from the run log line `training from step 0 to 4000 (bf16, Tesla T4)`. Test: `test_auto_precision_uses_fp16_when_bf16_is_only_emulated` | Agent |
| 2026-12-07 | Phase 3 export (`model/export/scripts/export.py`): whisper.cpp pinned to release v1.9.6 (commit `96ec4d9823e9d0211944172da35f9f29134af990`) and `openai/whisper` to `86098128c0b4f24f0e2aa2994de830614b474227` (for `mel_filters.npz`). CPU-only build of `whisper-cli` and `whisper-quantize`. Files: f16 (kept for comparison), q8_0, q5_0 | v1.9.6 is the latest release (git tags, read 2026-12-07); Phase 1 had cloned an unpinned master. The quantize program is named `whisper-quantize` at this version (examples/quantize/CMakeLists.txt), not `quantize` as the README says. q8_0 and q5_0 are the types `docs/phases.md` names; the phone test (Phase 5) decides which one the app uses | Agent, Hiba to confirm |
| 2026-12-07 | The converter gets `vocab.json` and `added_tokens.json` from the base model `models/whisper-small` | `convert-h5-to-ggml.py` reads both, but transformers 5 saves only `tokenizer.json` (seen in the Phase 2 smoke-run output). Fine-tuning does not change the tokenizer; `export.py` refuses to stage unless the fine-tuned `tokenizer.json` has the same vocab and added-token ids (`same_tokenizer`, tested) | Agent |
| 2026-12-07 | whisper.cpp is run with `-sns` (suppress non-speech tokens) and greedy decoding in the conversion check | transformers suppresses tokens like `[MUSIC]` through `generation_config.suppress_tokens`; without `-sns`, whisper.cpp printed bracket tokens in the smoke test. The same setting should be used in the app (Phase 6) | Agent |
| 2026-12-07 | Phase 4 plan. Models on ASR-IndoCSC: whisper-base (baseline), whisper-small zero-shot, whisper-small-id-v1 (transformers, unquantized), its q8_0 and q5_0 ggml files (whisper.cpp), and cahya/whisper-small-id (comparison only). Conditions: clean, and DEMAND `PCAFETER` cafeteria noise (16 kHz, Zenodo record 1227121, CC BY-SA 3.0) mixed in at 10 dB and 0 dB SNR. whisper.cpp runs as a CUDA build on the Colab T4 for the full test set; a CPU run on a fixed 50-segment subset checks that CPU and GPU give the same transcripts. Greedy decoding everywhere, language forced to Indonesian | whisper-small zero-shot shows what fine-tuning gained on the test set; both quantized files are scored so the phone gate (Phase 5) can choose with test-set numbers. cahya's card names "Magic Data" training data, so its score is reported with that warning. A cafeteria is a likely interview place, and DEMAND is a small direct download (license from the Zenodo record, read 2026-12-07); noise-mixed copies of ASR-IndoCSC stay in the Colab work folder and are never shared. On Colab's 2 CPU cores whisper.cpp took about 15 s per clip in Phase 3 (761 s for 50 clips, f16), too slow for the whole test set; the phone runs the CPU code, hence the CPU check. Whisper.cpp CUDA flags (`-DGGML_CUDA=1`, `whisper-cli -ng` to turn the GPU off) read from the whisper.cpp README (v1.9.5 docs) on 2026-12-07 | Hiba |
| 2026-12-08 | cahya/whisper-small-id's ASR-IndoCSC numbers are reported only as "probably trained on this test set", never as a comparison for our model | Its clean WER is 0.8% (113 word errors in 14,056 words; under 1.1% for every speaker), while every other model is at 39.6% or above (04b run, 2026-12-07/08). Its card names "Magic Data" as training data, and ASR-IndoCSC is published by Magic Data. Near-perfect output on spontaneous conversation it never heard is not plausible. Not proven: the card does not name the set | Proposed (Claude), Hiba to confirm |
| 2026-12-08 | The whisper.cpp accuracy numbers come from the CUDA build on the T4; the phone runs the CPU code | CPU check (whisper-cli `-ng`, 50 clean segments, seed 42): 49 of 50 transcripts are identical to the GPU run for both q8_0 and q5_0, and the WER on the subset is the same (39.46%) | Planned 2026-12-07, checked 2026-12-08 |
| 2026-12-08 | Phase 4 speed numbers are Colab numbers only: RTF per run on the T4 (and on Colab's 2-core CPU for the CPU check), audio padded to 1 s included. No per-clip latency | whisper-cli transcribes all clips of a run in one call (the model loads once), so time per clip is not measured. Phone latency, RTF and RAM are measured in Phase 5 | Proposed (Claude), Hiba to confirm |
| 2026-12-08 | Phase 4 error patterns are found by fixed rules in `eval/scripts/errors.py`, not labelled by hand: no output, repetition loop, word split or joined, near miss (spelling), cross-talk from the other speaker, word never in the training text, other. Each error region gets the first pattern that fits | Hand labels would need someone to read and judge test-set transcripts, and could not be rerun. Rules can be tested on invented examples, rerun on every run, and checked: the regions must hold exactly the S/D/I of each run record. "Never in the training text" stands in for informal and Javanese words; it is a proxy, not a language label. The full error table stays on Drive (it quotes ASR-IndoCSC); only counts go into git | Proposed (Claude), Hiba to confirm |
| 2026-12-08 | Target phone: iPhone (iOS) instead of Android, for Phase 5 (go/no-go), Phase 6 (app) and Phase 7 (user testing). Still Flutter and `whisper_cpp_flutter_plus` | Hiba has no Android phone, but has an iPhone and a Mac (M4, Xcode 27.2, Flutter 3.32.5, CocoaPods). Checked 2026-12-08: `whisper_cpp_flutter_plus` 0.5.1 (pub.dev, MIT) lists iOS 14 or later, Metal and optional Core ML, live microphone transcription (`transcribeMicrophone`); it vendors whisper.cpp v1.9.2, older than our v1.9.6 ggml files, and does not say whether q5_0/q8_0 load, so Phase 5 tests that first. Apple (developer.apple.com/support/compare-memberships, read 2026-12-08): a free Apple ID can install up to 3 apps on up to 3 own devices, but the install expires after 7 days (rebuild and reinstall), and giving the app to other people needs the paid Apple Developer Program. So Phase 7 testers use Hiba's iPhone in person. Costs: the Android-first plan, and Phase 6 must be reinstalled at least every 7 days | Hiba |
| 2026-12-08 | Phase 5 (phone go/no-go gate) is skipped as a separate phase; Phase 6 starts now. Its checks move to the start of Phase 6: the first app step loads q5_0 (or q8_0) in `whisper_cpp_flutter_plus` on the iPhone, transcribes live from the microphone, and logs time to first partial, finalization delay, RTF and RAM. If it cannot keep up, the Phase 5 no-go path applies then (whisper-base or heavier quantization, repeat Phase 4 for that model) | Hiba's choice. Phase 5 numbers that are not measured are reported as "not run", never estimated. Risk: the app is designed before real-time speed on the phone is known; the only speed evidence so far is Colab's 2-core x86 CPU (RTF 7 to 9), which says nothing reliable about an iPhone with Metal | Hiba |

## Downloaded sources

Downloaded with `notebooks/01_setup.ipynb` in Colab to Google Drive `MyDrive/BeeRemember/`. Summary output received 2026-12-06. The exact run date, library versions and per-file byte counts are in `MyDrive/BeeRemember/datasets/README.md` and in each folder's `.download_record.json` on Drive. Sizes below are as printed by that run (binary units). Licenses were checked on each page on 2026-12-06 and read again from the Hub card metadata during the run.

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
4. Run cells 1, 2, 4, 9b, 10 and 11 of `notebooks/01_setup.ipynb`. Cell 9b must print `[CV] OK`, and its SHA-256 must match the one recorded here.

Our check (cell 9b of `notebooks/01_setup.ipynb`, run in Colab on 2026-12-06; output read from the notebook the user saved locally). Hours are summed from the archive's `clip_durations.tsv`.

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
- The official `train` split has only 4 speakers (7.73 h). Training on it alone would give little speaker variety. Decided 2026-12-06: train on validated minus CV dev speakers and dev sentences (see the decision table).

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
3. Run cells 1, 2, 4, 9c, 10 and 11 of `notebooks/01_setup.ipynb`. Cell 9c must print `[IndoCSC] OK`, and its SHA-256 must match the one recorded here.

Our check (cell 9c of `notebooks/01_setup.ipynb`, run in Colab on 2026-12-06; output read from the notebook the user saved locally): `[IndoCSC] OK`.

- Archive: `Indonesian_Conversational_Speech_Corpus.zip`, 337,407,463 bytes, SHA-256 `eea4e68ed3200c3d28c875844cf6adf41b6477c3a49834487fcb6a889eb25013`.
- 31 files: 14 WAV, 14 TXT transcripts (one per WAV, none missing), plus `README.txt`, `SPKINFO.txt`, `AUDIOINFO.txt`. All WAV files are 16000 Hz, 1 channel, 16 bit.
- Each conversation has **two WAV files, one per speaker** (`GroupID_ConversationID_0_SpeakerID.wav`). 14 files = 7 conversations (5 of about 20.2 min, 2 of about 23.3 min). Sum of all WAV durations: 4.91 h; actual conversation time is about half of that (about 2.5 h, from the per-file minutes). The page's 4.54 h is lower than 4.91 h; the reason is not known (perhaps only transcribed speech is counted).
- 4 speakers (2 pairs), listed in `SPKINFO.txt` as aged 21 to 25, all from Solo, Central Java, recorded on OPPO A9 and HUAWEI P9 phones. Topics in `AUDIOINFO.txt` include Family, Food and Movies/TV.
- Transcript format: one line per segment, `[start,end]<TAB>SPEAKER_ID<TAB>gender<TAB>text`, times in seconds. The first sample lines show informal speech with some Javanese words, so it is not purely standard Indonesian.
- `README.txt` in the archive: "the data are for your personal and non-commercial use. No part of the data may be distributed or reproduced in any form or any means without permission from the copyright holder." This is stricter than the page's CC BY-NC-ND label: do not quote its transcripts in results files or the report without checking first (see open questions).
- Notes for Phase 4: score each speaker's WAV against its own TXT, segment by segment, using the timestamps. Only 4 young speakers from one city, so results say little about other accents; state this as a limitation.

## Phase 2 training data (`datasets/prepared/v1`)

Built by `notebooks/02a_prepare.ipynb` (code of `model/train/scripts/prepare.py`, SHA-256 `78ce2ada98f997089fd565a80389ae669f920dc1aa04ffc0f94106288060834f`) on Colab, 2026-12-06 17:14 UTC, in 218 s. Versions: python 3.13.16, pyarrow 26.0.1, soundfile 0.14.0. Numbers copied from cell 5's output (`prep_record.json` on Drive).

| Split | Source | Clips | Hours | Speakers |
|---|---|---|---|---|
| train | Common Voice | 12,661 | 16.36 | 426 |
| train | FLEURS | 2,571 | 9.02 | not available (FLEURS has no speaker id) |
| valid | Common Voice (dev) | 3,497 | 4.03 | 44 |
| valid | FLEURS (validation) | 350 | 1.16 | not available |

- Train total: 15,232 clips, 25.38 h. Valid total: 3,847 clips, 5.19 h.
- Dropped from CV validated (30,901): 16,562 clips from the 44 dev speakers, 1,678 clips whose sentence is in valid. 12,661 + 16,562 + 1,678 = 30,901. No clip was missing, empty or longer than 30 s.
- Dropped from FLEURS train: 8 clips longer than 30 s. Nothing dropped from valid.
- Checks: 0 CV speakers in both train and valid; every selected clip was found in the archive.
- Decode check (20 clips per source and split, soundfile): CV mp3 48 kHz mono, FLEURS wav 16 kHz mono, no failures. So CV audio must be resampled to 16 kHz in training.
- Observation: the 44 CV dev speakers recorded 16,562 validated clips, more than the 426 kept speakers together (12,661). Train speaker variety is still far higher than the official train split (4 speakers).
- Pip warned that Colab's preinstalled `cudf-cu13 26.6.0` wants pyarrow < 24. We do not use cudf; noted in case it matters later.

## Phase 2 training run (`whisper-small-id-v1`)

Run by `notebooks/02b_train.ipynb` on Colab (Tesla T4, 15360 MiB). Numbers copied from cell 7's output (`run_record.json` on Drive, in `checkpoints/whisper-small-id-v1/` and `models/whisper-small-id-v1/`).

- Code: `train.py` SHA-256 `053a206a7f9f82bbc02959ea3fa9b465202f6bcbbad3d95400a5d73b2965fda1`, `normalize.py` `f00ff0a927efa4fbf1e180c436e1910d11c59dc131ae3670183e3c0f2a3d2915`, `configs/whisper-small.json` `10eb2c2a13f94106a7cd77e565f8d44a534cd973ed2fc4afcb9800ba74ee6bc7` (all equal to the files in git on 2026-12-07).
- Versions (last session): python 3.13.16, torch 2.14.1+cu130, transformers 5.26.0, accelerate 1.16.0, pyarrow 26.0.1, soundfile 0.14.0, soxr 1.2.0, jiwer 4.0.0, num2words 0.5.14, numpy 2.4.6.
- Data: prepared v1 (see above), 15,232 train clips used, 0 dropped for long labels.

| Model | Scored on | WER | CER |
|---|---|---|---|
| whisper-small, zero-shot | eval subset (300 CV dev + 300 FLEURS validation, seed 42) | 20.26% | 6.50% |
| whisper-small-id-v1, best checkpoint (4001) | same eval subset | 13.28% | not in the pasted output |
| whisper-small-id-v1 | all of CV dev (3,497 clips) | 12.33% | 3.86% |
| whisper-small-id-v1 | all of FLEURS validation (350 clips) | 13.44% | 5.22% |
| whisper-small-id-v1 | all of valid (3,847 clips) | 12.57% | 4.17% |

- On the same subset, fine-tuning lowered WER from 20.26% to 13.28%, 34% less. The zero-shot model was scored on the subset only, so compare it with 13.28%, not with the full-valid numbers.
- All numbers are on read speech (CV, FLEURS), and valid was also used to pick the best checkpoint, so they are slightly optimistic. They say nothing yet about the test set (ASR-IndoCSC, spontaneous conversation); that is Phase 4.
- Sessions: the record lists only the last session (2026-12-07 07:44 to 08:17 UTC, fp16, resumed from `checkpoint-4000`, 2012 s, mostly the full validation). Earlier sessions (steps 0 to 4000) were interrupted or ended before `train()` returned, so the record has no entry for them. The first of them ran in emulated bf16 (see the 2026-12-07 precision row); at which step it was stopped and the switch to fp16 happened was not recorded. Total training time: not recorded.
- The last session trained 1 extra step (4000 to 4001). With the linear schedule the learning rate at step 4000 is 0, so this step should not change the weights (not checked).
- Loading a checkpoint logs `missing keys ... ['proj_out.weight']`. In Whisper `proj_out` shares its weights with the decoder token embedding, so it is not stored separately. The full-valid numbers above come from the model loaded back from `checkpoint-4001`, which shows the load works.
- Not yet copied from `run_record.json`: the WER at steps 1000 to 3000 (`log_history`) and the checkpoint sizes on Drive.

Drive space: a whisper-small checkpoint that includes the optimizer state is expected to take a few GB (a guess from the model's parameter count, not a measurement), and up to 2 checkpoints are kept. The real size is recorded after the first save.

## Phase 3 export (`whisper-small-id-v1-ggml`)

Run by `notebooks/03_export.ipynb` on Colab (2 CPU cores), record written 2026-12-07 10:07 UTC after 2765 s. Numbers copied from cell 7's output (`export_record.json` on Drive, `models/whisper-small-id-v1-ggml/`). Details and commands: `model/export/README.md`.

- Code: `export.py` SHA-256 `ad42107fe5ceee037e6d4e6aafdebfe7c94dd95eec45de7276f7ef8614244aee`. Equal to `model/export/scripts/export.py` in this repo (checked by hashing). `train.py` `053a206a…` and `normalize.py` `f00ff0a9…` as in Phase 2.
- Tools: whisper.cpp v1.9.6 `96ec4d9823e9d0211944172da35f9f29134af990` (CPU build), `openai/whisper` `86098128c0b4f24f0e2aa2994de830614b474227`, cmake 3.31.10; python 3.13.16, torch 2.14.1+cu130, transformers 5.26.0.
- Files: f16 487,601,984 B, q8_0 264,464,624 B, q5_0 175,209,680 B. All three load in `whisper-cli` (ftype 1, 7, 8) and give output for 50 of 50 clips.
- Conversion check, 25 CV dev + 25 FLEURS validation clips, greedy: transformers 12.40% WER, f16 12.40% (96% of clips identical to transformers), q8_0 13.02% (90%), q5_0 12.71% (70%). This only shows the conversion is correct and quantization costs little; it is not an evaluation (Phase 4, ASR-IndoCSC). 50 clips cannot rank q8_0 against q5_0.
- Exit criterion met: the quantized files load in whisper.cpp and give sensible Indonesian transcripts (example in `model/export/README.md`).
- The Colab connection from VS Code dropped during the run; the runtime kept going and finished. Rerunning the notebook afterwards printed "already complete" for cell 6, so the notebook no longer shows that run's log; the record on Drive has it.

## Phase 4 test set (`eval/indocsc_v1`)

Built by `notebooks/04a_testset.ipynb` (`eval/scripts/indocsc.py` SHA-256 `fcc0fb0cf864f939d52286376a7ea315a1781c8e293af3376dc1915846144ded`) on 2026-12-07 15:59 UTC. Numbers copied from cell 7's output (`testset_record.json` on Drive; the manifest with the transcripts is on Drive only).

- Archive SHA-256 matches the one recorded in Phase 1. 14 WAV files (16 kHz, mono, 16 bit), 4.908 h of audio.
- 2,947 segments, 2.123 h of transcribed speech. Every line parsed; no overlapping segments; no segment ends after its WAV.
- Segment length: min 0.27 s, median 1.93 s, 90th percentile 5.29 s, max 9.69 s. 249 under 1 s, 2,358 from 1 to 5 s, 340 from 5 to 10 s, none longer. So no segment needs long-form decoding (Whisper takes 30 s at a time).
- Speakers: G1703 1,193 segments (1.114 h), G1357 697 (0.477 h), G1301 560 (0.289 h), G1238 437 (0.223 h). 60 segments have speaker `0` and gender `none`: they are not the file's speaker.
- 7 conversations (`A0102_S0001` to `A0102_S0005`: G1357 with G1703; `A0103_S0002`, `A0103_S0003`: G1238 with G1301), 352 to 502 segments each.
- Markup: `[LAUGHTER]` 27, `[ENS]` 12, `[SONANT]` 11, `[*]` 8, `[SYSTEM]` 2, `[UNK]` 1, in 61 segments. All are in square brackets, so rule 8 of `eval/normalization.md` removes them; no rule change is needed. `[*]` and `[UNK]` (9 in all) appear to mark speech that could not be made out, like our `[inaudible]`.
- Other symbols: `-` 232, `'` 9, `.` 4, `,` 3. No digits. 0 segments with empty text; 127 are empty after normalization (only markup or fillers), and these are left out of WER by `wer.score()`.

Choices for scoring (Phase 4 step 2):
- Segments with speaker `0` are not transcribed or scored, because each WAV is scored against its own speaker's lines. Their number is in each run record.
- Segments shorter than 1 s are padded with silence to 1 s for every model (whisper.cpp gives no output below 1 s).
- Every model gets exactly the same 16-bit samples: clips are cut from the 16-bit WAVs, noise is mixed in float and rounded back to 16 bit, and whisper.cpp reads the same samples from WAV files.
- Noise: DEMAND `PCAFETER_16k.zip` (Zenodo record 1227121, 107,431,494 bytes, SHA-256 `89be7194b83cd583c4b12f4bf7c19e9cf0e612b95312e9f4aedc968cd811bcd5`, downloaded and checked 2026-12-07), channel `ch01.wav` (16 kHz, 300 s). Each segment gets a random excerpt chosen from its clip ID, so every model and both SNRs get the same excerpt. The SNR is measured over the segment without its padding; if the mix would clip, speech and noise are scaled down together.
- cahya/whisper-small-id has no `generation_config.json` (made with transformers 4.26; checked on the Hub at revision `fe26a483…`), so `model.generate()` cannot force the language. It uses openai/whisper-small's generation config (same tokenizer), which also gives it the same suppressed tokens as the other models. Recorded per run as `generation_config_from`.
- Broken UTF-8 in outputs: whisper.cpp writes text token by token, so it can cut a multi-byte character in half. The first CUDA run (q8_0, clean, 2026-12-08) stopped on this when reading whisper-cli's output. Broken bytes are now read as U+FFFD, as the transformers tokenizer already does when decoding (checked locally with the whisper-tiny tokenizer, transformers 5.26.0). normalize() turns U+FFFD into a space. Each run record counts them in `outputs_with_broken_utf8`.

## Open questions

- `whisper_cpp_flutter_plus`: check that the version we pin loads q8_0 and q5_0 ggml files made with whisper.cpp v1.9.6 (Phase 5/6).
- ASR-IndoCSC: may the report quote short transcript examples for error analysis? Its README forbids reproducing any part without permission (open@magicdatatech.com). Until answered, describe errors without quoting its text.
- cahya/whisper-small-id: the card says only "cc" with no version. Fine for a private comparison; check before quoting its outputs in the report.
- Test phone: iPhone model, RAM, chip, iOS version.
- Where to recruit 5+ target users.
