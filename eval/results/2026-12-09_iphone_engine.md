# Result: whisper-small-id-v1 (q5_0, q8_0) / engine check on the iPhone

Phase 6 step 1, which replaces the Phase 5 go/no-go gate (`docs/phases.md`, `docs/decisions.md` 2026-12-08).

- Date: 2026-12-09 (phone clock, UTC+7)
- Run by: Hiba (on the phone), agent (builds, log copies, analysis)
- Model files: `ggml-whisper-small-id-v1-q5_0.bin` (SHA-256 `536cb0eb…48537d`) and `-q8_0.bin` (`6fb03bcb…3243f2`); the app checked both against Phase 3 (`model_sha256_matches_phase3: true` in every run)
- Condition: clip benchmark (`jfk.wav`, whisper.cpp v1.9.6 sample, SHA-256 `59dfb9a4…`), live stream of a saved recording of Hiba's own reading (`file_stream`), live microphone (`live_mic`)
- Test clips used: no test-set clips. No ASR-IndoCSC or participant audio
- Hardware: iPhone 17 (`iPhone18,3`), iOS 27.2.1, 7673 MB RAM, 6 cores; airplane mode off at 14:27 (Wi-Fi and mobile signal in Hiba's screenshot), not recorded for the other runs; phone charging (`battery_state` 2) in the counted runs
- Software: Flutter 3.32.5 (fvm), `whisper_cpp_flutter_plus` 0.5.1 (vendored whisper.cpp 1.9.2; system info `COREML = 1 | MTL : EMBED_LIBRARY = 1 | CPU : NEON = 1 …`), `WhisperConfig(backend: automatic)`, flash attention on; release build. The backend actually used (Metal or CPU) is not logged. App: uncommitted working tree of 2026-12-09 (no commit yet)
- Exact build: `fvm flutter build ios --release`, installed with `xcrun devicectl device install app`; decoding as Phase 4 (`app/lib/engine_check.dart`, `phase4Options`); stream: `app/lib/whisper_stream.dart` (plugin 0.5.1 stream code with our changes, `docs/decisions.md` 2026-12-09)
- Raw rows: `2026-12-09_iphone_engine.csv` (the app's `latency.csv`, unchanged, all 30 rows). Per-run JSON and transcripts stay off git

## Which runs are results

The stream code changed during the day (four fixes, `docs/decisions.md` 2026-12-09). Only runs of code that is still in the app count.

| Run (CSV `run_id`) | Counts? | Why |
|---|---|---|
| `clip_…110244`, `…110253`, `…110843` (q5_0), `…110435`, `…110837` (q8_0) | yes | Whole-clip path; the stream changes do not touch it |
| `file_stream_20261209T143859` | **yes** | Final stream code; Hiba's 14:28:49 recording (SHA-256 `945ec57e…2296a9`, 61.9 s) replayed at real-time pace |
| `live_mic_…110255`, `…110321`, `…110439` | no | Plugin's stream overflow bug (passes back to back, words dropped) |
| `file_stream_…133357`, `…135458` (jfk.wav ×5) | no | Older stream code; English clip, so the word count is not meaningful |
| `live_mic_…135701`, `…140157` | no | The microphone gave digital silence (140157: -120 dBFS every second); cause unknown, see Notes |
| `live_mic_…140605`, `…142008`, `…142348`, `…142523`, `…142534`, `…142849` | no | Older stream code (timestamp joining, or the prompt); used to find the fixes |
| `live_mic_…142407` | no | Stream ended with an error after 48.7 s (see Notes) |

## Numbers (from these runs only)

Clip benchmark, `jfk.wav` (11.0 s; whisper pads it to a 30 s window), processing time from whisper.cpp:

| Model | Runs | First run of a batch: time (s) / RTF | Other runs: time (s) / RTF | Model load (s) |
|---|---|---|---|---|
| q5_0 | 9 (3 batches) | 0.375–0.772 / 0.034–0.070 | 0.271–0.285 / 0.025–0.026 | 7.336 first load, 0.163 and 0.151 later |
| q8_0 | 6 (2 batches) | 0.360–0.462 / 0.033–0.042 | 0.284–0.289 / 0.026 | 0.283 |

Live stream, final code, q5_0 (`file_stream_20261209T143859`):

| Metric | Value |
|---|---|
| WER | 23.3% (103 reference words: 17 substituted, 0 deleted, 7 inserted); informal, see Notes |
| CER | 8.4% |
| Time to first partial (s) | 2.293 |
| Finalization delay (s) | 0.359 |
| Display delay per pass (s) | median 0.481, p95 0.607, max 1.449 |
| RTF | not run for the stream (windows overlap); compute per audio second 0.246; engine busy 24.1% of the time |
| Passes / full 30 s windows | 31 / 0 (largest window 24 s) |
| Peak RAM (MB, `phys_footprint`, sampled every 5 s) | 466.4 |
| Temperature | thermal state nominal before and after (iOS gives no degrees) |
| Battery drain | not run: the phone was charging, and one minute is too short |

Reference for the WER: one whisper-cli 1.9.6 pass over the same recording on the Mac with Phase 4 decoding gives 23.3% (16 substituted, 1 deleted, 7 inserted), the same rate. So on this recording the live stream adds no error of its own.

Not run with the final code: a live microphone run, q8_0 in the stream, a run longer than about one minute (a 10-minute run is not required, `docs/decisions.md` 2026-12-09).

## Error examples

From `file_stream_20261209T143859`. The reference is a 103-word Indonesian news paragraph that Hiba read aloud; the full text and transcript stay off git.

| Reference | Output | Error type | Pattern |
|---|---|---|---|
| Prabowo | Raboa, Rabau, cabu | substitution | name |
| Bareskrim | bereskrim | substitution | acronym |
| beredar desas-desus | Berrider The Sus the Sus | substitution, insertion | rare word heard as English |
| temuan | teman | substitution | near word |
| Tujuh belas | Tujuh 17 | insertion | stream: two passes wrote the number differently, so both were kept |
| skema pemakzulan | skema Schema Pemaksulan | insertion, substitution | stream: same as above; spelling |

## Notes

- **Fixes made during this check** (all in `docs/decisions.md` 2026-12-09, with tests in `app/test/`): the plugin's overflow check (passes ran back to back and dropped words); special tokens such as `[_TT_350]` leaking into the text; joining passes by matching words instead of timestamps (lost and repeated phrases); no prompt (made-up sentence loops); a silence check at -50 dBFS (stock phrases such as "Terima kasih." on silence).
- **Open: the stream can stop with a text-decoding error.** `live_mic_20261209T142407` ended after 48.7 s with `FormatException: Missing extension byte (at offset 5095)`. Most likely cause, from reading the plugin (not yet reproduced): the native bridge returns every token's text in its JSON (`whisper_flutter.cpp`), Dart decodes it strictly as UTF-8 (`whisper_engine.dart`, `toDartString()`), and a token can hold half of a multi-byte character. The app did not crash, but that run's transcription stopped.
- **Open: the microphone gave digital silence in two runs** (13:57 and 14:01) and normal audio before (11:03) and after (14:06). The cause was not found; Hiba was asked about other apps using the microphone, iPhone Mirroring and microphone permission. The app now shows the microphone level, so this is visible during a run.
- **How the WER was scored:** with `eval/scripts/normalize.py` and `wer.py`, like all WER in this project. It is one reading by one speaker of a text with names (per-second level median -42.8 dBFS, loudest -38.9, quietest -60.6): it shows that the stream keeps up with the one-pass result, not how accurate the model is on interviews (see `2026-12-08_indocsc_v1.md` for that).
- **The live microphone path with the final code was not run.** The counted stream run fed the saved recording through the same stream code at real-time pace, so the microphone itself, its levels and any recording problem are not part of it.
- **Development evidence (not results):** replays of the same recording through the stream code on the Mac (`app/tool/replay_test.dart`, whisper-cli 1.9.6, simulated timing) gave 38.8% WER with the prompt and 24.3% without; quiet noise and digital silence gave "Selamat!" and "Terima kasih." without the silence check and no text with it.
- **Phase 6 plans a "glossary as initial prompt".** That brings a prompt back; only the prompt made of the confirmed text was tested here. A glossary prompt needs its own check before it is used.

Go/no-go: not decided here. Phase 5 criteria: "partial text appears while speaking and the model keeps up without crashing for as long as it was run". Hiba decides; the decision goes in `docs/decisions.md`.
