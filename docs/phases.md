# Development phases

Work strictly in order. A phase is done only when its exit criteria are met and the evidence is in the repo (or, for personal data, recorded in `docs/decisions.md` without the data itself). There are no dates yet; the deadline follows the exam schedule.

Phase 0 (this repository) is done when the skeleton is pushed.

---

## Phase 1: Dataset and model selection

**Goal:** know exactly what data and base model you will train and test on, and that you are allowed to use them.

**Tasks**
- Confirm download access and license for each training set: Common Voice Indonesian (now distributed through Mozilla Data Collective, access not yet confirmed), Google FLEURS `id_id`, and TITML-IDN as fallback (check its license).
- Choose `openai/whisper-small` as the base model, `openai/whisper-base` as fallback. Record model card links and licenses.
- Record a small evaluation set of simulated Indonesian interviews with written consent from everyone recorded (one-on-one quiet, noisy, code-mixed, FGD). Transcribe them by hand as references. Store only in `data/` (gitignored).
- Write the text normalization rules in `eval/normalization.md` and freeze them.
- Ask the lecturer whether a fine-tuned third-party model counts as a "local model". Record the answer in `docs/decisions.md`.

**Exit criteria**
- Every chosen dataset downloads with a working command, and its license is recorded.
- The interview test set exists, has references, and is kept separate from all training data.
- Normalization rules are written down.

## Phase 2: Fine-tune whisper-small (base as fallback)

**Goal:** a Whisper model fine-tuned on Indonesian speech, with a reproducible training run.

**Tasks**
- Prepare the training data (resample to 16 kHz, filter, train/validation split). Never include the Phase 1 interview test set.
- Fine-tune with the Hugging Face Whisper recipe (check current `transformers` docs) on a free Colab or Kaggle GPU. Save checkpoints so the run can resume after a session ends.
- Keep the config, seed, library versions, and training logs in `model/train/`.
- If whisper-small does not fit the time or memory budget, switch to whisper-base and record why.

**Exit criteria**
- A training run finished, the checkpoint is saved outside git, and validation WER from the real run is logged with its config.

## Phase 3: Export to ggml and quantize

**Goal:** the fine-tuned model runs in whisper.cpp.

**Tasks**
- Convert the Hugging Face checkpoint with whisper.cpp's `models/convert-h5-to-ggml.py` (it also needs a clone of the `openai/whisper` repo). Check the current whisper.cpp README first.
- Quantize with whisper.cpp's `quantize` tool (for example q5_0 or q8_0) and keep the unquantized file for comparison.
- Run `whisper-cli` on a test clip with each file. Record file sizes and the exact commands in `model/export/README.md`.

**Exit criteria**
- The quantized model loads in whisper.cpp and produces a sensible Indonesian transcript of a test clip.

## Phase 4: Evaluate

**Goal:** honest numbers for accuracy and speed, and an understanding of the errors.

**Tasks**
- Run on the same interview test set with the same normalization: whisper-base (baseline), your fine-tuned model (unquantized and quantized), and optionally `cahya/whisper-small-id` (note it was trained on Common Voice, so its scores on that set are not fair).
- Compute WER and CER (`eval/scripts/`), and latency or RTF per clip.
- Run at least one experimental condition, the noise condition, plus the others in `docs/concept.md` if time allows.
- Build the error table (reference, output, error type) and group errors by pattern.

**Exit criteria**
- Every model and condition has at least one real measured run, with command, config, hardware, and date in `eval/results/`. Skipped runs are listed as skipped.

## Phase 5: Phone go/no-go gate

**Goal:** prove the chosen quantized model can keep up on the real Android phone before building the app.

**Tasks**
- Run the quantized model on the test phone (a minimal Flutter or whisper.cpp demo) with live microphone input for 10 minutes.
- Measure time to first partial text, finalization delay, RTF, peak RAM, temperature, and battery drain. Record the phone model, RAM, and chipset.

**Exit criteria**
- **Go:** partial text appears while speaking and the model keeps up for 10 minutes without crashing.
- **No-go:** fall back to whisper-base or heavier quantization, repeat Phase 4 for that model, then retry this gate. Record the decision in `docs/decisions.md`.

## Phase 6: Flutter app

**Goal:** a usable real-time interview transcriber on Android.

**Tasks**
- Create the Flutter project in `app/`. Integrate `whisper_cpp_flutter_plus` (check current docs and pin the version); fallback is whisper.cpp through FFI.
- Core: Setup screen, Live screen (gray partial and black final text, speaker buttons, status and latency, pause and stop), timestamps, local storage, permission and error states, bounded inference queue.
- Supporting: Review screen, bookmarks, glossary as initial prompt, .txt and .docx export, statistics, delete session.
- Log latency from the app in the same format as `eval/results/latency_template.csv`.

**Exit criteria**
- A 10-minute simulated interview runs from Setup to export with airplane mode on, without crashing, with labels and timestamps saved.

## Phase 7: User testing with 5+ real users

**Goal:** learn whether real target users find the app helpful, usable, and responsive.

**Tasks**
- Get informed consent from each tester. Run a pilot with one person and fix blocking issues.
- Run the tasks in `user-testing/README.md` with at least 5 real target students.
- Record observations, the 1 to 5 questionnaire, and a short interview. Use anonymous IDs (U1, U2, ...).
- Analyze usability, recognition, and latency problems and link them to Phase 4 and 5 results.

**Exit criteria**
- At least 5 real target users completed the tasks. Every complaint is fixed or listed as a limitation. If fewer than 5 are reachable, the lecturer approved the lower number in writing.

## Phase 8: Report

**Goal:** a complete technical report that matches the brief and the rubric.

**Tasks**
- Fill `report/01` to `report/08` (start each section as soon as its phase ends, not at the end).
- Collect evidence: app screenshots, architecture diagram, transcription examples, WER and latency results, user feedback and its analysis.
- Complete `report/ai-declaration.md`.
- Check that every number in the report traces to a file in `eval/results/` or `user-testing/`.
- Check the app runs from a clean install.

**Exit criteria**
- Each rubric area (fundamentals, experiments, analysis and user evaluation, application, problem and user) has visible evidence, and the app and report are submitted through Exam Apps on time.
