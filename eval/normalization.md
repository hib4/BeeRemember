# Text normalization rules

**Frozen on 2026-12-06.** Every WER and CER number uses these rules. They are applied to both the reference and the hypothesis with `eval/scripts/normalize.py`. Changing any rule (or the code) means recomputing every number already reported, and recording the change in `docs/decisions.md`.

Code: `eval/scripts/normalize.py`, function `normalize(text)`. Each rule has one or more hand-written examples in `eval/scripts/test_normalize.py`.
Check: `.venv/bin/python -m pytest eval/scripts/test_normalize.py -v` (setup: `python3 -m venv .venv && .venv/bin/pip install -r eval/requirements.txt`).

## Rules applied by the code

| # | Rule | Example (input → normalized) |
|---|---|---|
| 1 | **Case and Unicode:** Unicode NFKC, then lowercase everything. | `Saya MAU` → `saya mau` |
| 2 | **Punctuation:** every character that is not a letter, a hyphen or an apostrophe becomes a space. Hyphens and apostrophes are kept only inside a word, so reduplication stays one word. Curly apostrophes become `'`. Other dashes (`—`, `–`) separate words. Whitespace is collapsed to single spaces. | `Halo, apa kabar?` → `halo apa kabar`; `anak-anak` → `anak-anak`; `Jum’at` → `jum'at` |
| 3 | **Numbers:** digits become Indonesian words (num2words 0.5.14, `lang='id'`). A dot followed by exactly 3 digits is a thousands separator. A comma between digits is the decimal mark, and the digits after it are read one by one. `%` becomes `persen`. `ke-N` becomes the ordinal `ke…`. Any other digit run becomes words on its own. | `1.500` → `seribu lima ratus`; `2,5` → `dua koma lima`; `10%` → `sepuluh persen`; `ke-2` → `kedua`; `10.30` → `sepuluh tiga puluh` |
| 4 | **Fillers:** removed. A filler is a whole word matching `e+h*m*`, `h+m+`, `a+h+`, `u+h+`, `u+m+` or `m{2,}`, for example eh, ehm, em, emm, eee, hm, hmm, ah, uh, um, mm. Whisper usually drops fillers, so keeping them would count errors that do not matter to the user. | `eh saya ehm mau` → `saya mau` |
| 6 | **False starts:** a word with a trailing hyphen (how references mark a false start, e.g. `mem-`) is removed. **Repeated words** stay as spoken. | `mem- membeli` → `membeli`; `saya saya mau` → `saya saya mau` |
| 7 | **Abbreviations:** expanded by a fixed map: yg→yang, dgn→dengan, tdk→tidak, utk→untuk, krn→karena, sdh→sudah, blm→belum, dll→dan lain-lain, dsb→dan sebagainya, tsb→tersebut. A `2` written after a word marks reduplication. Informal words are **not** changed (`gak`, `nggak`, `udah` stay). | `yg` → `yang`; `anak2` → `anak-anak` |
| 8 | **Unintelligible and non-speech tags:** anything in `[...]` or `(...)` is removed from both sides (references use `[inaudible]`; Whisper sometimes outputs tags like `[MUSIC]`). Report the number of `[inaudible]` marks per file (`count_inaudible()`), because removed speech can hide errors. | `saya [inaudible] pergi` → `saya pergi` |

## Rules for writing reference transcripts (not code)

| # | Rule |
|---|---|
| 5 | **English loanwords and code-mixing:** write English words in standard English spelling, as the speaker said them (`meeting`, not `miting`; `deadline`, not `dedlain`). Write Indonesian words in standard Indonesian spelling (KBBI). |
| 6 | Write repeated words as spoken. Mark a false start (an unfinished word) with a trailing hyphen: `mem-`. |
| 3 | Write numbers either as digits or as words; the normalizer turns both into words. Write decimals with a comma (`2,5`) and thousands with a dot (`1.500`). |
| 7 | Write full words, not chat abbreviations. Write informal words as spoken (`gak`, `udah`); they are not mapped to the formal form. |
| 8 | Mark speech you cannot make out as `[inaudible]`. Do not write other tags such as `[laughs]`; they would be removed anyway. |

## Scoring

- **WER:** word error rate over the normalized words (split on single spaces). A hyphenated word such as `anak-anak` counts as one word.
- **CER:** character error rate over the normalized string, with single spaces between words (spaces count as characters).
- Both are computed in Phase 4 by `eval/scripts/wer.py`, which must call `normalize()` from this module, not a copy of it.

## Known limits (kept on purpose, so the rules stay simple)

- `anak anak` (space) and `anak-anak` (hyphen) are different words. References use the hyphen, as KBBI does.
- A word that is also a filler shape is removed (e.g. `mm` as millimetres). This is rare in interviews.
- Lists such as `1,2,3` without spaces would be read as a decimal. Write them with spaces in references.
