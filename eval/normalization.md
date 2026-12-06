# Text normalization rules

Freeze these in Phase 1 and apply them to both reference and hypothesis before computing WER or CER. Changing them later means recomputing every number.

To decide and fill in:

- Case: (e.g. lowercase everything)
- Punctuation: (e.g. remove all except apostrophes inside words)
- Numbers: (e.g. write as words, or keep digits; pick one)
- Fillers ("eh", "hmm", "ehm"): (keep or remove; Whisper tends to drop them, which affects WER)
- English loanwords and code-mixing: (spell as spoken in English, e.g. "meeting")
- Repeated words and false starts:
- Abbreviations (e.g. "yg", "dgn") and reduplication ("anak-anak"):
- Unintelligible segments: (e.g. mark as [inaudible] in references and exclude)
