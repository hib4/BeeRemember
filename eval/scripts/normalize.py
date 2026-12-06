"""Text normalization for WER and CER (frozen rules: eval/normalization.md).

Apply normalize() to BOTH the reference and the hypothesis before scoring.
Every rule below is numbered like the rules in eval/normalization.md.
Changing anything here means recomputing every WER/CER number.

Needs num2words==0.5.14 (see eval/requirements.txt).
"""

import re
import unicodedata

from num2words import num2words

# Rule 4: fillers. Matches e, ee, eee, eh, ehm, em, emm, hm, hmm, ah, ahh, uh, um, mm, mmm, ...
FILLER_RE = re.compile(r"^(?:e+h*m*|h+m+|a+h+|u+h+|u+m+|m{2,})$")

# Rule 7: written abbreviations, expanded to the full spoken words.
ABBREVIATIONS = {
    "yg": "yang",
    "dgn": "dengan",
    "tdk": "tidak",
    "utk": "untuk",
    "krn": "karena",
    "sdh": "sudah",
    "blm": "belum",
    "dll": "dan lain-lain",
    "dsb": "dan sebagainya",
    "tsb": "tersebut",
}


def _words(n: int) -> str:
    """An integer in Indonesian words, e.g. 25 -> 'dua puluh lima'."""
    return num2words(n, lang="id")


def _numbers_to_words(text: str) -> str:
    # Rule 7 (reduplication shorthand): "anak2" -> "anak-anak". Must run before digits become words.
    text = re.sub(r"\b([^\W\d_]+)2\b", r"\1-\1", text)
    # Rule 3a: ordinals written "ke-2" -> "kedua".
    text = re.sub(r"\bke-(\d+)\b", lambda m: "ke" + _words(int(m.group(1))), text)
    # Rule 3b: thousands separators. "1.500" -> "1500" (a dot followed by exactly 3 digits).
    text = re.sub(r"(?<![\d.])\d{1,3}(?:\.\d{3})+(?!\d)", lambda m: m.group(0).replace(".", ""), text)
    # Rule 3c: decimal comma. "2,5" -> "dua koma lima"; digits after the comma are read one by one.
    text = re.sub(r"(\d+),(\d+)",
                  lambda m: f" {_words(int(m.group(1)))} koma "
                            + " ".join(_words(int(d)) for d in m.group(2)) + " ",
                  text)
    # Rule 3d: percent. "10%" -> "10 persen" (the number is converted in the next step).
    text = re.sub(r"(\d+)\s*%", r"\1 persen", text)
    # Rule 3e: every remaining run of digits becomes words. Spaces around it split "covid19".
    text = re.sub(r"\d+", lambda m: f" {_words(int(m.group(0)))} ", text)
    return text


def normalize(text: str) -> str:
    # Rule 1: Unicode NFKC (e.g. ligatures, full-width forms), then lowercase.
    text = unicodedata.normalize("NFKC", text).lower()
    # Rule 2 (part): curly apostrophes become a straight apostrophe, so "jum’at" == "jum'at".
    text = re.sub(r"[‘’ʼ`]", "'", text)

    # Rule 8: remove [inaudible] and any other [...] or (...) tag, such as "(tertawa)" or
    # Whisper's "[MUSIC]". Done before punctuation removal so the tag words disappear too.
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", text)

    # Rule 3: numbers to words.
    text = _numbers_to_words(text)

    # Rule 2: every character that is not a letter, a hyphen or an apostrophe becomes a space.
    # (Other dashes such as "—" are not "-" and so also become spaces.)
    text = "".join(c if c.isalpha() or c in "-'" else " " for c in text)

    out = []
    for token in text.split():
        # Rule 6: a false start is written with a trailing hyphen ("mem-"); drop it.
        # This also drops a lone "-".
        if token.endswith("-"):
            continue
        # Rule 2: hyphens and apostrophes count only inside a word ("anak-anak", "jum'at").
        token = token.strip("-'")
        if not token:
            continue
        # Rule 4: drop fillers.
        if FILLER_RE.match(token):
            continue
        # Rule 7: expand abbreviations.
        out.append(ABBREVIATIONS.get(token, token))
    # Collapse whitespace: words are joined with exactly one space.
    return " ".join(out)


def count_inaudible(text: str) -> int:
    """How many [inaudible] marks a reference has (Rule 8: report this per file)."""
    return len(re.findall(r"\[inaudible\]", text, flags=re.IGNORECASE))


if __name__ == "__main__":
    # Quick manual check: python eval/scripts/normalize.py "Teks yg mau dicek, 2,5 persen"
    import sys

    print(normalize(" ".join(sys.argv[1:])))
