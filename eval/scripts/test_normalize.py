"""Hand-written checks for normalize.py, one group per rule in eval/normalization.md.

Run: .venv/bin/python -m pytest eval/scripts/test_normalize.py -v
"""

import pytest

from normalize import count_inaudible, normalize


@pytest.mark.parametrize("text, expected", [
    # Rule 1: Unicode NFKC and lowercase.
    ("Saya MAU Pergi", "saya mau pergi"),
    ("ﬁle", "file"),                                   # NFKC turns the ligature "ﬁ" into "fi"
    # Rule 2: punctuation removed; word-internal hyphens and apostrophes kept.
    ("Halo, apa kabar? Baik!", "halo apa kabar baik"),
    ("anak-anak bermain", "anak-anak bermain"),
    ("hari Jum’at", "hari jum'at"),                    # curly apostrophe becomes a straight one
    ("'kata' - ini", "kata ini"),                      # quotes and a lone dash are removed
    ("dia—saya", "dia saya"),                          # em dash separates words
    ("  banyak   spasi \n baris ", "banyak spasi baris"),
    # Rule 3: numbers become Indonesian words.
    ("ada 3 orang", "ada tiga orang"),
    ("tahun 2026", "tahun dua ribu dua puluh enam"),
    ("harga 1.500 rupiah", "harga seribu lima ratus rupiah"),   # dot as thousands separator
    ("nilai 2,5", "nilai dua koma lima"),                       # comma as decimal mark
    ("pi 3,14", "pi tiga koma satu empat"),                     # decimals read digit by digit
    ("naik 10%", "naik sepuluh persen"),
    ("yang ke-2", "yang kedua"),
    ("jam 10.30", "jam sepuluh tiga puluh"),                    # not 3 digits after the dot
    ("covid19", "covid sembilan belas"),
    # Rule 4: fillers removed.
    ("eh saya ehm mau hmm pergi", "saya mau pergi"),
    ("eee jadi emm begitu", "jadi begitu"),
    ("Hmmm, ya.", "ya"),
    ("ah uh um", ""),
    # Rule 6: repeated words kept; false starts (trailing hyphen) removed.
    ("saya saya mau", "saya saya mau"),
    ("mem- membeli buku", "membeli buku"),
    # Rule 7: abbreviations expanded; informal words kept as spoken.
    ("yg dgn tdk utk krn sdh blm", "yang dengan tidak untuk karena sudah belum"),
    ("dll dsb tsb", "dan lain-lain dan sebagainya tersebut"),
    ("gak nggak", "gak nggak"),
    ("anak2 main", "anak-anak main"),                  # "2" after a word marks reduplication
    # Rule 8: [inaudible] and other bracketed or parenthesized tags removed.
    ("saya [inaudible] pergi", "saya pergi"),
    ("halo (tertawa) semua [MUSIC]", "halo semua"),
    # Empty input stays empty.
    ("", ""),
])
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_same_result_for_reference_and_hypothesis_styles():
    # A reference written in words and a hypothesis with digits must match after normalization.
    assert normalize("Ada dua puluh lima mahasiswa.") == normalize("ada 25 mahasiswa")


def test_idempotent():
    s = "Eh, yg ke-2 itu 1.500 anak2 [inaudible] (tertawa)!"
    assert normalize(normalize(s)) == normalize(s)


def test_count_inaudible():
    assert count_inaudible("a [inaudible] b [Inaudible] c") == 2
    assert count_inaudible("tidak ada") == 0
