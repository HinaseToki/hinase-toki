"""Korean and Japanese text -> sung syllables: Hangul decomposed into onset / vowel / coda, kana
mapped to onset / vowel (the phoneme names the voice dictionaries build on)."""

from __future__ import annotations

KO_VOWELS = ["a", "e", "ya", "ye", "eo", "yeo", "o", "wa", "we", "yo", "u", "weo", "wi", "yu", "eu", "eui", "i"]

_L = ["g", "gg", "n", "d", "dd", "r", "m", "b", "bb", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
_V = [
    "a",
    "e",
    "ya",
    "ye",
    "eo",
    "e",
    "yeo",
    "ye",
    "o",
    "wa",
    "we",
    "we",
    "yo",
    "u",
    "weo",
    "we",
    "wi",
    "yu",
    "eu",
    "eui",
    "i",
]
_T = [
    "",
    "k",
    "k",
    "k",
    "n",
    "n",
    "n",
    "t",
    "l",
    "k",
    "m",
    "l",
    "l",
    "l",
    "p",
    "l",
    "m",
    "p",
    "p",
    "t",
    "t",
    "ng",
    "t",
    "t",
    "k",
    "t",
    "p",
    "t",
]


def hangul(ch: str):
    code = ord(ch) - 0xAC00
    if not 0 <= code < 11172:
        return None
    return _L[code // 588], _V[(code % 588) // 28], _T[code % 28]


_KANA = {}


def _k(row: str, onset: str, vowels=("a", "i", "eu", "e", "o")):
    for ch, v in zip(row, vowels):
        if ch != "・":
            _KANA[ch] = (onset, v)


_k("あいうえお", "")
_k("かきくけこ", "k")
_k("さしすせそ", "s")
_k("たちつてと", "t")
_KANA["ち"] = ("ch", "i")
_KANA["つ"] = ("ts", "eu")
_k("なにぬねの", "n")
_k("はひふへほ", "h")
_KANA["ふ"] = ("f", "eu")
_k("まみむめも", "m")
_KANA.update({"や": ("", "ya"), "ゆ": ("", "yu"), "よ": ("", "yo")})
_k("らりるれろ", "r")
_KANA.update({"わ": ("", "wa"), "を": ("", "o"), "ん": ("", "nn")})
_k("がぎぐげご", "vg")
_k("ざじずぜぞ", "vz")
_KANA["じ"] = ("vj", "i")
_k("だぢづでど", "vd")
_KANA["ぢ"] = ("vj", "i")
_KANA["づ"] = ("vz", "eu")
_k("ばびぶべぼ", "vb")
_k("ぱぴぷぺぽ", "p")
for base, on in [
    ("き", "k"),
    ("ぎ", "vg"),
    ("し", "s"),
    ("じ", "vj"),
    ("ち", "ch"),
    ("に", "n"),
    ("ひ", "h"),
    ("び", "vb"),
    ("ぴ", "p"),
    ("み", "m"),
    ("り", "r"),
]:
    for small, v in [("ゃ", "ya"), ("ゅ", "yu"), ("ょ", "yo")]:
        _KANA[base + small] = (on, v)
_KANA["ちゃ"] = ("ch", "a")
_KANA["ちゅ"] = ("ch", "u")
_KANA["ちょ"] = ("ch", "o")
_KANA["じゃ"] = ("vj", "a")
_KANA["じゅ"] = ("vj", "u")
_KANA["じょ"] = ("vj", "o")
_KANA["てぃ"] = ("t", "i")
_KANA["でぃ"] = ("vd", "i")
# loanword kana (外来語)
_KANA.update(
    {
        "ふぁ": ("f", "a"),
        "ふぃ": ("f", "i"),
        "ふぇ": ("f", "e"),
        "ふぉ": ("f", "o"),
        "うぃ": ("", "wi"),
        "うぇ": ("", "we"),
        "うぉ": ("", "weo"),
        "てゅ": ("t", "yu"),
        "でゅ": ("vd", "yu"),
        "とぅ": ("t", "u"),
        "どぅ": ("vd", "u"),
        "ゔ": ("vb", "eu"),
        "ゔぁ": ("vb", "a"),
        "ゔぃ": ("vb", "i"),
        "ゔぇ": ("vb", "e"),
        "ゔぉ": ("vb", "o"),
        "しぇ": ("s", "ye"),
        "じぇ": ("vj", "ye"),
        "ちぇ": ("ch", "e"),
        "つぁ": ("ts", "a"),
        "いぇ": ("", "ye"),
        "ゐ": ("", "i"),
        "ゑ": ("", "e"),
        "ぁ": ("", "a"),
        "ぃ": ("", "i"),
        "ぅ": ("", "eu"),
        "ぇ": ("", "e"),
        "ぉ": ("", "o"),
    }
)
KANA = dict(_KANA)


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
