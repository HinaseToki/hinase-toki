"""Lyrics -> phonemes: Korean spelling of Japanese (코레와 -> これわ), katakana, and a voice's kana dictionary."""

from __future__ import annotations

from pathlib import Path

from .errors import LyricError

VOWELS = {"a", "i", "u", "e", "o", "N", "cl", "wa", "ya", "yo", "yu", "wi", "we", "wo", "ye", "AP", "SP"}
SUNG = VOWELS - {"cl", "AP", "SP"}
AS_SUNG = {"は": "わ", "へ": "え", "を": "お"}  # the particles as they are sung

_ON = ["g", "k", "n", "d", "t", "r", "m", "b", "p", "s", "ss", "", "j", "tt", "ch", "k", "t", "p", "h"]
_VO = [
    "a",
    "e",
    "ya",
    "e",
    "o",
    "e",
    "yo",
    "e",
    "o",
    "wa",
    "we",
    "we",
    "yo",
    "u",
    "wo",
    "we",
    "wi",
    "yu",
    "eu",
    "i",
    "i",
]
# finals: n m ng -> ん, l -> る, the rest -> っ
_FI = [
    "",
    "っ",
    "っ",
    "っ",
    "ん",
    "ん",
    "ん",
    "っ",
    "る",
    "る",
    "ん",
    "る",
    "る",
    "る",
    "る",
    "る",
    "ん",
    "っ",
    "っ",
    "っ",
    "っ",
    "ん",
    "っ",
    "っ",
    "っ",
    "っ",
    "っ",
    "っ",
]
_ROWS = {
    "": "あいうえお",
    "k": "かきくけこ",
    "g": "がぎぐげご",
    "s": "さしすせそ",
    "j": "ざじずぜぞ",
    "t": "たちつてと",
    "d": "だぢづでど",
    "n": "なにぬねの",
    "h": "はひふへほ",
    "b": "ばびぶべぼ",
    "p": "ぱぴぷぺぽ",
    "m": "まみむめも",
    "r": "らりるれろ",
}
_I = {"k": "き", "g": "ぎ", "s": "し", "j": "じ", "n": "に", "h": "ひ", "b": "び", "p": "ぴ", "m": "み", "r": "り"}
_SPECIAL = {
    ("t", "i"): "てぃ",
    ("t", "u"): "とぅ",
    ("t", "eu"): "と",
    ("t", "a"): "た",
    ("t", "e"): "て",
    ("t", "o"): "と",
    ("d", "i"): "でぃ",
    ("d", "u"): "どぅ",
    ("d", "eu"): "ど",
    ("d", "a"): "だ",
    ("d", "e"): "で",
    ("d", "o"): "ど",
    ("ss", "eu"): "つ",
    ("tt", "eu"): "つ",
    ("tt", "u"): "つ",
    ("ch", "a"): "ちゃ",
    ("ch", "i"): "ち",
    ("ch", "u"): "ちゅ",
    ("ch", "eu"): "つ",
    ("ch", "e"): "ちぇ",
    ("ch", "o"): "ちょ",
    ("ch", "ya"): "ちゃ",
    ("ch", "yu"): "ちゅ",
    ("ch", "yo"): "ちょ",
    ("j", "u"): "じゅ",
    ("j", "eu"): "ず",
    ("s", "wi"): "し",
    ("h", "wa"): "ふぁ",
    ("h", "wi"): "ふぃ",
    ("h", "we"): "ふぇ",
    ("h", "wo"): "ふぉ",
    ("", "ya"): "や",
    ("", "yu"): "ゆ",
    ("", "yo"): "よ",
    ("", "wa"): "わ",
    ("", "wi"): "うぃ",
    ("", "we"): "うぇ",
    ("", "wo"): "うぉ",
}


def _syllable(ch: str) -> str:
    c = ord(ch) - 0xAC00
    if ch == "응":
        return "ん"
    on, vo, fi = _ON[c // 588], _VO[c % 588 // 28], _FI[c % 28]
    if (on, vo) in _SPECIAL:
        return _SPECIAL[on, vo] + fi
    on = {"ss": "s", "tt": "t", "ch": "t"}.get(on, on)
    if (on, vo) in _SPECIAL:
        return _SPECIAL[on, vo] + fi
    if vo in ("ya", "yu", "yo") and on in _I:
        return _I[on] + {"ya": "ゃ", "yu": "ゅ", "yo": "ょ"}[vo] + fi
    v = {"ya": "a", "yu": "u", "yo": "o", "wa": "a", "wi": "i", "we": "e", "wo": "o", "eu": "u"}.get(vo, vo)
    return (_SPECIAL.get((on, v)) or _ROWS[on]["aiueo".index(v)]) + fi


def hangul_to_kana(text: str) -> str:
    return "".join(_syllable(c) if "가" <= c <= "힣" else c for c in text)


def kata_to_hira(s: str) -> str:
    """Katakana -> hiragana; everything else unchanged."""
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


# a small vowel the dictionary has no pair for (しぇ, いぇ, うぉ): sung as that vowel
SMALL_GLIDES = {"ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ャ": "ya", "ュ": "yu", "ョ": "yo"}
SMALL_VOWELS = {
    k: v for ks, v in (("ぁァ", "a"), ("ぃィ", "i"), ("ぅゥ", "u"), ("ぇェ", "e"), ("ぉォ", "o")) for k in ks
}


def kana_phonemes(dictionary: dict[str, list[str]], text: str, prev_vowel: str = "a") -> list[str]:
    """Greedy longest match over a voice's dictionary; っ is a closure, ー repeats the vowel."""
    out: list[str] = []
    text, i = hangul_to_kana(text), 0
    while i < len(text):
        if text[i] in SMALL_VOWELS and len(out) >= 2 and out[-1] in "aiueo" and out[-2] not in VOWELS:
            out[-1] = SMALL_VOWELS[text[i]]  # しぇ: the consonant's vowel turns into the small one
            i += 1
            continue
        if text[i] in SMALL_GLIDES and len(out) >= 2 and out[-1] in "aiueo" and out[-2] not in VOWELS:
            glide = SMALL_GLIDES[text[i]]  # ふゅ: f yu; ぢゃ: j a, as the dictionary spells じゃ
            out[-1] = glide[1] if out[-2] in ("j", "ch") else glide
            i += 1
            continue
        for n in (2, 1):
            k = text[i : i + n]
            k = k if k in dictionary else kata_to_hira(k)
            if len(k) == n and k in dictionary:
                out += dictionary[k]
                i += n
                break
        else:
            if text[i] in "っッ":
                out.append("cl")
            elif text[i] in SMALL_VOWELS:
                out.append(SMALL_VOWELS[text[i]])  # いぇ, うぉ: a second vowel
            elif text[i] in "ー-":
                out.append(last_vowel(out) or prev_vowel)
            else:
                raise LyricError(f"no reading for {text[i]!r}")
            i += 1
    return out


def read_dictionary(path: Path) -> dict[str, list[str]]:
    """A DiffSinger `dictionary-ja.txt`: `kana<TAB>phonemes` per line."""
    rows = (line.split("\t") for line in Path(path).read_text(encoding="utf-8").splitlines() if "\t" in line)
    return {k: v.split() for k, v in rows}


def last_vowel(ph: list[str]) -> str | None:
    """The last sung vowel's final letter (ー and っ continue it)."""
    v = next((p for p in reversed(ph) if p in SUNG and p != "N"), None)
    return v[-1] if v else None
