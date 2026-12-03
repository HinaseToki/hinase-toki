"""Japanese text handling shared by labelling, lyrics and listening (standard library; pykakasi lazily).

- to_kana: lyrics/transcripts -> hiragana as sung (word by word, particles は/へ read わ/え,
  今日は not read as the greeting)
- normalize: pronunciation-level string for comparing what was meant with what was heard
"""

from __future__ import annotations

import re
from functools import lru_cache

from .._text import kata_to_hira

AS_SUNG = {"は": "わ", "へ": "え", "を": "お"}  # the particles as they are sung
_SAME = str.maketrans({**AS_SUNG, "ぢ": "じ", "づ": "ず"})
# kana words the topic particle follows (それは -> それわ)
_WA_PRONOUNS = {
    w + "は"
    for w in (
        "あなた",
        "それ",
        "これ",
        "あれ",
        "どれ",
        "ぼく",
        "わたし",
        "あたし",
        "おれ",
        "きみ",
        "ここ",
        "そこ",
        "あそこ",
        "どこ",
        "いま",
        "いつか",
        "みんな",
        "だれ",
        "なに",
        "ぼくら",
        "ぼくたち",
        "わたしたち",
        "きみたち",
        "すべて",
        "こころ",
        "いつ",
        "ひとつ",
        "ほんとう",
    )
}
_WA_ENDINGS = ("には", "では", "とは", "のは", "からは", "までは", "よりは", "こそは", "こんにちは", "こんばんは")


def is_kana(c: str) -> bool:
    return "ぁ" <= c <= "ゖ"


@lru_cache(maxsize=1)
def kakasi():
    import pykakasi

    return pykakasi.kakasi()


def particle_reading(text: str, kana: str) -> str:
    """Topic particle は is pronounced wa and direction particle へ is e. Transcripts give particles
    as their own word or glued to the end of a word written in kanji/katakana."""
    t = text.strip()
    if t == "は":
        return "わ"
    if t == "へ":
        return "え"
    if t in _WA_PRONOUNS and kana == t:
        return kana[:-1] + "わ"
    if len(t) > 1 and t.endswith("は") and kana.endswith("は") and (not is_kana(t[-2]) or t.endswith(_WA_ENDINGS)):
        return kana[:-1] + "わ"
    if len(t) > 1 and t.endswith("へ") and kana.endswith("へ") and not is_kana(t[-2]):
        return kana[:-1] + "え"
    return kana


# Readings pykakasi gets wrong for sung lyrics (it reads lone kanji the Chinese way: 人 -> にん).
_WORDS = {
    "行方": "ゆくえ",
    "彷徨": "さまよ",
    "躊躇い": "ためらい",
    "躊躇う": "ためらう",
    "木漏れ日": "こもれび",
    "永久に": "とわに",
    "一昨日": "おととい",
    "明後日": "あさって",
    "今年": "ことし",
    "傍に": "そばに",
    "側に": "そばに",
    "傍で": "そばで",
    "側で": "そばで",
    "温もり": "ぬくもり",
    "身体": "からだ",
    "止まない": "やまない",
    "止まぬ": "やまぬ",
    "月日": "つきひ",
    "君達": "きみたち",
    "君たち": "きみたち",
    "君ら": "きみら",
    "君等": "きみら",
}
# a kanji standing alone (no kanji or digit next to it); the part after | must not follow it
_ALONE = {
    "君": "きみ",
    "人": "ひと",
    "日": "ひ",
    "月": "つき",
    "後": "あと|[ろずれ]",
    "間": "あいだ|[違にも]",
    "角": "かど",
}
_K = "一-鿿々〆ヶ0-9０-９"
_OVERRIDE = re.compile(
    "|".join(
        [
            f"(?:{w})"
            if w not in ("君達", "君たち", "君ら", "君等", "側に", "側で", "傍に", "傍で")
            else f"(?<![{_K}ァ-ヶー]){w}"
            for w in sorted(_WORDS, key=len, reverse=True)
        ]
        + [
            f"(?<![{_K}]){k}(?![{_K}]" + (f"|{v.split('|')[1]}" if "|" in v else "") + ")"
            if k != "君"
            else f"(?<![{_K}ァ-ヶー]){k}(?![{_K}])"
            for k, v in _ALONE.items()
        ]
    )
)


def _convert(text: str) -> str:
    out = []
    for item in kakasi().convert(text):
        orig, hira = item["orig"], item["hira"]
        if orig.startswith("今日は") and hira.startswith("こんにちは"):
            hira = "きょうわ" + hira[len("こんにちは") :]  # pykakasi reads 今日は as the greeting
        out.append(particle_reading(orig, hira))
    return "".join(out)


def to_kana(text: str) -> str:
    """Sung reading in hiragana, converted word by word so particles inside a line are found."""
    out, pos = [], 0
    for m in _OVERRIDE.finditer(text):
        if m.start() < pos:
            continue
        if m.start() > pos:
            out.append(_convert(text[pos : m.start()]))
        w, pos = m.group(), m.end()
        out.append(_WORDS.get(w) or _ALONE[w].split("|")[0])
        if text[pos : pos + 1] in ("は", "へ"):  # the particle after it (人は -> ひとわ)
            out.append("わ" if text[pos] == "は" else "え")
            pos += 1
    if pos < len(text):
        out.append(_convert(text[pos:]))
    return "".join(out)


_HA_WORDS = ("はは", "あはは", "うふふ", "えへへ")  # hiragana words that end in a sung は


def lyric_particles(text: str) -> str:
    """For lyrics typed in kana with spaces between words (ぼくらは いのちに): a hiragana word that
    ends in は is followed by the topic particle, sung わ. Text with kanji is left to to_kana, which
    finds particles itself."""
    words = text.split(" ")
    out = []
    for w in words:
        if len(w) > 1 and w.endswith("は") and all(is_kana(c) for c in w) and w not in _HA_WORDS:
            w = w[:-1] + "わ"
        out.append(w)
    return " ".join(out)


def to_hira(text: str) -> str:
    """Kanji/katakana -> hiragana (pykakasi only when kanji are present)."""
    if re.search(r"[一-鿿]", text):
        text = "".join(item["hira"] for item in kakasi().convert(text))
    return kata_to_hira(text)


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (strings or lists)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def normalize(text: str) -> str:
    """Pronunciation-level string: hiragana only, particles/homophones unified, marks dropped."""
    h = to_hira(text).translate(_SAME)
    return "".join(c for c in h if is_kana(c))
