"""Reports in Korean: the English report's fragments and their Korean, applied to the written text when
hooks.report_lang is "ko"."""

from __future__ import annotations

PAIRS: list[tuple[str, str]] = [
    # headings
    ("## Places to listen to", "## 귀로 확인할 곳"),
    ("## Notes", "## 음"),
    ("## Choosing", "## 고르기"),
    ("## Mix", "## 믹스"),
    ("## Naturalness (SingMOS)", "## 자연스러움 (SingMOS)"),
    ("## Transcription (Whisper)", "## 받아쓰기 (Whisper)"),
    ("## Scores", "## 점수"),
    ("## Score", "## 악보"),
    ("## Correction and search", "## 보정과 탐색"),
    ("## Time", "## 시간"),
    # labels
    ("- Mix: ", "- 믹스: "),
    ("- Vocal: ", "- 보컬: "),
    (" (before ", " (이전 "),
    ("within half a semitone", "반음 절반 안"),
    ("within 0.3 semitone", "0.3반음 안"),
    ("weak notes", "약한 음"),
    ("quiet notes", "작은 음"),
    ("rough notes", "거친 음"),
    ("fault score", "문제 점수"),
    ("movement of long notes (10/50/90%, cents)", "긴 음의 움직임(10/50/90%, 센트)"),
    ("vibrato", "떨림"),
    ("breath sounds (dB against the voice) typical", "숨 쉬는 소리(목소리 대비 dB) 보통"),
    ("loudest", "가장 큰 곳"),
    ("clicks", "딱 소리"),
    ("hasty ends eased", "급한 끝음 정리"),
    ("breaths lowered", "숨 낮춤"),
    ("rests cleaned", "쉬는 곳 정리"),
    ("clicks mended", "딱 소리 고침"),
    ("places", "곳"),
    ("score tidied: rests joined", "악보 정리: 쉼표 이어 붙임"),
    ("notes lent length", "길이 빌린 음"),
    ("short notes left", "못 고친 짧은 음"),
    ("none", "없음"),
    ("base take", "기본 테이크"),
    ("phrases from other takes", "다른 테이크에서 가져온 소절"),
    ("pieces", "조각"),
    ("fault score per take", "테이크별 문제 점수"),
    ("pitch habit corrected: notes", "음정 습관 보정: 음"),
    ("rough notes made less breathy: notes", "거친 음 숨소리 줄임: 음"),
    ("probe takes (to find the habit, never chosen) fault score", "시험 테이크(습관 찾기용, 고르지 않음) 문제 점수"),
    ("again after the habit", "습관 보정 후 다시"),
    ("again after the score fix", "악보 보정 후 다시"),
    ("retake", "다시 부르기"),
    ("phrases", "소절"),
    ("seeds", "시드"),
    ("phrases sung", "부른 소절"),
    ("times the whole song", "번 분량(곡 전체)"),
    ("probe phrases apart", "시험 테이크 따로"),
    ("the same fault in every take (not sung again): phrases", "모든 테이크에서 같은 결함(다시 부르지 않음): 소절"),
    ("time taken", "걸린 시간"),
    ("probe", "시험"),
    ("takes", "전체"),
    ("again", "다시"),
    ("fix", "보정"),
    ("clarity (STOI)", "명료도(STOI)"),
    ("band", "반주"),
    ("placed at", "위치"),
    ("drift at most", "어긋남 최대"),
    ("lowered for the voice by", "목소리가 들리게 낮춤"),
    ("final vocal mean", "최종 보컬 평균"),
    ("per take", "테이크별"),
    ("off", "꺼짐"),
    ("letters misheard per take", "테이크별 잘못 들린 글자"),
    ("final vocal", "최종 보컬"),
    ("the same fault in every take, ", "모든 테이크에서 같은 결함, "),
    ("letters misheard", "잘못 들린 글자"),
    ("spoiled notes in all", "망친 음 합계"),
    ("share of phrases passed", "통과한 구절 비율"),
    ("mean per item (0 fine .. 1 spoiled)", "항목별 평균(0 문제없음 ~ 1 망침)"),
    ("earlier judge", "기존 판정"),
    ("phrases not passed", "통과 못 한 구절"),
    ("offset of the original", "원곡 오프셋"),
    ("phrases moved", "구절 이동"),
    ("note starts matched", "음 시작 맞춤"),
    ("differs from the original at", "원곡과 다름"),
    ("pitch", "음정"),
    ("singing not in the score", "악보에 없는 노래"),
    ("prediction correction", "예측 보정"),
    ("data notes", "데이터 음"),
    ("from", "부터"),
    ("of notes", "음 중"),
    ("cents", "음정"),
    ("breath", "숨소리"),
    ("level", "크기"),
    ("data notes after this run", "이번 실행 뒤 데이터 음"),
    ("with/without correction: with won in", "보정 있음/없음 비교: 보정 있음이 이긴 구절"),
    ("rounds (per phrase)", "라운드(구절별)"),
    ("fixes accepted", "받아들인 수정"),
    ("band lowered in phrases", "반주 낮춘 구절"),
    ("of the budget", "예산 중"),
]


def to_ko(text: str) -> str:
    """The report with each English fragment in Korean: whole words only, longest first, never inside `code`
    (file names stay)."""
    import re

    parts = re.split(r"(`[^`]*`)", text)
    pats = [
        (re.compile(r"(?<![A-Za-z_/.])" + re.escape(en) + r"(?![A-Za-z_/.])"), ko)
        for en, ko in sorted(PAIRS, key=lambda p: -len(p[0]))
    ]
    for i, part in enumerate(parts):
        if part.startswith("`"):
            continue
        for pat, ko in pats:
            part = pat.sub(ko, part)
        parts[i] = part
    return "".join(parts)
