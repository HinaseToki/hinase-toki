"""The chord under a sung note: chosen by what is sung and played, not the plain triad on the bass's note."""

from hinase_toki.song import chords as ch

D_MAJOR = (2, "major")


def test_key_and_its_triads():
    tune = [(i, 1, p) for i, p in enumerate([62, 64, 66, 67, 69, 71, 73, 74, 69, 66, 62, 62])]
    assert ch.key(tune) == D_MAJOR
    assert ch.triads(D_MAJOR) == [
        (2, 6, 9),
        (4, 7, 11),
        (6, 9, 1),
        (7, 11, 2),
        (9, 1, 4),
        (11, 2, 6),
    ]  # no C sharp diminished


def test_the_bass_note_is_not_always_the_root():
    sung = ch.held([(0, 2, 62)], 0, 2)  # she holds D
    played = ch.held([(0, 2, 69), (0, 2, 62)], 0, 2)  # the piano plays A and D
    assert ch.choose(6, sung, played, ch.triads(D_MAJOR)) == (2, 6, 9)  # D over F sharp, not F sharp minor


def test_the_third_gives_way_to_a_held_note_a_semitone_from_it():
    none = ch.held([], 0, 2)
    assert ch.choose(9, ch.held([(0, 2, 64)], 0, 2), none, ch.triads(D_MAJOR)) == (
        9,
        1,
        4,
    )  # E is in A major: left alone
    got = ch.choose(11, ch.held([(0, 2, 61)], 0, 2), ch.held([(0, 2, 59), (0, 2, 66)], 0, 2), [(11, 2, 6)])
    assert got == (11, 1, 6)  # C sharp held over B minor: the D gives way to her note
    low = ch.choose(7, ch.held([(0, 2, 66)], 0, 2), none, [(7, 11, 2)])
    assert low == (7, 11, 2)  # F sharp over G rubs against the root, not the third: the triad stays (a major seventh)


def test_a_chart_rubs_less_than_the_plain_triads():
    bass = [(0, 2, 45), (2, 2, 42), (4, 2, 47), (6, 2, 43)]  # A, F sharp, B, G
    sung = [(0, 2, 62), (2, 2, 62), (4, 2, 61), (6, 2, 62)]  # D, D, C sharp, D
    plain = {float(b): (p % 12, next(t for t in ch.triads(D_MAJOR) if t[0] == p % 12), p % 12) for b, _, p in bass}
    chart = ch.chart(sung, bass, key_=D_MAJOR)
    assert ch.rubbing(sung, plain) > 0.7 and ch.rubbing(sung, chart) == 0.0
    assert [chart[b][2] for b in (0.0, 2.0, 4.0, 6.0)] == [9, 6, 11, 7]  # the bass keeps its notes
    assert chart[0.0][0] == 2 and chart[2.0][0] == 2  # D over A, D over F sharp
