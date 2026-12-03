"""Sing a score file: python examples/sing.py [score.txt] [out.wav]"""

import sys
from pathlib import Path

import hinase_toki as toki

here = Path(__file__).parent
score = toki.Score.load(sys.argv[1] if len(sys.argv) > 1 else here / "score.txt")
voice = toki.load("toki-1.4")
print(voice.sing(score).save(sys.argv[2] if len(sys.argv) > 2 else "vocal.wav"))
