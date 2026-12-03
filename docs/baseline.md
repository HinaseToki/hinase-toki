# Speed baseline

`python tools/bench.py <export>`: score `tests/golden/a.txt` three times (24.9 s of singing), toki-1.4 (jamerge2d), steps 40 / vsteps 20, CPU.

| date | machine | python | RTF | first call | peak RSS |
|---|---|---|---|---|---|
| 2026-12-03 | Apple M-series, macOS (arm64) | 3.14 | 0.79 | 2.5 s | 829 MB |

RTF = time to sing ÷ length sung (below 1 is faster than real time). Target: at most 1.0 on an M-series Mac CPU.
