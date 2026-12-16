# Speed baseline

`python tools/bench.py <export>`: score `tests/golden/a.txt` three times (24.9 s of singing), toki-1.4 (jamerge2d), steps 40 / vsteps 20, CPU.

| date | machine | python | RTF | first call | peak RSS |
|---|---|---|---|---|---|
| 2026-12-03 | Apple M-series, macOS (arm64) | 3.14 | 0.79 | 2.5 s | 829 MB |
| 2026-12-16 | Intel Xeon 2.3 GHz, 4 cores, Linux (toki-1.5) | 3.13 | 1.02–1.19 | 3.6–4.4 s | not measured |

RTF = time to sing ÷ length sung (below 1 is faster than real time). Target: at most 1.0 on an M-series Mac CPU.

Where the time goes (2026-12-16, the Xeon row, 29 s of work): acoustic 68 %, vocoder 15 %, pitch 10 %, variance 6 %.
Tried without a change of sound and without a gain there: onnxruntime's denormal-as-zero, no spinning, basic graph
optimisation (each within 3 %); fewer intra-op threads (slower); phrases side by side (`workers=3`: within 10 %, the
graphs already use every core). The samples were the same in every case but basic optimisation
(apart by up to 0.0008 of full scale). What is left is the model's own work:
fewer diffusion steps (`steps`, a change of sound to be judged by ear) or a GPU.
