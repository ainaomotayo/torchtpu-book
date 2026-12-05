# Chapter 2 solutions

Solutions to the worked problems in
[chapter 2](../../../docs/book/part1/ch02-rooflines.md) that ask for code.
Both are pure arithmetic and run on any machine; they reuse
`code/ch02_rooflines/roofline.py`.

| Script | Problem |
| :- | :- |
| `critical_batch.py` | Problem 5: the token batch at which a square bf16 linear layer becomes compute-bound on v6e and v7x, with exact byte counts. |
| `mlp_estimate.py` | Problem 8: per-op and total roofline bounds for a SwiGLU MLP block on one v7x device. |

```bash
python code/solutions/ch02/critical_batch.py --cpu-smoke
python code/solutions/ch02/mlp_estimate.py --cpu-smoke
pytest tests/ch02 -q
```
