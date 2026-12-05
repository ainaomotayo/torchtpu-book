# Chapter 12 solutions

Solutions to the worked problems in
[chapter 12](../../../docs/book/part3/ch12-pallas-kernels.md) that ask for code.

| Script | Problem |
| :- | :- |
| `residual_rmsnorm.py` | Problem 6: a fused residual add + RMSNorm Pallas kernel with two outputs (the new residual stream and the normalized activations), checked against a PyTorch reference in the TPU interpreter. |

```bash
python code/solutions/ch12/residual_rmsnorm.py --cpu-smoke   # kernel part needs jax[cpu]
pytest tests/ch12 -q
```
