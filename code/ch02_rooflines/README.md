# Chapter 2 companion code: rooflines

`roofline.py` backs the arithmetic in
[chapter 2](../../docs/book/part1/ch02-rooflines.md): arithmetic intensity,
ridge points, roofline time bounds, the critical batch size of a linear layer,
and the two-chip ICI threshold.

| Function | What it returns |
| :- | :- |
| `arithmetic_intensity(m, k, n, bytes_per_el=2)` | FLOPs per HBM byte for `[m, k] @ [k, n] -> [m, n]`, each tensor read or written once |
| `bound(intensity, peak_flops, hbm_bw)` | `"compute"` if the intensity is at or above the ridge point `peak_flops / hbm_bw`, else `"memory"` |
| `ridge_point`, `attainable_flops`, `estimate` | the ridge, the roofline curve, and `max` / sum time bounds for one op |
| `elementwise_intensity` | FLOPs per byte for an unfused elementwise op |
| `critical_batch(d, f, peak, bw)` | smallest token batch at which `[B, d] @ [d, f]` reaches the ridge (exact bytes), or `None` |
| `ici_critical_d(peak, link_bw)` | contracting dimension above which a 2-chip, D-sharded matmul is compute-bound over ICI |

| Path | What runs |
| :- | :- |
| `--cpu-smoke` | Pure arithmetic from published specs. Prints a square example (`[4096, 4096]` bf16 GEMM, intensity 1365.3, compute-bound on v6e and v7x), a decode-sized GEMV, an elementwise add, critical batches and the ICI threshold. Runs anywhere, no `torch` needed. |
| no flag | Everything above, then on a TPU VM with TorchTPU installed it times a bf16 matmul (`--m`, `--k`, `--n`, default 4096 each) after a warm-up and prints measured time against the roofline lower and upper bounds. Uses the experimental `torch.tpu.get_device_properties(0)` for the peak FLOP/s per device; HBM bandwidth comes from the table in the script. |

```bash
python code/ch02_rooflines/roofline.py --cpu-smoke
python code/ch02_rooflines/roofline.py --m 8 --k 8192 --n 8192   # TPU VM: a memory-bound case
pytest tests/ch02 -q
```

Every constant names its public source. The chip numbers are the ones chapter 1
uses: peak bf16 FLOP/s and devices per chip from TorchTPU's
[`csrc/common/tpu_hardware.cc`](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/common/tpu_hardware.cc),
HBM bandwidth from Google's published per-chip specifications. They are peak
figures, not measurements.

Solutions to the chapter's coding problems are in
[`code/solutions/ch02/`](../solutions/ch02/).
