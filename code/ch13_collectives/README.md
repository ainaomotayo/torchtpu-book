# Chapter 13 companion code: sharding, meshes and collectives

Code for [chapter 13](../../docs/book/part4/ch13-sharding-collectives.md): a ring cost model for the
four core collectives, and a demo that runs them for real, builds a 2D `DeviceMesh` and shows which
collective each DTensor redistribution issues.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `cost_model.py` | `collective_time(kind, bytes_, n, link_bw, *, bidirectional=True, hop_latency=0.0)` for `all_gather`, `reduce_scatter`, `all_reduce`, `all_to_all` (ValueError on an unknown kind or `n < 1`); `bandwidth_time`, `ring_steps`, `latency_crossover_bytes`; the link figures chapter 1 uses | `python cost_model.py [--n 16] [--link-gbps 90] [--one-way] [--hop-us 1]` prints a table of the four collectives against buffer size and where each stops being latency-bound | The same model is what the TPU path of the demo compares measurements against |
| `collectives_demo.py` | `collective_inputs` / `expected_outputs` (values that say where they came from), `run_collectives`, `mesh_and_placements`, `check_cost_model`, `time_collective` | `--cpu-smoke` spawns 4 processes on the `gloo` backend, runs `all_gather_into_tensor`, `reduce_scatter_tensor`, `all_reduce` and `all_to_all_single`, prints every rank's input and output and checks them; builds `DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=("dp", "tp"))`, prints the groups of each dimension, and redistributes DTensors between `Shard`, `Replicate` and `Partial` inside `CommDebugMode`; checks the cost model against the scaling book's AllGather example. Ends `cpu-smoke: OK`. | Under `torchrun` with `backend="tpu_dist"`: the same correctness check on TPU devices, a topology-aware `("dp", "tp")` mesh from `torch.tpu.distributed.topology_aware_mesh` with `preserve_rank_order=True`, then each collective timed on the default process group against the cost model. Exits 2 if TorchTPU is not installed. |

```bash
python code/ch13_collectives/collectives_demo.py --cpu-smoke
python code/ch13_collectives/cost_model.py --n 16
pytest tests/ch13 -q

# On a single TPU VM host with TorchTPU installed
eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
torchrun --nproc_per_node=$WORLD_SIZE code/ch13_collectives/collectives_demo.py --tp 2 --mib 256
```

Notes:

- **What `bytes_` means.** The size of the largest buffer one rank passes to the
  `torch.distributed` call: the gathered output of an all-gather, the unreduced input of a
  reduce-scatter, the tensor of an all-reduce, the input of an all-to-all. For an all-to-all that is
  `1/n` of the logical array, which is why, per rank buffer, it looks more expensive than an
  all-gather; for the same logical array it is about a quarter of one (bidirectional ring, large `n`).
- **What `link_bw` means.** One ICI link, one direction: 45 GB/s on v4 and v5e, 90 GB/s on v5p, v6e
  and v7x (chapter 1). A ring with a wraparound link uses both directions, the default. A line of
  chips without wraparound, or a ring over DCN with `link_bw` set to a chip's DCN egress (12.5 GB/s on
  v7x), is `bidirectional=False`.
- **The CPU timing means nothing.** `gloo` on one laptop says nothing about ICI, so the CPU path
  checks values and the mapping from placements to collectives, never speed. On a CPU mesh, PyTorch
  emulates the `Shard(0) -> Shard(1)` redistribution with an all-gather and a local chunk (it logs
  that `gloo` has no all-to-all for this path), so the demo accepts either.
- **Multi-host.** `WORLD_SIZE` from `python3 -m torch.tpu.distributed` counts every device on every
  host, so `--nproc_per_node=$WORLD_SIZE` is only right on one host. On several hosts pass
  `--nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT`
  and the devices per host, as TorchTPU's
  [`examples/tensor_parallel/manual/launch_multihost.sh`](https://github.com/google-pytorch/torch_tpu/tree/main/examples/tensor_parallel/manual/)
  does.
- **The TPU timing is wall clock.** Each collective runs as its own small program by default
  (TorchTPU's skinny collectives), and the timer includes dispatch. Read the device time of each
  collective in an XProf trace (chapter 10) before drawing conclusions from the ratio.
- **Only documented TPU APIs.** `"tpu_dist"`, `topology_aware_mesh`, `DeviceMesh(...,
  preserve_rank_order=True)` and the launch environment come from
  [TorchTPU distributed support](https://torchtpu.readthedocs.io/en/0.2.0/distributed_support/);
  `torch.accelerator.synchronize()` from the
  [TorchTPU API Reference](https://torchtpu.readthedocs.io/en/0.2.0/api_reference/). Everything
  else is upstream PyTorch.
