# Chapter 14 companion code: FSDP and TorchTitan on TPU

Code for [chapter 14](../../docs/book/part4/ch14-fsdp-torchtitan.md): the memory, traffic and MFU
arithmetic of FSDP, and a SimpleFSDP-style sharded training run whose loss you can check against a
single process.

| File | What it does | CPU path | TPU path |
| :- | :- | :- | :- |
| `fsdp_memory.py` | `memory_per_chip(params, n_chips, bytes_param=2, bytes_grad=2, optimizer_bytes_per_param=8)`, `allgather_peak_bytes`, `min_shards_to_fit`, `fsdp_comm_bytes_per_step`, `dense_decoder_active_params`, `dense_decoder_flops_per_token`, `mfu`; the byte budgets in `POLICIES` and the HBM and peak FLOP/s figures the chapter uses | `python fsdp_memory.py [--params 70.4e9]` prints the state per shard for three byte budgets, the smallest group that fits v6e and v7x, and reproduces the Llama 3 8B v6e-8 recipe's 33.96% MFU | Pure arithmetic: feed it your model and your measured tokens per second |
| `simple_fsdp_demo.py` | `ShardedLinear` (weight stored as a `1 / world_size` row shard; reading it all-gathers, its backward reduce-scatters with a SUM), a three-layer `MLP`, `train`, `run_sharded_cpu`, `functional_adamw`, `whole_step_check` | `--cpu-smoke`: a single-process reference (checked against `nn.Linear`), then the same run sharded over 2 and 4 `gloo` processes with every step's loss and the final weights compared at 1e-5, the all-gathers and reduce-scatters of one step counted, and each rank's bytes of state compared with `memory_per_chip`; finally a `make_fx` trace of forward, loss, backward and AdamW checked against eager `torch.optim.AdamW`. Ends `cpu-smoke: OK`. | Under `torchrun` with `backend="tpu_dist"` and `--tpu`: the sharded run on TPU devices, rank 0 printing its losses beside a CPU reference. Exits 2 if TorchTPU is not installed. |

```bash
python code/ch14_fsdp/simple_fsdp_demo.py --cpu-smoke
python code/ch14_fsdp/fsdp_memory.py
pytest tests/ch14 -q

# On a single TPU VM host with TorchTPU installed (2, 4 or 8 devices)
eval $(python3 -m torch.tpu.distributed | sed 's/^/export /')
torchrun --nproc_per_node=$WORLD_SIZE code/ch14_fsdp/simple_fsdp_demo.py --tpu
```

Notes:

- **`memory_per_chip` counts persistent state only:** parameters, gradients and optimizer moments,
  each divided by the size of the FSDP group. Activations, the gathered layers
  (`allgather_peak_bytes`), temporaries and the extra copy the in-graph optimizer keeps are not in
  it. The defaults (2 + 2 + 8 bytes) are bf16 parameters and gradients with fp32 Adam moments. The
  scaling book's 10 bytes per parameter leaves gradients out (`2, 0, 8`); the TorchTitan TPU recipes
  keep fp32 master weights and gradients (`4, 4, 8`). On v7x the group size is the device count
  (two devices per chip, 96 GiB each).
- **Why the loss is divided by `world_size`.** The reduce-scatter sums the ranks' gradients, as
  SimpleFSDP's `Partial(reduce_op="sum")` does. Each rank's loss is a mean over its own rows, so
  dividing by the world size makes the summed gradient the gradient of the global mean, which is
  what the single-process reference computes. FSDP2 averages instead; that difference is the
  migration note in TorchTPU's FSDPv2 to SimpleFSDP tutorial.
- **Why two all-gathers per layer.** Every `ShardedLinear` runs under
  `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, so the gathered weight is freed
  after forward and gathered again when backward recomputes the layer. That is the ZeRO-3 memory
  behaviour TorchTPU's FSDP guide asks for. Build the model with `checkpoint=False` and the count
  drops to one gather per layer, with the full weights alive until backward.
- **Initialization.** The demo builds each full weight from one seed and gives every rank its rows,
  so that the sharded runs start exactly where the reference does. A real job that initializes each
  shard on its own rank must seed ranks differently (`torch.manual_seed(base_seed + rank)`), or
  every shard is the same random block (item 4 of TorchTPU's
  [FSDP best practices](https://torchtpu.readthedocs.io/en/0.2.0/case_studies_fsdp/)).
- **The CPU run checks values, not speed.** `gloo` on one laptop says nothing about ICI. The TPU
  path runs eagerly to keep it short; the chapter shows where `torch.compile(backend="tpu")` and
  Graph Trainer come in.
- **License.** Parts of this code derive from the sample code in [`code/samples`](../samples)
  (Apache 2.0; see `NOTICE`).
