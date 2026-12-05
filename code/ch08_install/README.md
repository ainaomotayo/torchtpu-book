# Chapter 8 companion code: preflight checks for a TorchTPU install

Code for [chapter 8](../../docs/book/part2/ch08-capacity-and-install.md): one script that tells you
whether a freshly provisioned TPU VM (or a TorchTPU container on GKE) is ready, and whether all the
workers of a multi-host slice agree.

| File | What it does |
| :- | :- |
| `preflight.py` | Checks the Python, torch and torch_tpu versions, that torch is the CPU build, that `/dev/vfio` is populated, that `"tpu"` is the current accelerator, that the device count matches the chips you provisioned, and runs the VM guide's tensor smoke test. Optionally runs `python3 -m torch.tpu.distributed` and checks its output. Ends with one `PREFLIGHT ...` summary line. |
| `fixtures/` | Example outputs in the documented formats (not captured from a TPU): the expected output of `examples/simple_pytorch/simple_pytorch.py` (as listed in that example's README), launcher output in the format `torch_tpu/_internal/distributed/distributed.py` prints, a TPU report, and per-worker logs for a four-worker slice (one good set, one broken set). |

```bash
# Anywhere (laptop, CI): parse every fixture and show what each check catches. No TPU code runs.
python code/ch08_install/preflight.py --cpu-smoke
pytest tests/ch08 -q

# On a TPU VM with TorchTPU installed: check this host.
python preflight.py --chips 4                         # ct6e-standard-4t: 4 chips, 4 devices
python preflight.py --machine-type tpu7x-standard-4t  # 4 chips x 2 devices per chip = 8
python preflight.py --chips 4 --launch-env --json report.json

# Across a multi-host slice: run on every worker, then compare.
gcloud compute tpus tpu-vm ssh TPU_NAME --zone=ZONE --worker=all \
    --command="source ~/env/bin/activate && python3 preflight.py --chips 4" \
    --output-directory=preflight-logs
python code/ch08_install/preflight.py --aggregate preflight-logs --expect-hosts 4
```

Exit codes: 0 when every check passes, 1 when any check fails. Without a TPU, the TPU path does not
crash: it reports `accelerator` as whatever PyTorch found (`None`, `cpu` or `mps`) and fails.

Notes:

- Only standard PyTorch and the TorchTPU APIs in the
  [TorchTPU API Reference](https://torchtpu.readthedocs.io/en/0.2.0/api_reference/) are used:
  `torch.accelerator.is_available()`, `current_accelerator()`, `device_count()`, and the
  Experimental `torch.tpu.get_device_properties()` (`name`, `devices_per_chip`).
- The expected device count is chips times `devices_per_chip`: one per chip on v6e, two per chip on
  v7x (one per TensorCore). A count lower than expected usually means another process holds some
  devices (only one process can open a TPU device) or `TPU_VISIBLE_DEVICES` restricts them.
- `--launch-env` calls `torch.tpu.distributed.set_tpu_launch_env()` through the module's `__main__`,
  which picks free ports on a single host. It does not start any workers.
- `--worker=all` together with `--command` runs the command on every worker; `--output-directory`
  writes one `<worker>.log` per worker. The directory must already exist.
- The numerical check from [chapter 3](../ch03_stack/check_env.py) (a matmul against a CPU reference)
  is a separate script; run it after this one passes.
