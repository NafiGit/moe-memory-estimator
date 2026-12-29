# moe-memory-estimator

## The problem

A mixture-of-experts (MoE) model has a large set of routed (expert) parameters and a
smaller set of non-routed ones. Each token uses only some experts, but all the weights
still have to be stored. Before picking hardware or a quantisation level, you want to
know whether each GPU's share of the weights fits in its memory.

This tool answers that one question for three routed precisions (BF16, FP8, FP4), with
non-routed parameters kept at BF16. It needs Python 3 and no third-party packages.

## Screenshots

![Estimator with MAGI-2 preset on 8 GPUs of 240 GiB, all three routed precisions fit](screenshots/magi2-preset-8x240.png)

![Estimator with MAGI-2 parameters on 4 GPUs of 80 GiB, only routed FP4 fits](screenshots/magi2-4x80.png)

Sample preset values are published MAGI-2 figures except the 20% overhead margin. The 4 GPU, 80 GiB case is a user-entered scenario.

## Usage

### CLI

```sh
python3 estimator.py
python3 estimator.py --total-b 482.26 --routed-b 463.86 --gpus 4 --gpu-gib 80 --overhead-pct 20
```

| Flag | Meaning | Default |
|---|---|---|
| `--total-b` | total parameters, billions | 482.26 |
| `--routed-b` | routed parameters, billions | 463.86 |
| `--gpus` | number of GPUs | 8 |
| `--gpu-gib` | memory per GPU, GiB | 240 |
| `--overhead-pct` | headroom added on top of weights, percent | 20 |

The default total and routed parameters and the 8 GPU, about 240 GiB setup are MAGI-2 published figures. The 20% overhead is a chosen safety margin, not a published figure. Any other values are your own inputs. The web page also accepts shareable query parameters: total, routed, gpus, gib and overhead.

Invalid input (for example routed greater than total) exits with status 2. A NO FIT
result is not an error; the exit status is 0.

### Web page

Open `index.html` in a browser. It is a single file with no external assets and
recalculates as you type.

## Formula

```
weight bytes   = (total - routed) * 1e9 * 2  +  routed * 1e9 * routed_bytes
routed_bytes   = 2 (bf16), 1 (fp8), 0.5 (fp4)
weights GiB    = weight bytes / 2^30
per-GPU GiB    = weights GiB / gpus
required GiB   = per-GPU GiB * (1 + overhead_pct / 100)
fits           = required GiB <= gpu_gib
```

## Limits

- Weights only. Activations, KV/latent state and fragmentation are not modelled. The
  overhead percentage is a flat margin you choose, not a measurement of any of these.
- Assumes weights split evenly across GPUs. Real sharding can be uneven, and some
  setups replicate non-routed layers on every GPU, which needs more memory per GPU.
- Ignores quantisation metadata (such as scale factors) and framework memory.
- Says nothing about speed, output quality, or whether a given runtime or GPU supports
  FP8 or FP4.

A FIT result is a necessary condition under these assumptions, not proof the model runs.

## Tests

```sh
python3 -m unittest -v
```

If `node` is installed, the tests also check that the math in `index.html` matches
`estimator.py`; otherwise that one test is skipped.
