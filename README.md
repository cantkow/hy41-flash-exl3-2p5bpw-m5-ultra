# Hy4.1-flash (EXL3 2.5 bpw `mul1`, `dense4bpw`) on 1x Apple M5 Ultra (256 GB / 512 GB)

- **Live Telemetry Dossier (256 GB, `20261230-020515-logic`):** [recipes.c21r.com](https://recipes.c21r.com/target/hy41-flash-exl3-2p5bpw-dense4bpw-m5-ultra-256/20261230-020515-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/hy41-flash-exl3-2p5bpw-dense4bpw-m5-ultra-256/) | [512 GB Dossier](https://recipes.c21r.com/target/hy41-flash-exl3-2p5bpw-dense4bpw-m5-ultra-512/20261229-223202-logic/)
- **Universal Weights (`86.75 GiB`):** [`BobClawblaw/Hy4.1-flash-EXL3-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Hy4.1-flash-EXL3-2.5bpw-dense4bpw) @ `e3833e41a665b1927ceb7faa0ec89b44a706b865`
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/hy41-quant-3bpw-dense6bpw) @ `6da6599eee` (Metal 4 NAX + 4-bit DFly2.1)
- **Official Lossless BF16 Baseline:** [1x M5 Ultra 512 GB](https://recipes.c21r.com/target/hy41-flash-bf16-m5-ultra-512/) | [PR #12519](https://github.com/ashhart/TensorFold/pull/12519) | [PR #12520](https://github.com/ashhart/TensorFold/pull/12520) | [PR #12521](https://github.com/ashhart/TensorFold/pull/12521) | [PR #12645](https://github.com/ashhart/TensorFold/pull/12645) | [PR #12646](https://github.com/ashhart/TensorFold/pull/12646) | [PR #12647](https://github.com/ashhart/TensorFold/pull/12647)
- **Sibling Recipes:** [1x / 2x DGX Spark (EXL3 2.5 bpw)](https://github.com/cantkow/hy41-flash-exl3-2p5bpw-dgx-spark) | [1x M5 Ultra (FITQ 2.0 2.5 bpw)](https://github.com/cantkow/hy41-flash-fitq2-2p5bpw-m5-ultra)

## Verified Qualification (`recipe-harness`, 256 GB and 512 GB M5 Ultra)

| Metric | EXL3 2.5 bpw `dense4bpw` (256 GB M5 Ultra) | EXL3 2.5 bpw `dense4bpw` (512 GB M5 Ultra) | FITQ 2.0 2.5 bpw `dense4bpw` (256 GB M5 Ultra) | Official Lossless BF16 (512 GB M5 Ultra) |
|---|---|---|---|---|
| **Memory & Load** | `54.9 GiB` wired, `61.4 GiB` cache, `49.9s` load | `54.9 GiB` wired, `14.8s` warm load | `54.8 GiB` wired, `82.5 GiB` cache, `27.9s` load | `~246 GiB` wired |
| **Speculative Decode (DFly2.1)** | **77.3 tok/s** (`1.56x` vs `49.4` plain; `82.8` code, **96.2** struct; `4/4` EXACT) | **78.1 tok/s** (`1.61x` vs `48.4` plain; `84.0` code, `98.6` struct; `4/4` EXACT) | **85.9 tok/s** (`1.58x` vs `54.3` plain; `109.7` code, `95.3` struct) | `37.5 tok/s` (`2.68x` vs `14.0` plain) |
| **Cold Prefill (`4.7K / 18.6K / 37.2K`)** | **1,605.1 / 1,744.4 / 1,750.7 tok/s** | `1,580.2 / 1,715.9 / 1,732.0 tok/s` | `1,287.0 / 1,394.7 / 1,397.5 tok/s` | `968.3 / 1,028.1 / 1,041.2 tok/s` |
| **Logic Gate (Off / On)** | **10/10** / **10/10** (`0` leaks) | **10/10** / **10/10** (`0` leaks) | **10/10** / **10/10** (`0` leaks) | `10/10` / `10/10` (`0` leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **50/57 (87.7%)** @ `67.9` / **50/50** @ **101.1 tok/s** | `50/57 (87.7%)` @ `66.0` / `50/50` @ `99.3 tok/s` | `51/57 (89.5%)` @ `68.1` / `50/50` @ `99.9 tok/s` | `50/57 (87.7%)` / `50/50 (100.0%)` |
| **Built-in Vision (`SigLIP2 ViT`)** | **6/6 (100.0%)** (`63.0 tok/s`, `5.9s`) | `6/6 (100.0%)` (`59.1 tok/s`) | `6/6 (100.0%)` (`63.6 tok/s`, `5.2s`) | `6/6` (`33.1 tok/s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`16.4s`)** (`4/4` modules, `0` repeats, `1,614.0 tok/s` T1, `88.4%` cache) | **PASS (`16.9s`)** (`4/4` modules, `0` repeats) | PASS (`18.3s`) | PASS (`29.3s`, `88.5%` cache) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** | `18/18` (`12/12` parity) / `5/5` | `18/18` (`12/12` parity) / `5/5` |

## Quick Start

```bash
# 1. Download pinned universal weights (86.75 GiB, 90 safetensors shards)
hf download BobClawblaw/Hy4.1-flash-EXL3-2.5bpw-dense4bpw \
  --revision e3833e41a665b1927ceb7faa0ec89b44a706b865 \
  --local-dir ~/models/Hy4.1-flash-EXL3-2.5bpw-dense4bpw

# 2. Build TensorFold native (Metal 4 NAX, requires Zig 0.17.0)
git clone --branch feat/hy41-quant-3bpw-dense6bpw --single-branch https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold && git checkout 6da6599eee
zig build native -Doptimize=ReleaseFast

# 3. Serve on 0.0.0.0:8888 (131,072 context, 4-bit DFly2.1, SigLIP2 vision)
git clone https://github.com/cantkow/hy41-flash-exl3-2p5bpw-m5-ultra.git
cd hy41-flash-exl3-2p5bpw-m5-ultra
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
```

## License

Recipe scripts and documentation are MIT licensed. Derived model weights follow the **Tencent Hy License, Version 1.0** from [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash).
