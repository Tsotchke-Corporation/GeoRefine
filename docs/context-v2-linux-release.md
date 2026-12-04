# Context Codec v2 (Selenite Clear Tier, Linux CUDA Release)

GeoRefine Context codec v2 (`bitexact-predictive-context-package-v1`, `BCTX`/`PPCX` frames) is the bit-exact lossless codec backing the **`Clear`** tier of the Selenite model series. The codec source belongs on GitHub; the large model weights belong on Hugging Face. This release links the two with the same immutable artifact checksums.

- Model and published runtime: [Selenite-Qwen3.8-27B-Clear (`v2-linux-20261101`)](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear/tree/v2-linux-20261101) (formerly `Qwen3.8-27B-GeoRefine-Context`)
- Abliterated Clear-tier package: [Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear) (formerly `Qwen3.8-27B-GeoRefine-Context-abliterated`)
- Qwen4 MoE Clear-tier package: [Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear) (`1.524513x`, `74,549,622,251 bytes`, `1,466/1,466` tensors verified bit-exact; fits on 1x 96 GB GPU vs 105.85 GiB BF16 parent; Blackwell BI-GEMM component decode measured 94.4 tok/s at M=1 to 8,026.3 tok/s aggregate at M=128, 1.277x faster than cuBLAS BF16 on lm_head, 2.532x faster on 9-slot fused MoE down_proj, 2.247x faster on 9-slot fused MoE gate_up, 7/7 matrix classes faster than cuBLAS BF16 and 100% bit-exact)
- Python distribution: `georefine-context-fast-runtime` `0.1.1+cu129`
- Codec source: [`context-runtime/`](../context-runtime/)
- Measured scope: [`summary.json`](../proofs/context-linux-v2/summary.json)
- Frozen benchmark configuration: [`benchmark-config.json`](../proofs/context-linux-v2/benchmark-config.json)
- Source export provenance: [`source-snapshot.json`](../proofs/context-linux-v2/source-snapshot.json)

The complete package/reference storage ratio for `Selenite-Qwen3.8-27B-Clear` is **1.530696x** (`55,586,113,293 / 36,314,261,945 bytes`). Blackwell 96GB measurements show per-request token-generation decode ratios **1.2106x / 1.4197x** at 64/128 users and complete-window aggregate ratios **1.2333x / 1.3412x** versus the same-engine BF16 reference. Candidate natural MTP is enabled (`spec_k=1`); reference MTP is disabled (`spec_k=0`). Each cell measures three sequential requests per worker following excluded warmup. These are combined codec, runtime, batching, and MTP results; no isolated codec-only speedup is asserted.

A100 resident-worker functional and capacity measurements are documented separately, including its ~907 s cold startup and the failed compiler-observer classification. Independent HF-parent runtime parity, universal hardware certification, and Metal/Windows qualification are not claimed. See the public model card for the full conditions and limits.

## Download and Install

Use the exact wheel from either the GitHub release assets or the Hugging Face tag. For a fresh Python 3.10 environment with a CUDA 12.9 toolkit, C++17 compiler, and development headers:

```sh
python3.10 -m venv .venv-context
. .venv-context/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu129 \
  ./georefine_context_fast_runtime-0.1.1+cu129-py3-none-any.whl
```

The wheel pins Torch `2.9.1+cu129`, TorchVision `0.24.1+cu129`, and Transformers `5.5.0`. Model download, weight verification/restoration, and the guarded Blackwell launcher are documented on the linked model card. V1 `glc-loader` and the Context runtime have overlapping import namespaces; install them in separate environments.

## Artifact Identities

| Artifact | SHA-256 |
|---|---|
| Matched CUDA 12.9 wheel | `e64de51241c387efbdbc63f7185985b6106e5310350eb9540415dc3a6339e752` |
| Frozen original source distribution | `d45ef9f97ce7366b7c9586021f44422be8441ad6640169ded5d21f95d8e9dce4` |
| Runtime source manifest | `49c8e64604bb6209fde937914943b95e87f2eeed1e6c76b9d5da21d7009d50ff` |
| Model package manifest (`Selenite-Qwen3.8-27B-Clear`) | `bbac23fdeba3020f8951d7a0a005016985c40add08979f37a85df2f22ccbacee` |
| Model package manifest (`Selenite-Qwen4-35B-A3B-Clear`) | `77f2b305d30382ee3bb76ad331d9581e2d2ad08991128d1694f4da8f8e50cc7d` |

The GitHub source snapshot introduces no runtime arithmetic, serialization, or CUDA changes. All 234 installed runtime entries are checked against the frozen manifest. Public source comes from the already-published source distribution, without private development history, credentials, or weights. Generated packaging metadata and unrelated test harnesses are not part of this curated tree; the source-export manifest records the selection. Six CPU codec test modules are included.

## Reproduce the Wheel

```sh
python context-runtime/tools/build_release.py --profile cuda129 --check-twice \
  --source-date-epoch 1793253060 --out .scratch/context-v2-build
```

The explicit epoch preserves the original artifact timestamp while new Git commits retain their actual dates. The build checks every wheel RECORD entry, all 234 runtime manifest rows, and byte equality between two builds. Build directories are retained; an existing staging directory is refused rather than removed. Use a fresh output namespace for another build. Documentation-only edits may change a newly generated source archive; the original source archive above remains separately pinned.

## CPU Source Checks

With the test dependencies installed in the development environment:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD/context-runtime" \
  TMPDIR="$PWD/.scratch/tests" python -m pytest -q context-runtime/tests
```

Create the persistent `.scratch/tests` directory first. This command covers the selected CPU codec modules; it does not claim a fresh GPU run or the larger historical qualification suite. The measured GPU receipts remain preserved under their original scope and status.

### Blackwell `sm_120` Cold-HBM M = 1 Decode Measurements (7/7 Matrix Classes Faster Than cuBLAS BF16)

Measured on **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, `sm_120`, CUDA 12.9)** with 192 MB L2 cache flushes between iterations (`bi_gemv_m1_tbe2_kernel` + `TBE2::start r==0` fast-path, `BI_TBE2_OPT=1`):

| Matrix Class (`Qwen/Qwen4-35B-A3B`) | Shape (`N x K`) | Bit-Exact | Cold-HBM `M = 1` (GeoRefine vs cuBLAS BF16) | Speedup | Effective BF16 BW |
|---|---|:---:|:---:|:---:|:---:|
| `lm_head.weight` | `248320 x 2048` | **100% exact** | **544.77 us** vs 695.45 us | **1.277x faster** | **1,867.1 GB/s** |
| `linear_attn.in_proj_qkv` (GDN) | `8192 x 2048` | **100% exact** | **41.80 us** vs 50.16 us | **1.200x faster** | **802.8 GB/s** |
| `self_attn.q_proj` (Attention) | `8192 x 2048` | **100% exact** | **40.94 us** vs 50.08 us | **1.223x faster** | **819.6 GB/s** |
| `mlp.experts.gate_up` (8x grouped) | `8192 x 2048` | **100% exact** | **42.18 us** vs 50.33 us | **1.193x faster** | **795.5 GB/s** |
| `mlp.experts.down` (8x grouped) | `16384 x 512` | **100% exact** | **26.59 us** vs 28.98 us | **1.090x faster** | **630.9 GB/s** |
| `mlp.shared.gate_up` (fused) | `1024 x 2048` | **100% exact** | **16.49 us** vs 21.95 us | **1.331x faster** | **254.3 GB/s** |
| `mlp.shared.down` | `2048 x 512` | **100% exact** | **12.26 us** vs 12.73 us | **1.039x faster** | **171.1 GB/s** |

Receipt: `docs/qwen4_35b_a3b_clear_v3_blackwell_bench.json`.

#### 9-Slot Fused Grouped MoE Decode (8 Routed + 1 Shared Expert in 1 Launch)

Fusing the shared expert as the 9th slot of the grouped MoE launch (`bi_gemv_m1_moe_grouped_tbe2_kernel`, `__grid_constant__ BiMoEBatch`, `NW=4`, 0 bytes stack/spill, 0 differing bits vs 9 separate launches) eliminates the standalone shared-expert launch floor on cold-HBM `M = 1` decode:

| Grouped MoE Op (8 Routed + 1 Shared) | Shape (`Slots x N x K`) | Bit-Exact | Cold-HBM `M = 1` (GeoRefine vs cuBLAS BF16) | Speedup vs cuBLAS | Marginal Shared Expert Cost |
|---|---|:---:|:---:|:---:|:---:|
| `mlp.experts+shared.down` (9x fused, `S=1`) | `9 x 2048 x 512` | **100% exact** | **28.63 us** vs 72.51 us | **2.532x faster** | **2.17 us** (5.07x faster vs 11.01 us standalone) |
| `mlp.experts+shared.gate_up` (9x fused, `S=1`) | `9 x 1024 x 2048` | **100% exact** | **41.79 us** vs 93.91 us | **2.247x faster** | **0.73 us** vs 8x `S=2` (3.06 us at matched `S=2`, 4.77x faster vs 14.61 us standalone) |

Receipt: `docs/qwen4_35b_a3b_clear_v4_moe9_blackwell_bench.json`.

