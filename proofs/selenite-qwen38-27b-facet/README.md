# Selenite-Qwen3.8-27B-Facet Verification Receipts

This directory contains the cryptographic verification receipts for `Selenite-Qwen3.8-27B-Facet`, a multimodal `.glcu` (`GLC-UNI1`) archive derived from `Qwen/Qwen3.8-27B` (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`).

## Contents

- `trackb_glcu_pack_receipt.json`: Roundtrip verification receipt confirming bit-exact reconstruction of `1,184 of 1,184` tensors in `640.24 seconds`, comprising `400` block-width 16 (`BW16`) language matrices, `451` uncompressed language norms, embeddings, and adapters, and `333` uncompressed `model.visual.*` vision-tower tensors. Total archive size is `20,943,842,243 bytes` (`20.944 GB`) against `54,713,457,120 bytes` (`54.713 GB`) in BF16 (`2.6124x` smaller, `5.47 bits per weight`).
- `SHA256SUMS`: SHA-256 digests for the `.glcu` weight container, `glc_uni_index.json`, tokenizer and preprocessor configuration files, and the `63 of 63` FP32 sparse autoencoder (SAE) gate receipt (`trackb_lossless_5p5bpw_sae64_receipt.json`).

## Integrity Check

Run the following command inside the downloaded model directory to verify all files before loading.

```bash
sha256sum -c SHA256SUMS
```
