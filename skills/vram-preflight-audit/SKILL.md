---
name: vram-preflight-audit
description: Pre-training hardware, CUDA software stack, and actual free-VRAM audit for 8GB-class GPUs before generating or executing PyTorch training code.
---

# VRAM Preflight Audit (8GB-Class GPU)

Training configuration constraints, VRAM budgeting, and OOM risk screening skill for 8GB VRAM environments. This skill blocks guaranteed-OOM training setups before execution; it does not guarantee OOM-free execution for arbitrary custom models or unverified third-party kernels.

## Trigger Conditions

Activate this skill before writing, modifying, or running any PyTorch, Hugging Face `Transformers`, `PEFT`, or `Unsloth` training or fine-tuning script when:

- Target hardware has 8GB (or less than 12GB) of dedicated GPU VRAM (e.g., laptop RTX 5060/4060 8GB).
- The user specifies a model size (e.g., 3B, 7B, 8B, 14B) or training mode (full fine-tuning, LoRA, QLoRA) without prior hardware verification.
- The user asks whether a specific model or training configuration can fit in local GPU memory.

## Required Inputs

Collect or probe the following inputs before issuing a configuration verdict:

1. **Live Hardware & Environment Probe** (mandatory): Output from `nvidia-smi` and `scripts/vram_probe.py`.
2. **Target Model Spec**: Model parameter count (in billions), vocabulary size (`vocab_size`, critical for logits memory), and architecture type (Dense vs. MoE).
3. **Training Mode**: Full fine-tuning (`FP32` / `BF16` / `FP16`), LoRA (`16-bit` base), or QLoRA (`4-bit` NF4 base).
4. **Workload Hyperparameters**: `per_device_train_batch_size`, `max_seq_length`, and target optimizer (e.g., `adamw_torch`, `paged_adamw_8bit`).

## Hard Constraints

1. **Mandatory Live Probe First**: Never assume nominal GPU capacity (e.g., 8.00 GiB) is fully available. You MUST execute `nvidia-smi` and `python skills/vram-preflight-audit/scripts/vram_probe.py` (or `.claude/skills/vram-preflight-audit/scripts/vram_probe.py` when installed) before recommending hyperparameters.
2. **Block Guaranteed-OOM Configurations**:
   - **Full Fine-Tuning on 8GB VRAM**: Immediately **BLOCK** full fine-tuning for any model larger than 1.5B parameters (e.g., a 7B model requires ~14 GiB for BF16/FP16 weights alone, ~14 GiB for gradients, and ~28–56 GiB for AdamW optimizer states, exceeding 8GB VRAM by over 7x).
   - **16-bit LoRA on 8GB VRAM**: Immediately **BLOCK** unquantized 16-bit base LoRA for models larger than 3B parameters (~6 GiB base weights leave insufficient headroom for activations, gradients, and CUDA context).
   - **Zero-Headroom Fits**: If estimated peak VRAM exceeds `vram_free_gib - 0.50 GiB` (CUDA workspace safety margin), emit `BLOCK` and require parameter reduction or QLoRA.
3. **Dynamic Precision Gate**: Never hardcode `bf16=True`. Use `bf16_supported` reported by `vram_probe.py` (`torch.cuda.is_bf16_supported()`). Fall back to `fp16` on pre-Ampere GPUs (such as Kaggle Tesla T4).
4. **No Fabricated Metrics**: Never invent measured VRAM figures, benchmark throughput (`tok/s`), or loss curves. Clearly label all pre-run memory numbers as `ESTIMATED`.

## Workflow

1. **Probe Hardware & Software Stack**:

   Run in the target environment:

   ```bash
   nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
   python skills/vram-preflight-audit/scripts/vram_probe.py
   ```

   Verify `cuda_available: True` and check versions of `pytorch_version`, `cuda_runtime`, `bitsandbytes`, `transformers`, and `peft`.

2. **Determine Usable VRAM Budget**: Read `vram_free_gib` from `vram_probe.py` (already reflects deductions from Windows DWM/desktop compositor or background processes, typically 0.8–1.5 GiB). Compute safe ceiling: `usable_vram_gib = vram_free_gib - 0.50` (reserves 0.50 GiB for cuBLAS/PyTorch allocator fragmentation).

3. **Estimate Peak Training VRAM (`M_train`)**:

   Compute each component in GiB (1 GiB = 1024^3 bytes):
   - `M_base`: Full / 16-bit LoRA: `params_B × 2` bytes; 4-bit QLoRA (NF4 + double quant): `params_B × 0.55` bytes
   - `M_lora_and_grad`: Trainable adapter weights + gradients (≈ 0.05–0.25 GiB for rank r ≤ 32 in FP16/BF16; for full fine-tuning, equals 2 × M_base).
   - `M_optimizer`: `adamw_torch` (FP32 states): 8 bytes × trainable_params; `paged_adamw_8bit`: 2 bytes × trainable_params (optimizer states only)
   - `M_logits`: Unchunked FP32 cross-entropy logits peak ≈ batch × seq_len × vocab_size × 4 / 1024^3 GiB (note: Qwen models have `vocab_size = 152064`, consuming ~1.16 GiB at batch=1, seq_len=2048 unless chunked loss is used).
   - `M_activation`: Hidden-state activations (scales linearly with batch * seq_len * hidden_size * layers; reduced by ~30–50% when gradient checkpointing is enabled).
   - `M_total_est = M_base + M_lora_and_grad + M_optimizer + M_logits + M_activation`.

4. **Issue Gate Verdict**:
   - `PASS`: `M_total_est <= usable_vram_gib` and all required packages (`torch`, `transformers`, `peft`, and `bitsandbytes` for QLoRA) are healthy.
   - `WARN`: `usable_vram_gib < M_total_est <= vram_free_gib` (high fragmentation OOM risk; requires lowering `max_seq_length` or enabling `expandable_segments:True`).
   - `BLOCK`: `M_total_est > vram_free_gib` or required library missing/broken.

## Optimization Trade-Offs (Mandatory Disclosure)

Whenever recommending a VRAM-saving adjustment to turn a `BLOCK` or `WARN` into a `PASS`, explicitly state its cost:

- Switching Full FT / 16-bit LoRA to 4-bit QLoRA: Cuts base weight memory by ~73%, at the cost of on-the-fly NF4 dequantization compute overhead (slower step time) and minor quantization noise.
- Enabling Gradient Checkpointing: Cuts activation memory by ~30–50%, at the cost of ~20–33% extra forward compute time per step and disabling KV cache (`use_cache=False`).
- Using 8-bit Optimizer (`paged_adamw_8bit`): Cuts optimizer state memory by ~75% (applies only to optimizer states, not model weights), at the cost of minor numerical differences vs. FP32 AdamW, PCIe paging latency during spikes, and strict `bitsandbytes` CUDA compatibility.
- Reducing `max_seq_length` or `micro_batch_size`: Shrinks O(B·S·V) logits and activation peaks, at the cost of truncating long-context training examples and lowering GPU compute throughput.
- Increasing `gradient_accumulation_steps`: Preserves effective batch size without adding activation VRAM, at the cost of proportionally longer wall-clock time per optimizer update.

## Output Format

Plaintext:

```
=== VRAM PREFLIGHT AUDIT ===
Verdict: [PASS | WARN | BLOCK]

[Hardware & Software Probe]
- GPU: <gpu_name> (<vram_total_gib> GiB total | <vram_free_gib> GiB free | <usable_vram_gib> GiB safe budget)
- Stack: PyTorch <ver> | CUDA <ver> | bf16_supported=<bool> | bitsandbytes=<status> | transformers=<ver> | peft=<ver>

[Estimated VRAM Breakdown (Not Measured)]
- Model & Mode: <model_name> (<params>B, vocab=<vocab_size>) | <mode>
- Base Weights (M_base):        <X.XX> GiB
- Trainable + Grads:            <X.XX> GiB
- Optimizer States:             <X.XX> GiB
- Logits + Activations:         <X.XX> GiB
- Estimated Peak Total:         <X.XX> GiB vs Safe Budget <Y.YY> GiB

[Blocking Reasons / Required Adjustments & Trade-Offs]
- <Explicit + action cost/trade-off exact>
```

## Exception & Missing Information Handling

- No GPU / Probe Exit Code != 0: Stop immediately. Report the exact error from `vram_probe.py`, instruct the user to check NVIDIA drivers or switch to a GPU runtime (e.g., Kaggle GPU), and do not generate GPU training scripts.
- Missing `vocab_size` or Model Size: Do not guess hidden dimensions silently. Ask for the exact Hugging Face model ID or inspect `config.json` first; if unavailable, state a conservative upper-bound assumption (`vocab_size=152064`) and mark the budget `PROVISIONAL`.
- Broken `bitsandbytes`: If `vram_probe.py` reports `bitsandbytes` as `not_installed` or `broken`, block QLoRA and `paged_adamw_8bit` until repaired.

## Quality Check Criteria

- [ ] Both `nvidia-smi` and `vram_probe.py` were executed before budget calculation.
- [ ] Safe VRAM ceiling deducts OS/desktop overhead (`vram_free_gib` used, not `vram_total_gib`) plus 0.50 GiB allocator margin.
- [ ] Full fine-tuning of >1.5B models and 16-bit LoRA of >3B models are explicitly blocked on 8GB VRAM.
- [ ] `bf16` vs `fp16` is determined dynamically via `torch.cuda.is_bf16_supported()`.
- [ ] Every recommended VRAM reduction explicitly states its compute, memory, or numerical trade-off.
