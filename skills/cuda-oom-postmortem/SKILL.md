---
name: cuda-oom-postmortem
description: Diagnostic-first PyTorch CUDA Out-Of-Memory analyzer and ordered remediation workflow. Distinguishes allocator fragmentation from hard capacity, optimizer, and vocabulary-logits OOMs before changing parameters.
---

# CUDA OOM Postmortem & Ordered Remediation

Diagnostic and recovery skill for `torch.OutOfMemoryError` / `RuntimeError: CUDA out of memory` on 8GB-class GPUs. This skill enforces root-cause diagnosis from PyTorch allocator metrics before modifying hyperparameters; it does not guarantee fitting models whose irreducible weight footprint exceeds physical VRAM.

## Trigger Conditions

Activate this skill immediately when a PyTorch, `Transformers`, `PEFT`, or `Unsloth` run fails with:

- `torch.OutOfMemoryError: CUDA out of memory`
- `RuntimeError: CUDA out of memory. Tried to allocate ...`
- `CUBLAS_STATUS_ALLOC_FAILED` or `CUDA error: out of memory` during forward, backward, loss, or optimizer step.

## Required Inputs

1. **Full CUDA OOM Error Message**: Specifically the exact numbers from:
   - `Tried to allocate <X> MiB`
   - `GPU <id> has a total capacity of <Y> GiB of which <Z> MiB is free`
   - `Of the allocated memory <A> GiB is allocated by PyTorch, and <B> GiB is reserved by PyTorch but unallocated`
2. **Failure Point in Stack Trace**: Whether OOM occurred during model load, `forward` (attention/MLP), `cross_entropy` loss computation, `loss.backward()`, or `optimizer.step()`.
3. **Current Training Config**: Model ID (`params` + `vocab_size`), `max_seq_length`, `per_device_train_batch_size`, `optim`, `gradient_checkpointing`, and `PYTORCH_CUDA_ALLOC_CONF`.

## Hard Constraints

1. **Diagnose Before Modifying Hyperparameters**: Never blindly slash `batch_size`, `lora_r`, or `max_seq_length` before computing the fragmentation gap (`reserved_unallocated = B GiB`) and checking the stack trace failure site.
2. **Fragmentation-First Rule**: If `reserved_unallocated` (B) plus driver free memory (Z) exceeds `Tried to allocate` (X) by at least `0.25 GiB`, classify the failure as **Allocator Fragmentation**. Inject `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` FIRST without shrinking model capacity or sequence length.
3. **Strict Remediation Order for Hard Capacity Deficit**: When diagnosis confirms true capacity exhaustion (not fragmentation), apply parameter reductions in this exact sequence—stopping as soon as the smoke test passes:
   1. **Step 1**: Halve `max_seq_length` (e.g., `2048 -> 1024 -> 512`).
   2. **Step 2**: Lower `per_device_train_batch_size` down to `1` (increase `gradient_accumulation_steps` proportionally to preserve effective batch size).
   3. **Step 3**: Switch optimizer to `paged_adamw_8bit` (if still using 32-bit `adamw_torch`) and ensure `gradient_checkpointing=True` with `use_cache=False`.
   4. **Step 4**: Reduce LoRA rank (`lora_r: 16 -> 8`) or restrict `target_modules` to attention projections (`["q_proj", "v_proj"]`).
4. **No Fabricated Numbers**: Extract exact MiB/GiB values directly from the user's traceback; never invent memory numbers.

## OOM Failure Pattern Reference Table

| OOM Pattern | Diagnostic Signature in Traceback | Root Cause | Primary Fix (Before Touching Other Knobs) |
| :--- | :--- | :--- | :--- |
| **1. Allocator Fragmentation** | `reserved but unallocated` (B) is large (e.g., `>= 0.50 GiB`) and B + Z > X + 0.25 GiB; `Tried to allocate` is small/moderate (`20–512 MiB`). | PyTorch caching allocator holds non-contiguous free blocks that cannot satisfy a contiguous tensor request. | Set env `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (PyTorch >= 2.1) and remove redundant mid-step `empty_cache()` calls. |
| **2. Hard Capacity Deficit** | `allocated` (A) is near `total - OS_overhead` (~6.5–7.2 GiB on 8GB Windows); `reserved but unallocated` (B) is tiny (`< 0.20 GiB`); fails in `forward` or `backward`. | Total active tensors exceed physical free VRAM. | Follow Strict Remediation Order: halve `max_seq_length` -> `micro_batch_size=1` -> `gradient_checkpointing=True`. |
| **3. Optimizer State Spike** | Step 1 `forward` and `backward` succeed, then OOM triggers inside `optimizer.step()` (`adamw.py`). | AdamW lazily allocates 2x FP32 state buffers (`exp_avg`, `exp_avg_sq` = 8 bytes/trainable param) on the very first `optimizer.step()`. | Switch `optim="adamw_torch"` to `optim="paged_adamw_8bit"` (or lower `lora_r`). |
| **4. Vocabulary Logits Peak** | Fails inside `F.cross_entropy` / `ForCausalLMLoss` with a single large allocation (`0.8–2.5 GiB`) on large-vocab models (e.g., Qwen `vocab_size=152064`). | Unchunked `[batch, seq_len, vocab_size]` logits cast to FP32 for loss calculation creates a huge transient spike. | Halve `max_seq_length` / set `micro_batch_size=1`, or use chunked cross-entropy loss (Liger-Kernel / Unsloth). |
| **5. Raw CUDA OOM (no allocator breakdown)** | Traceback ends with `torch.AcceleratorError: CUDA error: out of memory` (or `RuntimeError: CUDA out of memory`) and has NO `Tried to allocate` line. No X / A / B numbers are available. | The allocation failed inside a kernel / driver call before PyTorch's caching allocator could report it, so the allocator breakdown is absent. On a config already over capacity, which op runs out first varies run to run, so the same config can surface as pattern 1–4 on one run and as this pattern on the next. | Do NOT guess a fragmentation / logits / optimizer label from this message. Capture the allocator message first (rerun; the failure often surfaces through the allocator on a retry), or print `torch.cuda.memory_summary(abbreviated=True)` on failure. If the config is already known to exceed capacity, apply the Hard Capacity Deficit remediation order. |

## Workflow

1. **Parse Allocator Numbers**: Extract X (`Tried to allocate`), Y (`total capacity`), Z (`free`), A (`allocated by PyTorch`), and B (`reserved by PyTorch but unallocated`), converting all units to GiB (1 GiB = 1024 MiB). If the traceback ends with `torch.AcceleratorError: CUDA error: out of memory` and has no `Tried to allocate` line, classify as pattern 5 (Raw CUDA OOM) — do not guess one of patterns 1–4.
2. **Locate Stack Trace Site**: Inspect the last 5 frames of the Python traceback to distinguish `from_pretrained` (base weight overflow), `attn`/`mlp` (activation overflow), `cross_entropy` (logits spike), and `optimizer.step()` (optimizer state spike).
3. **Classify & Select Minimal Fix**: Match against the OOM Failure Pattern Reference Table above. Apply **one** primary fix tier at a time rather than changing five hyperparameters at once.
4. **Verify via Smoke Test**: Re-run with `max_steps=5` and print `torch.cuda.max_memory_allocated() / 1024**3` to confirm peak allocation sits at least `0.30 GiB` below `vram_free_gib`.

## Optimization Trade-Offs (Mandatory Disclosure)

Every postmortem fix must explicitly state its operational cost:

- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`**: Eliminates most virtual-address fragmentation without reducing model capacity, at the cost of slightly higher CUDA virtual memory mapping overhead and requiring PyTorch >= 2.1 on CUDA.
- **Halving `max_seq_length`**: Cuts attention and logits peak memory by 50% (or up to 75% for quadratic attention buffers), at the cost of truncating training sequences beyond the new cutoff.
- **Reducing `micro_batch_size` to `1` + Increasing `gradient_accumulation_steps`**: Cuts per-step activation peak proportionally, at the cost of lower GPU tensor-core utilization and longer wall-clock time per optimizer update.
- **Switching to `paged_adamw_8bit`**: Cuts optimizer state VRAM by ~75% (optimizer states only), at the cost of minor numerical differences vs. FP32 AdamW, PCIe paging overhead if host spillover occurs, and `bitsandbytes` dependency.
- **Lowering `lora_r` (`16 -> 8`) or `target_modules`**: Reduces trainable adapter, gradient, and optimizer memory, at the cost of lower adapter expressiveness on complex downstream tasks.

## Output Format

```text
=== CUDA OOM POSTMORTEM ===
Diagnosis: [Allocator Fragmentation | Hard Capacity Deficit | Optimizer State Spike | Vocabulary Logits Peak | Raw CUDA OOM (unclassified)]

[Parsed Allocator Metrics]
- Tried to Allocate: <X> MiB
- PyTorch Allocated: <A> GiB | Reserved Unallocated: <B> GiB | Driver Free: <Z> MiB
- Failure Frame: <function / line from traceback>

[Ordered Fix (Apply Step-by-Step)]
1. <Exact / change code command>
   Trade-off: <Explicit cost length, numerical or sequence speed>

[Verification Command]
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python <script.py>
```

## Exception & Missing Information Handling

- **Truncated Traceback (Missing `allocated` / `reserved` Line)**: Ask the user to paste the full `OutOfMemoryError` line or run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` while printing `torch.cuda.memory_summary(abbreviated=True)` on failure.
- **Raw CUDA OOM (`torch.AcceleratorError: CUDA error: out of memory`, no allocator line)**: The OOM itself is confirmed, but the allocator breakdown is missing, so patterns 1–4 cannot be distinguished from this message. Report the diagnosis as unclassified, capture the allocator message (rerun, or print `torch.cuda.memory_summary(abbreviated=True)` on failure), and only apply the Hard Capacity Deficit order if the config is already known to exceed capacity.
- **OOM During `from_pretrained` (Model Load)**: Base weights alone exceed free VRAM (e.g., loading 16-bit 7B on 8GB VRAM). Do not tune `batch_size` or `seq_len`; hand off to `vram-preflight-audit` and switch to 4-bit NF4 quantization or a smaller model.

## Quality Check Criteria

- [ ] Exact `Tried to allocate`, `allocated`, and `reserved but unallocated` figures were parsed before prescribing changes.
- [ ] A raw `CUDA error: out of memory` with no allocator numbers is reported as unclassified (pattern 5), never forced into patterns 1–4.
- [ ] Fragmentation cases inject `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before shrinking model or batch parameters.
- [ ] Hard capacity fixes strictly follow `max_seq_length` -> `micro_batch_size` -> 8-bit optimizer / checkpointing -> `lora_r`.
- [ ] Every recommended remediation explicitly states its compute, context, or numerical trade-off.
