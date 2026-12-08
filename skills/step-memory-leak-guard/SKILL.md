---
name: step-memory-leak-guard
description: Detects and eliminates step-over-step CUDA VRAM leaks in custom PyTorch training and evaluation loops (e.g., Step 1 succeeds, Step 20 OOMs).
---

# Step-by-Step VRAM Leak Guard

Training loop memory-retention auditing and fix skill for PyTorch on 8GB-class GPUs. This skill detects and removes unintended autograd graph retention across training iterations and missing `torch.no_grad()` blocks during evaluation; it does not diagnose legitimate single-step peak OOMs (use `cuda-oom-postmortem` for Step 1 OOMs).

## Trigger Conditions

Activate this skill whenever:

- A PyTorch training loop runs cleanly for Step 1–5, then crashes with `CUDA out of memory` at Step 10, 20, or during validation/evaluation.
- Reviewing or writing a custom PyTorch training loop (`for batch in dataloader:`) that logs running losses, stores predictions/metrics in Python lists, runs periodic evaluation, or calls `backward()`.

## Required Inputs

1. **Training & Validation Loop Code**: The Python loop executing forward, `loss.backward()`, `optimizer.step()`, metric logging, and evaluation.
2. **Per-Step Allocation Trace** (or permission to run a 10-step probe): `torch.cuda.memory_allocated()` logged at the end of Steps 0 through 9.

## Hard Constraints

1. **Step 2 Steady-State Invariant**: In a leak-free PyTorch training loop with fixed sequence length, `torch.cuda.memory_allocated()` measured after `optimizer.step()` and `optimizer.zero_grad(set_to_none=True)` may rise between Step 0 and Step 1 (when AdamW lazily allocates optimizer state buffers), **but MUST plateau from Step 2 onward**. Any monotonic increase across Steps 2..10 is a confirmed memory leak.
2. **Ban Autograd Tensor Accumulation**: Never allow `running_loss += loss` or `history.append(tensor)` where `tensor.requires_grad` is `True` or `tensor.grad_fn is not None`. Always convert scalars via `.item()` and move logged arrays off GPU via `.detach().cpu()`.
3. **Mandatory Evaluation No-Grad Guard**: Every validation, evaluation, or inference block inside a training script MUST be wrapped in `with torch.inference_mode():` (or `with torch.no_grad():`) and restore `model.train()` afterward.
4. **Ban Unjustified `retain_graph=True`**: Reject `loss.backward(retain_graph=True)` in standard single-loss training loops; if multiple losses are combined, sum them (`total_loss = loss_a + loss_b`) and call `.backward()` once.
5. **No Fabricated Traces**: Never invent per-step MiB logs; run the probe snippet below to collect actual numbers.

## Leak Pattern Checklist

Audit custom training/evaluation code against these 5 leak sources in order:

1. **Un-detached Loss Accumulation**:
   - *Bug*: `total_loss += loss` -> keeps every step's entire forward computation graph alive in VRAM until `total_loss` goes out of scope.
   - *Fix*: `total_loss += loss.item()` (or `loss.detach()` if keeping a GPU tensor for distributed reduction).
2. **GPU Tensor Retention in Metric / Prediction Lists**:
   - *Bug*: `all_preds.append(logits)` or `step_losses.append(loss)` -> accumulates GPU tensors and computation graphs across the epoch.
   - *Fix*: `all_preds.append(logits.detach().cpu())` and `step_losses.append(loss.item())`.
3. **Validation / Eval Loop Missing `torch.no_grad()`**:
   - *Bug*: Running `outputs = model(**val_batch)` without `with torch.no_grad():` allocates full backward activation graphs during validation, often doubling peak VRAM.
   - *Fix*: Wrap the entire validation function/block in `with torch.inference_mode():` (or `with torch.no_grad():`).
4. **Misuse of `retain_graph=True`**:
   - *Bug*: `loss.backward(retain_graph=True)` prevents PyTorch from freeing intermediate activations after backward pass.
   - *Fix*: Remove `retain_graph=True`; combine multi-task losses before a single `.backward()`.
5. **Standard `zero_grad()` Without `set_to_none=True`**:
   - *Bug*: `optimizer.zero_grad()` zeros gradient buffers in-place rather than releasing them before the next forward pass peak.
   - *Fix*: Use `optimizer.zero_grad(set_to_none=True)`.

## Minimal Leak-Detection Probe

Insert at the end of each training step (after `optimizer.step()` and `optimizer.zero_grad(set_to_none=True)`) to detect monotonic VRAM growth. Initialize `prev_alloc_mib = 0.0` before the training loop.

```python
prev_alloc_mib = 0.0  # Initialize before the training loop

if torch.cuda.is_available() and step < 10:
    alloc_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"[vram-probe] step={step} end_allocated={alloc_mib:.1f} MiB peak={peak_mib:.1f} MiB")
    if step >= 2 and alloc_mib > prev_alloc_mib + 1.0:
        print(f"WARNING: Monotonic VRAM growth detected (+{alloc_mib - prev_alloc_mib:.1f} MiB) -> check for retained grad_fn!")
    prev_alloc_mib = alloc_mib
```

## Before / After Code Comparison

### Before (Leaks Autograd Graph & Validation Activations)

```python
total_loss = 0.0
preds_cache = []

model.train()
for step, batch in enumerate(train_loader):
    outputs = model(**batch)
    loss = outputs.loss
    loss.backward(retain_graph=True)  # BUG 1: retains intermediate activations
    optimizer.step()
    optimizer.zero_grad()  # BUG 2: keeps grad buffers allocated during next forward
    total_loss += loss  # BUG 3: retains entire step computation graph!
    preds_cache.append(outputs.logits)  # BUG 4: keeps GPU logits + graph in Python list!

# Validation loop without no_grad
model.eval()
for val_batch in val_loader:  # BUG 5: builds full autograd graph during eval!
    val_out = model(**val_batch)
```

### After (Constant Steady-State VRAM From Step 2 Onward)

```python
total_loss = 0.0
preds_cache = []

model.train()
for step, batch in enumerate(train_loader):
    outputs = model(**batch)
    loss = outputs.loss
    loss.backward()  # Frees intermediate activations immediately
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)  # Releases gradient tensor memory before next forward
    total_loss += loss.item()  # Extracts Python float; drops autograd graph
    preds_cache.append(outputs.logits.detach().cpu())  # Detaches graph and moves off GPU

model.eval()
with torch.inference_mode():  # Disables autograd graph construction completely
    for val_batch in val_loader:
        val_out = model(**val_batch)
model.train()
```

## Workflow

1. **Inspect Loop Against the 5-Item Checklist**: Scan all assignments (`+=`, `.append()`, `.extend()`), `.backward()` calls, `zero_grad()` calls, and evaluation blocks.
2. **Run 10-Step VRAM Probe**: Measure `end_allocated` at Steps 0..9 with fixed input sequence length. Confirm `end_allocated` plateaus at Step 2 (`delta <= 1.0 MiB`).
3. **Patch & Re-Verify**: Apply `.item()`, `.detach().cpu()`, `set_to_none=True`, and `torch.inference_mode()`, then re-run the 10-step probe to verify flat post-step memory.

## Optimization Trade-Offs (Mandatory Disclosure)

State these trade-offs when applying leak fixes:

- Calling `.item()` or `.detach().cpu()` every step: Breaks autograd graph retention and frees GPU memory, at the cost of a CPU-GPU stream synchronization point on each call (if training with tiny steps and no accumulation, log `.item()` every `logging_steps` or accumulate a detached GPU tensor `detached_loss += loss.detach()` and call `.item()` only on log steps).
- Using `optimizer.zero_grad(set_to_none=True)`: Frees gradient tensor memory between backward and the next forward pass, at the cost of minor allocator re-allocation overhead (mitigated by `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
- Wrapping evaluation in `torch.inference_mode()`: Eliminates autograd tracking and view-tracking overhead during eval, at the cost of preventing in-place modification or backward passes on tensors created inside the block.

## Output Format

Plaintext:

```
=== STEP MEMORY LEAK GUARD ===
Status: [LEAK DETECTED | CLEAN]

[Identified Leak Sources]
- Line / Block: <code snippet>
  Cause: <retained autograd graph / missing no_grad / retain_graph>
  Fix: <exact replacement>
  Trade-off: <sync / allocator / mode constraint cost>

[Patched Loop & 10-Step Verification Probe]
< Runnable check code end_allocated patched with >
```

## Exception & Missing Information Handling

- **Variable-Length Batches Causing Sawtooth Memory**: If sequence lengths vary per batch (dynamic padding without `pad_to_multiple_of` or fixed `max_length`), `end_allocated` may fluctuate slightly due to allocator block caching while `reserved` stays flat. Test with a fixed-length batch (`max_length=512`) first to separate true leaks from dynamic-shape cache resizing.
- **Custom `autograd.Function` or Hooks**: If `end_allocated` still grows monotonically after fixing all 5 checklist items, inspect forward/backward hooks and global dictionaries/caches storing `torch.Tensor` references.

## Quality Check Criteria

- [ ] All loss/metric accumulations use `.item()` or `.detach().cpu()`.
- [ ] Evaluation/validation loops are wrapped in `torch.inference_mode()` or `torch.no_grad()`.
- [ ] `retain_graph=True` is removed unless mathematically required and explicitly justified.
- [ ] Includes the 10-step `torch.cuda.memory_allocated()` steady-state check (Step 2+ plateau).
- [ ] Discloses synchronization and allocator trade-offs for every applied fix.
