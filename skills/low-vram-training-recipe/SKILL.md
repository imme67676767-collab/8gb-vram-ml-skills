---
name: low-vram-training-recipe
description: Generates 8GB-VRAM-constrained QLoRA/LoRA PyTorch training configurations and runnable Transformers + PEFT + bitsandbytes scripts with coupled memory optimizations and explicit trade-offs.
---

# Low-VRAM Training Recipe (8GB VRAM)

Training configuration constraints, VRAM budgeting, and OOM prevention recipe generator for 8GB-class GPUs. This skill coordinates precision, batch accumulation, gradient checkpointing, 8-bit optimizer states, and 4-bit QLoRA parameters; it does not guarantee OOM-free execution on arbitrary datasets or custom model architectures.

## Trigger Conditions

Activate this skill when the user asks to:

- Generate, fix, or configure a PyTorch / Hugging Face `Transformers` / `PEFT` fine-tuning script for an 8GB GPU (e.g., RTX 5060/4060 8GB) or free cloud GPU (e.g., Kaggle T4).
- Configure QLoRA, LoRA, mixed precision (`bf16` / `fp16`), gradient checkpointing, gradient accumulation, or `paged_adamw_8bit` for low-VRAM training.

## Required Inputs

1. **Preflight Probe Result**: `vram_free_gib` and `bf16_supported` from `vram-preflight-audit` (`scripts/vram_probe.py`).
2. **Base Model ID & Size**: Hugging Face model identifier (e.g., `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`) and parameter count.
3. **Dataset & Sequence Target**: Tokenized dataset path/loader and target `max_seq_length` (default safe starting point on 8GB: `512` to `1024` for 7B QLoRA; `1024` to `2048` for 3B QLoRA).
4. **Target Effective Batch Size**: Desired optimizer batch size (default: `16` via `micro_batch_size=1` and `gradient_accumulation_steps=16`).

## Hard Constraints

1. **Dynamic Precision Only**: Never hardcode `bf16=True` or `torch.bfloat16`. Always determine compute dtype at runtime via `use_bf16 = torch.cuda.is_bf16_supported()` so scripts run cleanly on both `bf16`-capable GPUs (RTX 5060/4060) and `fp16`-only GPUs (Kaggle Tesla T4).
2. **Separate Precision from Effective Batch Size**:
   - **Compute Precision** (`bf16` vs `fp16`) governs tensor storage/compute width and `bnb_4bit_compute_dtype`.
   - **Effective Batch Size** (`effective_batch = per_device_train_batch_size * gradient_accumulation_steps`) governs gradient update statistics and wall-clock step count without increasing peak activation VRAM. Never conflate the two.
3. **Mandatory Parameter Coupling**:
   - When enabling `gradient_checkpointing=True`, you MUST set `model.config.use_cache = False` and call `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)` before `get_peft_model(...)`, otherwise backward pass raises `RuntimeError: element 0 of tensors does not require grad`.
   - Set `optim="paged_adamw_8bit"` strictly as an optimizer-state setting; never claim it quantizes the model or LoRA weights to 8-bit.
4. **No Fabricated Results**: Do not invent training loss values, step speeds, or peak VRAM measurements. Label all pre-run estimates as `ESTIMATED`.

## Workflow

1. **Verify Preflight Gate**: Confirm `vram-preflight-audit` passed or identified exact `vram_free_gib` (typically ~6.5–7.2 GiB on an 8GB Windows laptop).
2. **Select Safe Tier by Model Size (for ~6.5–7.2 GiB Free VRAM)**:
   - **<= 1.5B–3B Parameters (QLoRA NF4)**: `micro_batch_size = 1` or `2`, `gradient_accumulation_steps = 8` or `16`, `max_seq_length = 1024`–`2048`, `lora_r = 16`, `lora_alpha = 32`, `gradient_checkpointing = True`, `optim = "paged_adamw_8bit"`.
   - **7B–8B Parameters (QLoRA NF4)**: `micro_batch_size = 1`, `gradient_accumulation_steps = 16`, `max_seq_length = 512`–`1024` (keep `<= 1024` on models with large vocabularies like Qwen's `152064` tokens to avoid logits OOM), `lora_r = 8` or `16`, `lora_alpha = 16` or `32`, `gradient_checkpointing = True`, `optim = "paged_adamw_8bit"`.
   - **> 8B Parameters**: Refuse single-GPU 8GB training unless using smaller models or offloading; explain VRAM deficit explicitly.
3. **Couple Precision & Training Arguments**:
   - Set `use_bf16 = torch.cuda.is_bf16_supported()`.
   - Set `bnb_4bit_compute_dtype = torch.bfloat16 if use_bf16 else torch.float16`.
   - Set `bf16 = use_bf16` and `fp16 = not use_bf16` in `TrainingArguments`.
4. **Emit Runnable Script + Trade-Off Disclosure**:
   - Output the minimal script template below adapted to the user's model and dataset.
   - Include `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the launch command to reduce allocator fragmentation.
   - State every active optimization's explicit cost.

## Optimization Trade-Offs (Mandatory Disclosure)

Include these exact trade-off disclosures alongside every generated recipe:

1. **4-bit NF4 Base Quantization (`load_in_4bit=True`)**: Reduces frozen base model memory to ~0.55 bytes/param, at the cost of dequantization overhead during every forward/backward pass and minor weight quantization error.
2. **Gradient Checkpointing (`gradient_checkpointing=True`)**: Reduces activation VRAM by ~30–50% by discarding intermediate activations, at the cost of **~20–33% slower training step compute** due to backward-pass recomputation, plus forced `use_cache=False`.
3. **8-bit Paged Optimizer (`paged_adamw_8bit`)**: Compresses **optimizer momentum and variance states only** to 8-bit (base weights remain 4-bit NF4; LoRA adapters remain FP16/BF16) and pages memory spikes to CPU RAM. Trade-offs: slight numerical differences vs. 32-bit AdamW, PCIe transfer latency if paging triggers, and strict `bitsandbytes` CUDA binary dependency.
4. **Gradient Accumulation (`gradient_accumulation_steps`)**: Keeps `effective_batch = micro_batch * grad_accum` unchanged at `micro_batch=1` VRAM cost, at the cost of linear wall-clock time overhead per optimizer step and BatchNorm statistics remaining computed over `micro_batch` samples only.
5. **Compute Precision (`bf16` vs `fp16`)**: Halves activation/adapter dtype size vs. FP32. `bf16` avoids exponent overflow without loss scaling but requires Ampere+ GPUs; `fp16` works on older GPUs (e.g., T4) but uses dynamic loss scaling (`GradScaler`) and has narrower exponent range.

## Minimal Runnable Template (Single-GPU QLoRA)

```python
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"  # Adjust per preflight budget
MAX_SEQ_LEN = 1024                     # Trade-off: larger values scale logits/activations linearly
MICRO_BATCH_SIZE = 1                   # Trade-off: lowest activation peak, lower tensor-core throughput
GRAD_ACCUM_STEPS = 16                  # Effective batch = MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS = 16

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for 4-bit QLoRA training.")

# Dynamic precision check: True on RTX 5060/4060 (Ampere+), False on Kaggle Tesla T4 (Turing)
use_bf16 = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map={"": 0},
)
model.config.use_cache = False  # Mandatory when gradient_checkpointing=True

# Enables input grads + gradient checkpointing safely for 4-bit base models
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Minimal smoke-test dataset; replace with your tokenized dataset
samples = [{"text": f"Instruction: Solve step {i}.\nResponse: Verified output {i}."} for i in range(32)]
dataset = Dataset.from_list(samples).map(
    lambda ex: tokenizer(ex["text"], truncation=True, max_length=MAX_SEQ_LEN),
    remove_columns=["text"],
)

training_args = TrainingArguments(
    output_dir="./qlora-out",
    per_device_train_batch_size=MICRO_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    max_steps=10,                        # Smoke test first; replace with num_train_epochs for full run
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    logging_steps=1,
    save_strategy="no",
    bf16=use_bf16,
    fp16=not use_bf16,
    optim="paged_adamw_8bit",            # Quantizes optimizer states ONLY, not model/LoRA weights
    gradient_checkpointing=True,         # Saves ~30-50% activation VRAM at ~20-33% compute speed cost
    gradient_checkpointing_kwargs={"use_reentrant": False},
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()
print(f"Peak allocated VRAM: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB")
```

Run with allocator fragmentation guard:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_qlora.py
```

## Output Format

- **Configuration Summary Table**: Separate **Compute Precision** (`bf16` or `fp16` via runtime check) from **Effective Batch Size** (`micro_batch * grad_accum`), plus `max_seq_length`, LoRA rank, Optimizer, and Checkpointing.
- **Runnable Python Script**: Complete, self-contained script with no placeholder `...` omissions.
- **Mandatory Trade-Off List**: Explicit cost breakdown for every active VRAM optimization.
- **Verification Command**: Exact shell command printing `torch.cuda.max_memory_allocated()`.

## Exception & Missing Information Handling

- **CUDA Unavailable**: Do not run `BitsAndBytesConfig` on CPU; halt and instruct user to switch to a CUDA GPU environment.
- **OOM During Smoke Test (`max_steps=10`)**: Hand off to `cuda-oom-postmortem` and reduce in strict order: `max_seq_length` (halve) -> `lora_r` (16 -> 8) -> `target_modules` (attention-only `["q_proj", "v_proj"]`).
- **Missing Dataset**: Provide the exact synthetic smoke-test dataset shown in the template so the user can verify VRAM fit before loading full data.

## Quality Check Criteria

- [ ] `torch.cuda.is_bf16_supported()` is used dynamically; `bf16=True` is never hardcoded.
- [ ] Precision (`bf16` / `fp16`) and effective batch (`micro_batch * grad_accum`) are documented and configured separately.
- [ ] `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)` and `model.config.use_cache = False` are both present.
- [ ] `paged_adamw_8bit` is explicitly scoped to optimizer states only.
- [ ] Gradient checkpointing speed cost (~20–33%) and all other optimization trade-offs are explicitly stated.
