# 8gb-vram-ml-skills

**Training configuration constraints, VRAM budgeting, and OOM troubleshooting skills for 8GB-class GPUs (such as RTX 5060 / 4060 8GB laptops and free cloud GPUs).**

> **Scope Notice:** This repository provides actionable preflight checks, coupled QLoRA/LoRA recipes, host-RAM guards, and diagnostic OOM workflows for AI coding agents. It **does not** guarantee that arbitrary models, custom CUDA kernels, or oversized contexts will fit in 8GB VRAM without OOM.

---

## Included Skills (5)

| Skill | Purpose |
| :--- | :--- |
| `vram-preflight-audit` | Probes live free VRAM (`nvidia-smi` + `scripts/vram_probe.py`), checks PyTorch/CUDA/`bitsandbytes`/`transformers`/`peft` compatibility, detects `bf16` support dynamically, and blocks guaranteed-OOM runs (e.g., full fine-tuning 7B on 8GB VRAM). |
| `low-vram-training-recipe` | Generates runnable `Transformers` + `PEFT` + `bitsandbytes` NF4 QLoRA scripts with runtime `torch.cuda.is_bf16_supported()` precision selection (`bf16` on RTX 5060/4060, `fp16` fallback on Kaggle T4), coupled gradient checkpointing, `paged_adamw_8bit` (optimizer states only), and mandatory trade-off disclosures. |
| `dataloader-ram-guard` | Caps `num_workers` based on live available host RAM (32GB-RAM baseline), gates `pin_memory`, prevents Windows `spawn` deadlocks, and couples `batch_size` across VRAM and host prefetch queues. |
| `cuda-oom-postmortem` | Parses `Tried to allocate` vs. `reserved but unallocated` in PyTorch OOM tracebacks to separate allocator fragmentation (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) from hard capacity, optimizer state, and vocabulary logits (`vocab_size`) spikes before reducing parameters. |
| `step-memory-leak-guard` | Audits custom training/evaluation loops for step-over-step VRAM leaks (missing `.item()`, `.detach().cpu()`, `torch.inference_mode()`, or `set_to_none=True`) with a 10-step `memory_allocated()` plateau check. |

---

## Quick Start (3 Steps)

### 1. Clone this repository

```bash
git clone https://github.com/<your-username>/8gb-vram-ml-skills.git
cd 8gb-vram-ml-skills
```

### 2. Install into your ML project directory

Linux / macOS (Bash):

```bash
./install.sh install --tool all --target /path/to/your-ml-project
```

Windows (PowerShell):

```powershell
.\install.ps1 -Action install -Tool all -Target C:\path\to\your-ml-project
```

Supported `--tool` / `-Tool` targets:

- `claude`: Installs native skill folders to `<target>/.claude/skills/<skill-name>/SKILL.md` (including `scripts/vram_probe.py`).
- `cursor`: Installs Cursor Rules Adapters to `<target>/.cursor/rules/<skill-name>.mdc` with YAML frontmatter.
- `all` (default): Installs both.

### 3. Run the preflight hardware probe

```bash
python .claude/skills/vram-preflight-audit/scripts/vram_probe.py
```

## Uninstall & Update

Uninstall (Bash):

```bash
./install.sh uninstall --tool all --target /path/to/your-ml-project
```

Uninstall (PowerShell):

```powershell
.\install.ps1 -Action uninstall -Tool all -Target C:\path\to\your-ml-project
```

Update: Pull the latest changes in `8gb-vram-ml-skills` (`git pull`) and re-run the `install` command above; existing skill directories and `.mdc` files are cleanly overwritten.

## Functional Boundaries & Known Limitations

- **Verified Agent Paths Only:** Installation and rule discovery have been verified only for Claude Code (`.claude/skills/<name>/SKILL.md`) and Cursor (`.cursor/rules/<name>.mdc`, explicitly adapted as Cursor Rules rather than a native Agent Skill runtime). Other agents are not claimed as supported.
- **Not a Hard Guarantee Against OOM:** Pre-run VRAM estimates are conservative approximations (`ESTIMATED`). Models with massive vocabularies (e.g., Qwen `vocab_size=152064`), unchunked FP32 cross-entropy loss, or custom attention kernels can still exceed 8GB VRAM if sequence length or batch size is pushed beyond safe bounds.
- **Training & Fine-Tuning Focus:** Designed for PyTorch / Hugging Face `Transformers` / `PEFT` / `bitsandbytes` training and debugging—not local inference quantization sizing (see standalone inference calculators for GGUF offloading).
- **Every Optimization Has a Cost:** All skills enforce explicit disclosure of speed, sequence-length, host-RAM, or numerical trade-offs (e.g., gradient checkpointing saves ~30–50% activation VRAM at ~20–33% compute speed cost; `paged_adamw_8bit` compresses optimizer states only, not model weights).

## Verification & Benchmarks

Verified 2026-12-08 on RTX 5060 Laptop GPU (8151 MiB VRAM, 32 GB RAM, Windows 11), running the QLoRA template from `skills/low-vram-training-recipe/SKILL.md` verbatim (`Qwen/Qwen2.5-3B-Instruct`, `max_steps=10`, seq 1024, micro batch 1, grad accum 16, LoRA r=16 / alpha=32, `paged_adamw_8bit`, gradient checkpointing on, bf16):

- Environment: torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0, bitsandbytes 0.50.2, datasets 5.2.0, accelerate 1.16.0, huggingface-hub 2.6.0, tokenizers 0.23.3
- Result: 10/10 steps completed, exit 0. Loss fell 6.728 → 0.334; train_loss 2.551.
- Peak allocated VRAM: **3.46 GiB** (7810 MiB free before the run). Runtime 115.8 s (~11.5 s/step), 1.382 samples/s.
- Notes: triton warned it could not find the CUDA Toolkit (fell back, training unaffected); transformers warns `gradient_checkpointing` will be renamed `activation_checkpointing` in v6. Kaggle Tesla T4 (16 GB, `fp16` fallback) run not yet done — no numbers claimed for it.

All five skills were verified end-to-end on the same machine the same day:

- **Leak guard** (`step-memory-leak-guard`): a deliberately leaky loop grew +224.0 MiB/step with 8 monotonic-growth warnings over 10 steps (356 → 2372 MiB); the clean loop stayed flat at 228.0 MiB with 0 warnings. Eval peak was 172.0 MiB under `torch.inference_mode()` vs 268.0 MiB without `no_grad`.
- **DataLoader guard** (`dataloader-ram-guard`): on the same 2000-sample × 1024-token workload (30 batches, process-tree RSS delta), the guarded config (workers=2, prefetch=2, `pin_memory=False`) added 1239 MiB, while the unguarded config (workers=8, prefetch=4, `pin_memory=True`) added 5056 MiB.
- **OOM postmortem** (`cuda-oom-postmortem`): the bad config (bf16 full 3B, seq 4096, micro batch 4, no gradient checkpointing, plain AdamW) crashed with a textbook OOM — `Tried to allocate 128.00 MiB`, 0 bytes free on 7.96 GiB, only 106.06 MiB reserved-but-unallocated — parsed as **Hard Capacity Deficit**; the fixed QLoRA template then ran clean (exit 0, peak 3.46 GiB). The same over-capacity config can also surface as a raw `torch.AcceleratorError: CUDA error: out of memory` with no allocator numbers (observed once in a retest); the parser recognizes that form too and reports it as unclassified rather than guessing a category.
- **Preflight probe** (`vram-preflight-audit`): `vram_probe.py` exited 0, `cuda_available: True`, `bf16_supported: True`, recommending bf16.

## Contributing & License

- **Contributing:** Issues and pull requests with reproducible PyTorch OOM tracebacks, tested `vram_probe.py` outputs, or verified 8GB training recipes are welcome. Please include GPU model, free VRAM before run, PyTorch/CUDA/`bitsandbytes` versions, and exact commands in any bug report.
- **License:** MIT License

---

# 8gb-vram-ml-skills（中文说明）

面向 8GB 显存环境（如 RTX 5060 / 4060 8GB 笔记本与免费云端 GPU）的训练配置约束、显存预算与 OOM 排查技能包。

**边界声明：** 本仓库为 AI 编程助手提供可执行的训练前显存体检、参数耦合的 QLoRA/LoRA 配置模板、宿主机内存防爆约束与 OOM 诊断流程。本工具**不保证**任意模型、自定义 CUDA 算子或超长上下文在 8GB 显存上绝对不爆显存。

## 包含的 5 个技能

| 技能名称 | 核心功能 |
| :--- | :--- |
| `vram-preflight-audit` | 训练前强制运行 `nvidia-smi` 与 `scripts/vram_probe.py`，核对扣除系统占用后的真实空闲显存、检查 PyTorch/CUDA/`bitsandbytes`/`transformers`/`peft` 环境兼容性、动态检测 `bf16` 支持，并拦截必爆配置（如 8GB 显存全量微调 7B 模型）。 |
| `low-vram-training-recipe` | 生成可直接运行的 Transformers + PEFT + bitsandbytes NF4 QLoRA 训练脚本；运行时动态判断 `torch.cuda.is_bf16_supported()`（RTX 5060/4060 用 `bf16`，Kaggle T4 自动回退 `fp16`），正确联动梯度检查点与 `paged_adamw_8bit`（明确限定仅压缩优化器状态），并披露每项优化的代价。 |
| `dataloader-ram-guard` | 针对 32GB 内存机器，按当前可用物理内存计算 `num_workers` 安全上限、约束 `pin_memory` 开关、规避 Windows `spawn` 多进程死锁与内存倍增，并联动调整 `batch_size`。 |
| `cuda-oom-postmortem` | 先诊断后改参：解析 PyTorch OOM 报错中的 `Tried to allocate` 与 `reserved but unallocated` 差值，区分显存碎片（优先注入 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）、硬容量不足、优化器状态峰值与大词表 Logits 峰值（如 Qwen `vocab_size=152064`），按严格顺序降参修复。 |
| `step-memory-leak-guard` | 排查“第 1 个 step 正常、第 20 个 step 突然 OOM”的训练循环显存泄漏（漏写 `.item()`、`.detach().cpu()`、验证集漏加 `torch.inference_mode()` 或误用 `retain_graph=True`），附带 10 步 `memory_allocated()` 稳态检测探针。 |

## 三步快速上手

### 1. 克隆仓库

```bash
git clone https://github.com/<your-username>/8gb-vram-ml-skills.git
cd 8gb-vram-ml-skills
```

### 2. 安装到你的训练项目目录

Linux / macOS (Bash)：

```bash
./install.sh install --tool all --target /path/to/your-ml-project
```

Windows (PowerShell)：

```powershell
.\install.ps1 -Action install -Tool all -Target C:\path\to\your-ml-project
```

`--tool` / `-Tool` 参数说明：

- `claude`：安装到 `<target>/.claude/skills/<技能名>/SKILL.md`（包含 `scripts/vram_probe.py` 探测脚本）。
- `cursor`：生成带 YAML frontmatter 的 Cursor Rules 适配文件 `<target>/.cursor/rules/<技能名>.mdc`（明确作为 Rules Adapter 使用，非原生 Agent Skill 运行时）。
- `all`（默认）：同时安装以上两种路径。

### 3. 运行硬件与环境体检脚本

```bash
python .claude/skills/vram-preflight-audit/scripts/vram_probe.py
```

## 卸载与更新

卸载（Bash）：

```bash
./install.sh uninstall --tool all --target /path/to/your-ml-project
```

卸载（PowerShell）：

```powershell
.\install.ps1 -Action uninstall -Tool all -Target C:\path\to\your-ml-project
```

更新：在本仓库目录执行 `git pull` 获取最新技能文件后，重新执行上述 `install` 命令即可覆盖更新。

## 功能边界与已知限制

- **仅验证两类安装路径：** 目前仅验证过 Claude Code（`.claude/skills/<技能名>/SKILL.md`）与 Cursor（`.cursor/rules/<技能名>.mdc` 规则适配文件）两种路径，未测试的 Agent 环境不宣称支持。
- **不承诺任意模型零 OOM：** 训练前显存分解均为保守估算值（`ESTIMATED`）。超大词表模型（如 Qwen `vocab_size=152064`）在未分块计算 FP32 交叉熵损失时仍可能产生 >1 GiB 瞬时峰值；超出物理显存下限的模型无法靠调参强行塞入 8GB 显存。
- **聚焦训练与微调：** 本技能包用于 PyTorch / `Transformers` / `PEFT` / `bitsandbytes` 训练与排障，不包含本地推理 GGUF 分层卸载计算。
- **显存优化均有代价：** 所有技能均强制说明每项优化的副作用（例如开启 Gradient Checkpointing 可省约 30–50% 激活值显存，但会增加约 20–33% 前向重计算耗时；`paged_adamw_8bit` 仅将优化器状态压缩为 8-bit，模型基座权重仍为 4-bit NF4、LoRA 权重仍为 FP16/BF16）。

## 实测与验证记录

2026-12-08 已在 RTX 5060 笔记本（8151 MiB 显存，32GB 内存，Windows 11）上实测通过：按 `skills/low-vram-training-recipe/SKILL.md` 中的 QLoRA 模板原样跑（`Qwen/Qwen2.5-3B-Instruct`，`max_steps=10`，序列 1024，micro batch 1，梯度累积 16，LoRA r=16 / alpha=32，`paged_adamw_8bit`，开启梯度检查点，bf16）：

- 环境：torch 2.14.1+cu130、transformers 5.27.0、peft 0.22.0、bitsandbytes 0.50.2、datasets 5.2.0、accelerate 1.16.0、huggingface-hub 2.6.0、tokenizers 0.23.3
- 结果：10/10 步跑完，退出码 0。loss 从 6.728 降到 0.334；train_loss 2.551。
- 峰值显存：**3.46 GiB**（跑前空闲 7810 MiB）。用时 115.8 秒（约 11.5 秒/步），1.382 样本/秒。
- 备注：triton 提示找不到 CUDA Toolkit（已回退，不影响训练）；transformers 提示 `gradient_checkpointing` 将在 v6 改名 `activation_checkpointing`。Kaggle Tesla T4（16GB，`fp16` 回退）尚未实测，不宣称其数字。

同一天同一台机器上，5 个技能已全部端到端实测通过：

- **泄漏探针**（`step-memory-leak-guard`）：故意泄漏的循环每步 +224.0 MiB，10 步内 8 次单调增长警告（356 → 2372 MiB）；干净循环 10 步纹丝不动 228.0 MiB，警告 0 次。评估峰值：`torch.inference_mode()` 172.0 MiB，不加 `no_grad` 268.0 MiB。
- **DataLoader 防爆**（`dataloader-ram-guard`）：同一份 2000 样本 × 1024 token 任务（各 30 batch，进程树 RSS 峰值增量），受限配置（workers=2、prefetch=2、不 pin 内存）只多 1239 MiB，不受限配置（workers=8、prefetch=4、pin 内存）多 5056 MiB。
- **OOM 诊断**（`cuda-oom-postmortem`）：坏配置（bf16 全量 3B、序列 4096、micro batch 4、不开梯度检查点、原生 AdamW）报出教科书级 OOM——`Tried to allocate 128.00 MiB`，7.96 GiB 显存 0 字节空闲，预留未用仅 106.06 MiB——解析为**硬容量不足（Hard Capacity Deficit）**；修复用的 QLoRA 模板随后正常跑完（退出码 0，峰值 3.46 GiB）。同一超容配置也可能以原始 `torch.AcceleratorError: CUDA error: out of memory` 形式报出、且无分配器数字（复测中出现过一次）；解析器同样识别该形式，报为“未分类”而非硬猜一类。
- **体检探针**（`vram-preflight-audit`）：`vram_probe.py` 退出码 0，`cuda_available: True`，`bf16_supported: True`，推荐 bf16。

## 贡献与许可证

- **贡献指南：** 欢迎提交包含完整 PyTorch OOM 报错堆栈、`vram_probe.py` 输出环境信息以及可复现最小代码的 Issue 或 PR。
- **许可证：** MIT License
