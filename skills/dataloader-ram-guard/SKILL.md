---
name: dataloader-ram-guard
description: Prevents host RAM exhaustion, Windows shared-VRAM spillover, and multiprocessing deadlocks in PyTorch DataLoader configurations on 32GB-RAM / 8GB-VRAM machines.
---

# DataLoader RAM & Multiprocessing Guard (32GB RAM / 8GB VRAM)

Training configuration constraints, host-memory budgeting, and DataLoader troubleshooting skill for 32GB-RAM / 8GB-VRAM systems (especially Windows laptops). This skill bounds `num_workers`, `pin_memory`, `prefetch_factor`, and `batch_size` to prevent system RAM OOM and `spawn` deadlocks; it does not guarantee maximum disk I/O throughput on slow storage media.

## Trigger Conditions

Activate this skill whenever generating, reviewing, or debugging a PyTorch `DataLoader` or Hugging Face `TrainingArguments` data pipeline on a consumer machine (<= 32GB system RAM), especially when:

- Setting `num_workers > 0`, `pin_memory=True`, or `persistent_workers=True`.
- Training on Windows (where multiprocessing defaults to `spawn` instead of Linux `fork`) or running alongside an 8GB GPU where Windows WDDM shared GPU memory competes for host RAM.
- Experiencing sudden Python process termination (`Killed` / exit code `137` / `MemoryError` / pagefile thrashing) during dataset iteration before or between GPU steps.

## Required Inputs

1. **Operating System & Start Method**: Linux (`fork` / `spawn`), Windows (`spawn` only), or macOS (`spawn`).
2. **Available Host RAM (`ram_free_gib`)**: Live free system memory before starting training (not nominal 32.0 GiB; Windows OS + browser/IDE typically consumes 8–14 GiB, leaving ~18–24 GiB free).
3. **Dataset Representation**: Memory-mapped Arrow/safetensors (`datasets` library) vs. in-memory Python `list` / `dict` objects, plus average sample size.
4. **Target `per_device_train_batch_size` and `max_seq_length`**.

## Hard Constraints

1. **Probe Free Host RAM First**: Never budget against nominal 32.0 GiB RAM. Require a live check before setting `num_workers > 0`:

   ```bash
   python -c "import os, psutil; vm=psutil.virtual_memory(); print(f'cpu_count={os.cpu_count()} ram_total_gib={vm.total/1024**3:.2f} ram_avail_gib={vm.available/1024**3:.2f}')"
   ```

   (If `psutil` is absent on Linux, read `MemAvailable` from `/proc/meminfo`.)

2. **Hard Upper Bound on `num_workers`**: Each worker process loads Python, PyTorch, and CUDA client libraries (~1.2–2.2 GiB resident/virtual footprint per worker under `spawn`, plus copied Python heap objects). Compute safe ceiling:

   `max_workers = min(⌊(ram_avail_gib − 6.0) / 2.0⌋, ⌊physical_cores / 2⌋, 4)`

   If `ram_avail_gib < 8.0`, FORCE `num_workers = 0`. On Windows, cap `num_workers <= 2` when using custom Python `Dataset` classes holding Python lists/dicts (to prevent `spawn` pickle duplication blowup), and require `if __name__ == "__main__":` entry-point protection.

3. **Conditional `pin_memory` Gate**: Enable `pin_memory=True` ONLY when ALL hold: `torch.cuda.is_available()` is `True`, `ram_avail_gib >= 10.0`, and `num_workers <= 2` (or dataset is memory-mapped Arrow). Disable `pin_memory=False` when: `ram_avail_gib < 10.0`, running smoke tests (`max_steps <= 20`), or using large batches on Windows where non-pageable pinned host allocations accelerate system RAM exhaustion.

4. **No Fabricated Metrics**: Never invent disk read speeds (`samples/sec`) or claim zero RAM overhead. Label all per-worker memory estimates as `ESTIMATED`.

## Workflow

1. **Measure Host Memory & CPU**: Execute the live `ram_avail_gib` and `cpu_count` one-liner.
2. **Audit Dataset Memory Model**: Check if the dataset is memory-mapped (`datasets.Dataset` backed by Arrow files on disk, low per-worker RAM delta) or pure Python containers (`list` of dicts/strings, which trigger copy-on-write page duplication on Linux `fork` due to refcounting and full serialization duplication on Windows `spawn`).
3. **Set Coupled DataLoader Parameters**:
   - `num_workers`: Set to `0` for small/fast tokenized datasets or `ram_avail_gib < 8.0`; otherwise set `1` or `2` (never exceed `max_workers`).
   - `prefetch_factor`: When `num_workers > 0`, explicitly set `prefetch_factor=2` (default) or `1` if batches are large (`max_seq_length >= 2048`), bounding queued batches to `num_workers * prefetch_factor`.
   - `persistent_workers`: Set `False` on 32GB machines unless epoch transitions take >10s and `ram_avail_gib >= 14.0`, so worker memory is released between epochs.
   - `pin_memory`: Set per Hard Constraint #3.
4. **Couple `batch_size` Across VRAM and Host RAM**: Always keep `per_device_train_batch_size` at the VRAM-safe minimum (`1` or `2` on 8GB VRAM) and scale `gradient_accumulation_steps` instead. Increasing `per_device_train_batch_size` simultaneously multiplies GPU activation VRAM and host prefetch queue RAM (`num_workers * prefetch_factor * batch_bytes`). Reduce `per_device_train_batch_size` first if either VRAM or host RAM approaches its ceiling.
5. **Verify on Windows `spawn`**: Confirm training script wraps `DataLoader` iteration / `trainer.train()` inside `if __name__ == "__main__":` to prevent recursive worker spawning deadlocks.

## Optimization Trade-Offs (Mandatory Disclosure)

State these trade-offs whenever modifying DataLoader settings:

- Setting `num_workers = 0`: Eliminates multi-process RAM duplication and Windows `spawn` startup/deadlock risks, at the cost of running tokenization/collation synchronously on the main thread (can bottleneck GPU utilization if on-the-fly preprocessing is heavy).
- Capping `num_workers` to `1–2` and `prefetch_factor = 1`: Bounds host RAM queue growth (~2–4 GiB overhead instead of 8–16 GiB), at the cost of reduced disk I/O concurrency on high-throughput NVMe drives.
- Setting `pin_memory = False`: Keeps host batch buffers pageable so Windows/Linux does not hit non-pageable RAM exhaustion, at the cost of slightly slower CPU-to-GPU tensor transfer (extra staging copy before DMA).
- Setting `persistent_workers = False`: Frees worker RAM at the end of every epoch, at the cost of a 2–8 second worker respawn delay at the start of the next epoch on Windows.
- Lowering `per_device_train_batch_size` + Raising `gradient_accumulation_steps`: Shrinks both GPU activation peaks and host RAM prefetch buffers, at the cost of higher Python loop overhead per optimizer step.

## Output Format

Plaintext:

```
=== DATALOADER RAM & MULTIPROCESSING GUARD ===
Host Probe: OS=<os> | Physical Cores=<N> | Available RAM=<X.XX> GiB / <Y.YY> GiB Total

[Recommended DataLoader Config]
- per_device_train_batch_size: <int> (coupled with gradient_accumulation_steps=<int>)
- num_workers: <int> (Safe Ceiling: <max_workers>)
- pin_memory: <True|False>
- prefetch_factor: <int|None>
- persistent_workers: <True|False>

[Applied Rules & Trade-Offs]
- <Rule + applied explicit speed/memory trade-off>
```

## Exception & Missing Information Handling

- `psutil` Not Installed: Fall back to `os.cpu_count()` and conservative defaults (`num_workers=0`, `pin_memory=False`) until free host RAM is verified.
- Windows `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`: Immediately wrap the entry point in `if __name__ == "__main__":` or set `num_workers=0`.
- Docker / WSL2 Environment: Note that WSL2 defaults to 50% of host Windows RAM (~16 GiB on a 32GB machine) unless `.wslconfig` specifies otherwise; compute `max_workers` using WSL2 `MemAvailable`, not physical 32GB.

## Quality Check Criteria

- [ ] Available host RAM (`ram_avail_gib`) was checked before choosing `num_workers > 0`.
- [ ] `num_workers` respects the RAM-derived upper bound and is capped appropriately on Windows.
- [ ] `pin_memory` decision explicitly checks available RAM and workload duration.
- [ ] Windows scripts include the `if __name__ == "__main__":` guard when `num_workers > 0`.
- [ ] Every memory-saving DataLoader change explicitly discloses its I/O or throughput trade-off.
