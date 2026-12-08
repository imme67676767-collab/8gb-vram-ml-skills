#!/usr/bin/env python3
"""Fast hardware & PyTorch environment probe for 8GB-class VRAM preflight checks."""

import importlib.metadata
import sys


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def main() -> int:
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed in the active Python environment.", file=sys.stderr)
        return 2

    bnb_status = pkg_version("bitsandbytes")
    if bnb_status != "not_installed":
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:
            bnb_status = f"{bnb_status} (broken: {type(exc).__name__})"

    transformers_ver = pkg_version("transformers")
    peft_ver = pkg_version("peft")

    if not torch.cuda.is_available():
        print(f"pytorch_version: {torch.__version__}")
        print(f"cuda_runtime: {torch.version.cuda or 'none'}")
        print("cuda_available: False")
        print(f"bitsandbytes: {bnb_status}")
        print(f"transformers: {transformers_ver}")
        print(f"peft: {peft_ver}")
        print(
            "ERROR: No CUDA-capable GPU available. Verify NVIDIA driver, CUDA build of PyTorch, or GPU runtime.",
            file=sys.stderr,
        )
        return 1

    dev = torch.cuda.current_device()
    gpu_name = torch.cuda.get_device_name(dev)
    free_bytes, total_bytes = torch.cuda.mem_get_info(dev)
    gib = 1024 ** 3
    bf16_ok = bool(torch.cuda.is_bf16_supported())

    print(f"gpu_index: {dev}")
    print(f"gpu_name: {gpu_name}")
    print(f"vram_total_gib: {total_bytes / gib:.2f}")
    print(f"vram_free_gib: {free_bytes / gib:.2f}")
    print(f"vram_reserved_other_gib: {(total_bytes - free_bytes) / gib:.2f}")
    print(f"pytorch_version: {torch.__version__}")
    print(f"cuda_runtime: {torch.version.cuda or 'none'}")
    print("cuda_available: True")
    print(f"bf16_supported: {bf16_ok}")
    print(f"recommended_compute_dtype: {'bf16' if bf16_ok else 'fp16'}")
    print(f"bitsandbytes: {bnb_status}")
    print(f"transformers: {transformers_ver}")
    print(f"peft: {peft_ver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
