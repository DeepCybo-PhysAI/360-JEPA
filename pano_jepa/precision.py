"""Inference precision for frozen encoders and probe heads.

BF16 is only native on Ampere and newer GPUs. On Turing (T4) and Pascal (P100) it is emulated
or unsupported, so ``auto`` picks FP16 there and BF16 elsewhere, which keeps the released
behaviour unchanged on A100 / H100 class GPUs.
"""

import torch

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
CHOICES = ("auto", *DTYPES)
_active = None


def resolve(name="auto"):
    if name == "auto":
        native = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
        name = "bf16" if native else "fp16"
    if name not in DTYPES:
        raise ValueError(f"Expected one of {CHOICES}, got {name!r}")
    return name


def set_dtype(name="auto"):
    global _active
    _active = DTYPES[resolve(name)]
    return _active


def dtype():
    return _active if _active is not None else set_dtype()


def autocast(device_type="cuda"):
    """Autocast context for encoder forward passes; a no-op in FP32 mode."""
    active = dtype()
    return torch.autocast(device_type, dtype=active, enabled=active != torch.float32)


def store(x):
    """Cast a cached feature tensor to the storage dtype of the active precision."""
    return x.to(dtype())


def scaler():
    """Gradient scaler for heads trained under autocast; only active for FP16."""
    return torch.amp.GradScaler("cuda", enabled=dtype() == torch.float16)
