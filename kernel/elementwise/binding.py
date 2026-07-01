"""编译并加载 elementwise CUDA 扩展，向 Python 暴露稳定接口。"""

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_THIS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _load_extension():
    """即时编译扩展；缓存 Python 模块，避免同一进程重复加载。"""
    return load(
        name="cuda_kernel_elementwise",
        sources=[str(_THIS_DIR / "elementwise.cu")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math"],
        verbose=False,
    )


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """返回逐元素 ``a + b``；具体输入约束由 C++ launcher 统一校验。"""
    return _load_extension().add(a, b)


__all__ = ["add"]
