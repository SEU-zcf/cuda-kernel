import argparse
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


OP_DIR = Path(__file__).resolve().parent
DEFAULT_CUTLASS_REPO = Path(
    os.environ.get("CUTLASS_REPO_PATH", OP_DIR.parent.parent / "third-party" / "cutlass")
).expanduser()

IMPLEMENTATIONS = {
    "f32_col2row": {
        "binding": "mat_transpose_f32_col2row",
        "kernel": "mat_transpose_f32_col2row_kernel",
    },
    "f32_row2col": {
        "binding": "mat_transpose_f32_row2col",
        "kernel": "mat_transpose_f32_row2col_kernel",
    },
    "f32_col2row2d": {
        "binding": "mat_transpose_f32_col2row2d",
        "kernel": "mat_transpose_f32_col2row2d_kernel",
    },
    "f32_row2col2d": {
        "binding": "mat_transpose_f32_row2col2d",
        "kernel": "mat_transpose_f32_row2col2d_kernel",
    },
    "f32_diagonal2d": {
        "binding": "mat_transpose_f32_diagonal2d",
        "kernel": "mat_transpose_f32_diagonal2d_kernel",
        "requires_square": True,
    },
    "f32x4_col2row": {
        "binding": "mat_transpose_f32x4_col2row",
        "kernel": "mat_transpose_f32x4_col2row_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_row2col": {
        "binding": "mat_transpose_f32x4_row2col",
        "kernel": "mat_transpose_f32x4_row2col_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_col2row2d": {
        "binding": "mat_transpose_f32x4_col2row2d",
        "kernel": "mat_transpose_f32x4_col2row2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_row2col2d": {
        "binding": "mat_transpose_f32x4_row2col2d",
        "kernel": "mat_transpose_f32x4_row2col2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_shared_col2row2d": {
        "binding": "mat_transpose_f32x4_shared_col2row2d",
        "kernel": "mat_transpose_f32x4_shared_col2row2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_shared_row2col2d": {
        "binding": "mat_transpose_f32x4_shared_row2col2d",
        "kernel": "mat_transpose_f32x4_shared_row2col2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_shared_bcf_col2row2d": {
        "binding": "mat_transpose_f32x4_shared_bcf_col2row2d",
        "kernel": "mat_transpose_f32x4_shared_bcf_col2row2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_shared_bcf_row2col2d": {
        "binding": "mat_transpose_f32x4_shared_bcf_row2col2d",
        "kernel": "mat_transpose_f32x4_shared_bcf_row2col2d_kernel",
        "requires_multiple_4": True,
    },
    "f32x4_shared_bcf_merge_write_row2col2d": {
        "binding": "mat_transpose_f32x4_shared_bcf_merge_write_row2col2d",
        "kernel": "mat_transpose_f32x4_shared_bcf_merge_write_row2col2d_kernel",
        "requires_multiple_4": True,
    },
    "cute_col2row_reg": {
        "binding": "mat_transpose_cute_col2row_reg",
        "kernel": "mat_transpose_cute_reg_kernel",
    },
    "cute_row2col_reg": {
        "binding": "mat_transpose_cute_row2col_reg",
        "kernel": "mat_transpose_cute_reg_kernel",
    },
    "cute_col_smem": {
        "binding": "mat_transpose_cute_col_smem",
        "kernel": "mat_transpose_cute_smem_kernel",
    },
    "cute_row_smem": {
        "binding": "mat_transpose_cute_row_smem",
        "kernel": "mat_transpose_cute_smem_kernel",
    },
    "cute_col_smem_swizzled": {
        "binding": "mat_transpose_cute_col_smem_swizzled",
        "kernel": "mat_transpose_cute_smem_kernel",
    },
    "cute_row_smem_swizzled": {
        "binding": "mat_transpose_cute_row_smem_swizzled",
        "kernel": "mat_transpose_cute_smem_kernel",
    },
    "cute_row_cvectorized": {
        "binding": "mat_transpose_cute_row_cvectorized",
        "kernel": "mat_transpose_cute_smem_vectorized_kernel",
        "requires_multiple_4": True,
    },
    "cute_row_rvectorized": {
        "binding": "mat_transpose_cute_row_rvectorized",
        "kernel": "mat_transpose_cute_smem_vectorized_kernel",
        "requires_multiple_4": True,
    },
    "cute_row_cvectorized_swizzled": {
        "binding": "mat_transpose_cute_row_cvectorized_swizzled",
        "kernel": "mat_transpose_cute_smem_vectorized_kernel",
        "requires_multiple_4": True,
    },
    "cute_row_rvectorized_swizzled": {
        "binding": "mat_transpose_cute_row_rvectorized_swizzled",
        "kernel": "mat_transpose_cute_smem_vectorized_kernel",
        "requires_multiple_4": True,
    },
    "cute_row_rvectorized_swizzled_optimized": {
        "binding": "mat_transpose_cute_row_rvectorized_swizzled_optimized",
        "kernel": "mat_transpose_cute_smem_vectorized_optimized_kernel",
        "requires_multiple_4": True,
    },
}


def selected_implementations(name):
    if name == "all":
        return list(IMPLEMENTATIONS.items())
    return [(name, IMPLEMENTATIONS[name])]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one or all matrix-transpose implementations inside an NCU capture range."
    )
    parser.add_argument(
        "--implementation",
        "--impl",
        required=True,
        choices=[*IMPLEMENTATIONS, "all"],
        help="Implementation to profile, or all implementations in one report.",
    )
    parser.add_argument("--m", type=int, default=4096, help="Input rows M.")
    parser.add_argument("--n", type=int, default=4096, help="Input columns N.")
    parser.add_argument(
        "--warmup", type=int, default=10, help="Launches before cudaProfilerStart()."
    )
    parser.add_argument(
        "--profile-iters",
        type=int,
        default=1,
        help="Kernel launches per selected implementation inside the profiler range.",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--cutlass-repo",
        type=Path,
        default=DEFAULT_CUTLASS_REPO,
        help="CUTLASS repository containing include/cute/tensor.hpp.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare complete outputs with x.transpose(0, 1) before capture.",
    )
    args = parser.parse_args()

    if args.m <= 0 or args.n <= 0:
        parser.error("--m and --n must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.profile_iters <= 0:
        parser.error("--profile-iters must be positive")
    if not (args.cutlass_repo / "include" / "cute" / "tensor.hpp").is_file():
        parser.error(
            "CUTLASS include directory is missing; set CUTLASS_REPO_PATH or pass "
            "--cutlass-repo <path-to-cutlass>"
        )
    for name, implementation in selected_implementations(args.implementation):
        if implementation.get("requires_square") and args.m != args.n:
            parser.error(f"--implementation {name} requires --m == --n")
        if implementation.get("requires_multiple_4") and (
            args.m % 4 != 0 or args.n % 4 != 0
        ):
            parser.error(
                f"--implementation {name} requires --m and --n divisible by 4"
            )
    return args


def load_extension(cutlass_repo):
    sources = [
        str(OP_DIR / "mat_transpose.cu"),
        str(OP_DIR / "mat_transpose_cute.cu"),
    ]
    return load(
        name="mat_transpose_ncu_lib",
        sources=sources,
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
        ],
        extra_cflags=["-std=c++17"],
        extra_include_paths=[str(cutlass_repo / "include")],
        verbose=False,
    )


def check_output(name, kernel, x, y):
    expected = x.transpose(0, 1).contiguous()
    kernel(x, y)
    torch.cuda.synchronize(x.device)
    torch.testing.assert_close(y, expected, rtol=0, atol=0, msg=f"check failed for {name}")


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    selected = selected_implementations(args.implementation)
    device = torch.device("cuda", args.device)

    with torch.cuda.device(device):
        extension = load_extension(args.cutlass_repo)
        x = torch.randn((args.m, args.n), device=device, dtype=torch.float32)
        y = torch.empty((args.n, args.m), device=device, dtype=torch.float32)
        workloads = [
            (name, implementation, getattr(extension, implementation["binding"]), y)
            for name, implementation in selected
        ]

        if args.check:
            for name, _, kernel, y in workloads:
                check_output(name, kernel, x, y)

        for _, _, kernel, y in workloads:
            for _ in range(args.warmup):
                kernel(x, y)
        torch.cuda.synchronize(device)

        print(
            "NCU capture:",
            f"implementation={args.implementation}",
            f"bindings={[implementation['binding'] for _, implementation in selected]}",
            f"kernels={[implementation['kernel'] for _, implementation in selected]}",
            f"shape=({args.m}, {args.n})",
            f"warmup={args.warmup}",
            f"profile_iters={args.profile_iters}",
            f"device={args.device}",
            f"cutlass_repo={args.cutlass_repo}",
        )

        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"ncu:{args.implementation}")
        try:
            for name, _, kernel, y in workloads:
                torch.cuda.nvtx.range_push(f"implementation:{name}")
                try:
                    for _ in range(args.profile_iters):
                        kernel(x, y)
                finally:
                    torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
