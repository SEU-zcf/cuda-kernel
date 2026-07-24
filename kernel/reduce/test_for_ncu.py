import argparse
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


IMPLEMENTATIONS = {
    "f32_f32": {
        "binding": "block_all_reduce_sum_f32_f32",
        "kernel": "block_all_reduce_sum_f32_f32_kernel",
        "dtype": torch.float32,
        "elements_per_thread": 1,
        "rtol": 1e-3,
        "atol": 5e-2,
    },
    "f32x4_f32": {
        "binding": "block_all_reduce_sum_f32x4_f32",
        "kernel": "block_all_reduce_sum_f32x4_f32_kernel",
        "dtype": torch.float32,
        "elements_per_thread": 4,
        "rtol": 1e-3,
        "atol": 5e-2,
    },
    "f16_f16": {
        "binding": "block_all_reduce_sum_f16_f16",
        "kernel": "block_all_reduce_sum_f16_f16_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 1,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "f16_f32": {
        "binding": "block_all_reduce_sum_f16_f32",
        "kernel": "block_all_reduce_sum_f16_f32_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 1,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "f16x2_f16": {
        "binding": "block_all_reduce_sum_f16x2_f16",
        "kernel": "block_all_reduce_sum_f16x2_f16_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 2,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "f16x2_f32": {
        "binding": "block_all_reduce_sum_f16x2_f32",
        "kernel": "block_all_reduce_sum_f16x2_f32_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 2,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "f16x8pack_f16": {
        "binding": "block_all_reduce_sum_f16x8_pack_f16",
        "kernel": "block_all_reduce_sum_f16x8_pack_f16_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 8,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "f16x8pack_f32": {
        "binding": "block_all_reduce_sum_f16x8_pack_f32",
        "kernel": "block_all_reduce_sum_f16x8_pack_f32_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 8,
        "rtol": 5e-2,
        "atol": 5.0,
    },
    "bf16_bf16": {
        "binding": "block_all_reduce_sum_bf16_bf16",
        "kernel": "block_all_reduce_sum_bf16_bf16_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 1,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "bf16_f32": {
        "binding": "block_all_reduce_sum_bf16_f32",
        "kernel": "block_all_reduce_sum_bf16_f32_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 1,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "bf16x2_bf16": {
        "binding": "block_all_reduce_sum_bf16x2_bf16",
        "kernel": "block_all_reduce_sum_bf16x2_bf16_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 2,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "bf16x2_f32": {
        "binding": "block_all_reduce_sum_bf16x2_f32",
        "kernel": "block_all_reduce_sum_bf16x2_f32_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 2,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "bf16x8pack_bf16": {
        "binding": "block_all_reduce_sum_bf16x8_pack_bf16",
        "kernel": "block_all_reduce_sum_bf16x8_pack_bf16_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 8,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "bf16x8pack_f32": {
        "binding": "block_all_reduce_sum_bf16x8_pack_f32",
        "kernel": "block_all_reduce_sum_bf16x8_pack_f32_kernel",
        "dtype": torch.bfloat16,
        "elements_per_thread": 8,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "fp8e4m3_f16": {
        "binding": "block_all_reduce_sum_fp8_e4m3_f16",
        "kernel": "block_all_reduce_sum_fp8_e4m3_f16_kernel",
        "dtype": torch.float8_e4m3fn,
        "elements_per_thread": 1,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "fp8e4m3x16pack_f16": {
        "binding": "block_all_reduce_sum_fp8_e4m3x16_pack_f16",
        "kernel": "block_all_reduce_sum_fp8_e4m3x16_pack_f16_kernel",
        "dtype": torch.float8_e4m3fn,
        "elements_per_thread": 16,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "fp8e5m2_f16": {
        "binding": "block_all_reduce_sum_fp8_e5m2_f16",
        "kernel": "block_all_reduce_sum_fp8_e5m2_f16_kernel",
        "dtype": torch.float8_e5m2,
        "elements_per_thread": 1,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "fp8e5m2x16pack_f16": {
        "binding": "block_all_reduce_sum_fp8_e5m2x16_pack_f16",
        "kernel": "block_all_reduce_sum_fp8_e5m2x16_pack_f16_kernel",
        "dtype": torch.float8_e5m2,
        "elements_per_thread": 16,
        "rtol": 1e-1,
        "atol": 20.0,
    },
    "i8_i32": {
        "binding": "block_all_reduce_sum_i8_i32",
        "kernel": "block_all_reduce_sum_i8_i32_kernel",
        "dtype": torch.int8,
        "elements_per_thread": 1,
        "rtol": 0,
        "atol": 0,
    },
    "i8x16pack_i32": {
        "binding": "block_all_reduce_sum_i8x16_pack_i32",
        "kernel": "block_all_reduce_sum_i8x16_pack_i32_kernel",
        "dtype": torch.int8,
        "elements_per_thread": 16,
        "rtol": 0,
        "atol": 0,
    },
}


def selected_implementations(name):
    if name == "all":
        return list(IMPLEMENTATIONS.items())
    return [(name, IMPLEMENTATIONS[name])]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one or all reduce implementations inside an NCU capture range."
    )
    parser.add_argument(
        "--implementation",
        "--impl",
        required=True,
        choices=[*IMPLEMENTATIONS, "all"],
        help="Implementation to profile, or all implementations in one report.",
    )
    parser.add_argument("--s", type=int, default=4096, help="Tensor dimension S.")
    parser.add_argument("--k", type=int, default=4096, help="Tensor dimension K.")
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
        "--check",
        action="store_true",
        help="Compare complete reductions before warmup and profiling.",
    )
    args = parser.parse_args()

    if args.s <= 0 or args.k <= 0:
        parser.error("--s and --k must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.profile_iters <= 0:
        parser.error("--profile-iters must be positive")
    if args.device != 0:
        parser.error("reduce.cu allocates the output on CUDA device 0; use --device 0")

    supported_threads = {32, 64, 128, 256, 512, 1024}
    for name, implementation in selected_implementations(args.implementation):
        width = implementation["elements_per_thread"]
        if args.k % width != 0:
            parser.error(
                f"--implementation {name} requires --k divisible by {width}; "
                "the current vector kernels do not safely handle tails"
            )
        threads = args.k // width
        if threads <= 1024 and threads not in supported_threads:
            parser.error(
                f"--implementation {name} would launch unsupported block size "
                f"K/{width}={threads}; choose 32, 64, 128, 256, 512, 1024, "
                "or a larger K that uses the flattened fallback"
            )
    return args


def load_extension():
    source = Path(__file__).resolve().with_name("reduce.cu")
    return load(
        name="block_all_reduce_ncu_lib",
        sources=[str(source)],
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
        verbose=False,
    )


def make_input(dtype, shape, device):
    values = torch.randn(shape, device=device, dtype=torch.float32)
    return values.to(dtype=dtype)


def make_check_input(dtype, shape, device):
    return torch.ones(shape, device=device, dtype=dtype)


def expected_check_sum(values):
    if values.dtype == torch.int8:
        dtype = torch.int32
    else:
        dtype = torch.float32
    return torch.tensor([values.numel()], device=values.device, dtype=dtype)


def check_output(name, kernel, values):
    expected = expected_check_sum(values)
    actual = kernel(values)
    torch.cuda.synchronize(values.device)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
        msg=f"reduction check failed for {name}",
    )


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    selected = selected_implementations(args.implementation)
    device = torch.device("cuda", args.device)

    with torch.cuda.device(device):
        extension = load_extension()
        tensors = {}
        check_tensors = {}
        workloads = []
        for name, implementation in selected:
            dtype = implementation["dtype"]
            if dtype not in tensors:
                tensors[dtype] = make_input(dtype, (args.s, args.k), device)
            values = tensors[dtype]
            kernel = getattr(extension, implementation["binding"])
            workloads.append((name, implementation, kernel, values))

        if args.check:
            for name, implementation, kernel, _ in workloads:
                dtype = implementation["dtype"]
                if dtype not in check_tensors:
                    check_tensors[dtype] = make_check_input(
                        dtype, (args.s, args.k), device
                    )
                check_output(name, kernel, check_tensors[dtype])

        for _, _, kernel, values in workloads:
            for _ in range(args.warmup):
                kernel(values)
        torch.cuda.synchronize(device)

        print(
            "NCU capture:",
            f"implementation={args.implementation}",
            f"bindings={[implementation['binding'] for _, implementation in selected]}",
            f"kernels={[implementation['kernel'] for _, implementation in selected]}",
            f"shape=({args.s}, {args.k})",
            f"warmup={args.warmup}",
            f"profile_iters={args.profile_iters}",
            f"device={args.device}",
        )

        cudart = torch.cuda.cudart()
        cudart.cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"ncu:{args.implementation}")
        try:
            for name, _, kernel, values in workloads:
                torch.cuda.nvtx.range_push(f"implementation:{name}")
                try:
                    for _ in range(args.profile_iters):
                        kernel(values)
                finally:
                    torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
