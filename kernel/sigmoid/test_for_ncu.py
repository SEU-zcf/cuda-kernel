import argparse
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


IMPLEMENTATIONS = {
    "f32": {
        "binding": "sigmoid_f32",
        "kernel": "sigmoid_f32_kernel",
        "dtype": torch.float32,
        "elements_per_thread": 1,
    },
    "f32x4": {
        "binding": "sigmoid_f32x4",
        "kernel": "sigmoid_f32x4_kernel",
        "dtype": torch.float32,
        "elements_per_thread": 4,
    },
    "f16": {
        "binding": "sigmoid_f16",
        "kernel": "sigmoid_f16_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 1,
    },
    "f16x2": {
        "binding": "sigmoid_f16x2",
        "kernel": "sigmoid_f16x2_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 2,
    },
    "f16x8": {
        "binding": "sigmoid_f16x8",
        "kernel": "sigmoid_f16x8_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 8,
    },
    "f16x8pack": {
        "binding": "sigmoid_f16x8_pack",
        "kernel": "sigmoid_f16x8_pack_kernel",
        "dtype": torch.float16,
        "elements_per_thread": 8,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one or all sigmoid implementations inside an NCU capture range."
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
        help="Check complete outputs against torch.sigmoid before warmup and profiling.",
    )
    args = parser.parse_args()

    if args.s <= 0 or args.k <= 0:
        parser.error("--s and --k must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.profile_iters <= 0:
        parser.error("--profile-iters must be positive")
    for name, implementation in selected_implementations(args.implementation):
        width = implementation["elements_per_thread"]
        if args.k % width != 0:
            parser.error(
                f"--implementation {name} requires --k divisible by {width}; "
                "the current CUDA vector kernels do not safely handle row tails"
            )
    return args


def load_extension():
    source = Path(__file__).resolve().with_name("sigmoid.cu")
    if not source.is_file() or source.stat().st_size == 0:
        raise RuntimeError(
            f"CUDA source is missing or empty: {source}. "
            "Populate sigmoid.cu before running this NCU entry."
        )

    return load(
        name="sigmoid_ncu_lib",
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


def check_output(kernel, x, output):
    expected = torch.sigmoid(x)
    kernel(x, output)
    torch.cuda.synchronize(x.device)
    if x.dtype == torch.float16:
        torch.testing.assert_close(output, expected, rtol=2e-3, atol=1e-4)
    else:
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


def selected_implementations(name):
    if name == "all":
        return list(IMPLEMENTATIONS.items())
    return [(name, IMPLEMENTATIONS[name])]


def main():
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    selected = selected_implementations(args.implementation)
    device = torch.device("cuda", args.device)

    with torch.cuda.device(device):
        extension = load_extension()
        tensors = {}
        workloads = []

        for name, implementation in selected:
            dtype = implementation["dtype"]
            if dtype not in tensors:
                x = torch.randn((args.s, args.k), device=device, dtype=dtype)
                output = torch.empty_like(x)
                tensors[dtype] = (x, output)
            x, output = tensors[dtype]
            kernel = getattr(extension, implementation["binding"])
            workloads.append((name, implementation, kernel, x, output))

        if args.check:
            for _, _, kernel, x, output in workloads:
                check_output(kernel, x, output)

        for _, _, kernel, x, output in workloads:
            for _ in range(args.warmup):
                kernel(x, output)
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
            for name, _, kernel, x, output in workloads:
                torch.cuda.nvtx.range_push(f"implementation:{name}")
                try:
                    for _ in range(args.profile_iters):
                        kernel(x, output)
                finally:
                    torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
