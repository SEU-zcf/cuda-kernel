import argparse
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


IMPLEMENTATIONS = {
    "f32": {
        "binding": "elementwise_add_f32",
        "kernel": "elementwise_add_f32_kernel",
        "dtype": torch.float32,
    },
    "f32x4": {
        "binding": "elementwise_add_f32x4",
        "kernel": "elementwise_add_f32x4_kernel",
        "dtype": torch.float32,
    },
    "f16": {
        "binding": "elementwise_add_f16",
        "kernel": "elementwise_add_f16_kernel",
        "dtype": torch.float16,
    },
    "f16x2": {
        "binding": "elementwise_add_f16x2",
        "kernel": "elementwise_add_f16x2_kernel",
        "dtype": torch.float16,
    },
    "f16x8": {
        "binding": "elementwise_add_f16x8",
        "kernel": "elementwise_add_f16x8_kernel",
        "dtype": torch.float16,
    },
    "f16x8pack": {
        "binding": "elementwise_add_f16x8_pack",
        "kernel": "elementwise_add_f16x8_pack_kernel",
        "dtype": torch.float16,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run one or all elementwise-add implementations inside an NCU capture range."
        )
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
        help="Kernel launches inside the profiler range.",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the complete output before warmup and profiling.",
    )
    args = parser.parse_args()

    if args.s <= 0 or args.k <= 0:
        parser.error("--s and --k must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.profile_iters <= 0:
        parser.error("--profile-iters must be positive")
    return args


def load_extension():
    source = Path(__file__).resolve().with_name("elementwise.cu")
    return load(
        name="elementwise_ncu_lib",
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


def check_output(kernel, a, b, output):
    expected = torch.add(a, b)
    kernel(a, b, output)
    torch.cuda.synchronize(a.device)
    torch.testing.assert_close(output, expected)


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
                a = torch.randn((args.s, args.k), device=device, dtype=dtype)
                b = torch.randn((args.s, args.k), device=device, dtype=dtype)
                output = torch.empty_like(a)
                tensors[dtype] = (a, b, output)
            a, b, output = tensors[dtype]
            kernel = getattr(extension, implementation["binding"])
            workloads.append((name, implementation, kernel, a, b, output))

        if args.check:
            for _, _, kernel, a, b, output in workloads:
                check_output(kernel, a, b, output)

        for _, _, kernel, a, b, output in workloads:
            for _ in range(args.warmup):
                kernel(a, b, output)
        torch.cuda.synchronize(device)

        print(
            "NCU capture:",
            f"implementation={args.implementation}",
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
            for name, _, kernel, a, b, output in workloads:
                torch.cuda.nvtx.range_push(f"implementation:{name}")
                try:
                    for _ in range(args.profile_iters):
                        kernel(a, b, output)
                finally:
                    torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize(device)
        finally:
            torch.cuda.nvtx.range_pop()
            cudart.cudaProfilerStop()


if __name__ == "__main__":
    main()
