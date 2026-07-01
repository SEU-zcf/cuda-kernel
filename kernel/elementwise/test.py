"""elementwise add 的正确性、错误路径和简单性能测试。"""

import argparse
import time

import torch

import binding


def assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """FP16 舍入误差高于 FP32，因此按 dtype 选择容差。"""
    if actual.dtype == torch.float16:
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_correctness() -> None:
    shapes = [(0,), (1,), (17,), (257,), (31, 37), (2, 3, 5)]
    for dtype in (torch.float32, torch.float16):
        for shape in shapes:
            a = torch.randn(shape, device="cuda", dtype=dtype)
            b = torch.randn(shape, device="cuda", dtype=dtype)
            assert_close(binding.add(a, b), torch.add(a, b))

    # 验证 launcher 使用当前 stream。wait_stream 使默认 stream 等待结果，
    # 但测试本身不要求算子内部做全局同步。
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = torch.randn(1009, device="cuda")
        b = torch.randn(1009, device="cuda")
        actual = binding.add(a, b)
        expected = a + b
    torch.cuda.current_stream().wait_stream(stream)
    assert_close(actual, expected)


def expect_runtime_error(fn, message_fragment: str) -> None:
    try:
        fn()
    except RuntimeError as error:
        assert message_fragment in str(error), str(error)
    else:
        raise AssertionError(f"expected RuntimeError containing: {message_fragment}")


def test_validation() -> None:
    cuda = torch.ones(4, device="cuda")
    expect_runtime_error(lambda: binding.add(torch.ones(4), torch.ones(4)), "CUDA")
    expect_runtime_error(lambda: binding.add(cuda, torch.ones(5, device="cuda")), "shape")
    expect_runtime_error(lambda: binding.add(cuda, cuda.half()), "dtype")
    non_contiguous = torch.ones((4, 4), device="cuda").t()
    expect_runtime_error(lambda: binding.add(non_contiguous, non_contiguous), "contiguous")


def benchmark(shape=(4096, 4096), dtype=torch.float32, iterations=100) -> None:
    a = torch.randn(shape, device="cuda", dtype=dtype)
    b = torch.randn(shape, device="cuda", dtype=dtype)

    def measure(fn) -> float:
        # 第一次调用可能包含编译、加载和 CUDA 初始化，不能进入正式计时。
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    torch_ms = measure(lambda: torch.add(a, b))
    custom_ms = measure(lambda: binding.add(a, b))
    print(f"shape={shape}, dtype={dtype}")
    print(f"torch.add:  {torch_ms:.6f} ms")
    print(f"custom add: {custom_ms:.6f} ms")
    print(f"ratio:      {torch_ms / custom_ms:.3f}x")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this example requires an NVIDIA GPU")

    started = time.perf_counter()
    test_correctness()
    test_validation()
    print(f"all correctness tests passed ({time.perf_counter() - started:.2f}s)")
    if args.benchmark:
        benchmark()


if __name__ == "__main__":
    main()
