// 一个完整但尽量小的 PyTorch CUDA 扩展示例：逐元素加法。
// 文件按执行链路分为三层：CUDA kernel -> C++ launcher -> Python 注册。

#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

namespace {

// __global__ 表示该函数由 CPU 发起、在 GPU 上执行。
// scalar_t 是编译期类型：dispatch 后会分别实例化为 float 或 at::Half。
template <typename scalar_t>
__global__ void elementwise_add_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ output,
    int64_t numel) {
  // blockIdx.x：当前 block 编号；blockDim.x：每个 block 的线程数；
  // threadIdx.x：线程在 block 内的编号。三者组合得到全局线程编号。
  int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  // grid-stride loop 让一个线程可处理多个元素。步长等于整个 grid
  // 的线程数，因此同一轮中相邻线程访问相邻地址，形成合并访存。
  const int64_t stride =
      static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; index < numel; index += stride) {
    output[index] = a[index] + b[index];
  }
}

// 普通 C++ 函数是 Python 和 CUDA kernel 之间的 launcher。
torch::Tensor elementwise_add(torch::Tensor a, torch::Tensor b) {
  // 先给出明确的接口契约。越早失败，错误越容易定位。
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
  TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
  TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
  TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
  TORCH_CHECK(
      a.scalar_type() == at::kFloat || a.scalar_type() == at::kHalf,
      "only float32 and float16 are supported");

  // 保持 shape、dtype、device 和内存格式与输入一致。
  auto output = torch::empty_like(a);
  const int64_t numel = a.numel();
  if (numel == 0) {
    return output;  // 空 Tensor 不能以 0 个 block 启动 kernel。
  }

  // 多 GPU 进程中，确保后续分配、stream 查询和 kernel launch 都发生
  // 在 a 所在的设备上。guard 离开作用域后会恢复先前设备。
  const c10::cuda::CUDAGuard device_guard(a.device());

  constexpr int threads = 256;
  // 限制 block 数；grid-stride loop 会继续覆盖剩余元素。
  const int64_t required_blocks = (numel + threads - 1) / threads;
  const int blocks = static_cast<int>(required_blocks > 4096 ? 4096 : required_blocks);

  // 必须跟随 PyTorch 当前 stream，才能与当前 Python 程序中的其他 CUDA
  // 操作保持正确的先后关系，同时又不引入不必要的全设备同步。
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device());

  // 根据运行时 dtype 生成对应的模板实例。launcher 的其余逻辑无需复制。
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(
      a.scalar_type(), "elementwise_add_cuda", [&] {
        elementwise_add_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            a.data_ptr<scalar_t>(),
            b.data_ptr<scalar_t>(),
            output.data_ptr<scalar_t>(),
            numel);
      });

  // 检查 launch 参数、非法地址等“启动阶段”错误，但不做同步；异步语义保留。
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

// TORCH_EXTENSION_NAME 由 torch.utils.cpp_extension.load 在编译时定义。
// 注册后，Python 动态模块上会出现 add(a, b) 方法。
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("add", &elementwise_add, "Elementwise add (CUDA)");
}
