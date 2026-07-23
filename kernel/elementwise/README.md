# Elementwise Add

## 算子定义

对两个元素数量相同的连续 Tensor 执行逐元素加法：

```text
c[i] = a[i] + b[i], 0 <= i < N
```

CUDA kernel 将输入视为一维连续数组，不实现广播。当前 PyTorch binding 接受调用方提供的输出 Tensor `c`。

## 实现清单

### CUDA kernels

- [x] `elementwise_add_f32_kernel`
- [x] `elementwise_add_f32x4_kernel`
- [x] `elementwise_add_f16_kernel`
- [x] `elementwise_add_f16x2_kernel`
- [x] `elementwise_add_f16x8_kernel`
- [x] `elementwise_add_f16x8_pack_kernel`

### 集成

- [x] PyTorch bindings

## 版本总览

| implementation | dtype | 每线程元素数 | load/store 粒度 | 计算方式 | 实现状态 | 正确性 | 性能 |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| `elementwise_add_f32_kernel` | FP32 | 1 | 标量 `float` | 1 次 FP32 `+` | 已实现 | 部分观察 | 已测试 |
| `elementwise_add_f32x4_kernel` | FP32 | 4 | `float4`，每次 16 bytes | 4 次标量 FP32 `+` | 已实现 | 部分观察 | 已测试 |
| `elementwise_add_f16_kernel` | FP16 | 1 | 标量 `half` | 1 次 `__hadd` | 已实现 | 部分观察 | 已测试 |
| `elementwise_add_f16x2_kernel` | FP16 | 2 | `half2`，每次 4 bytes | 2 次标量 `__hadd` | 已实现 | 部分观察 | 已测试 |
| `elementwise_add_f16x8_kernel` | FP16 | 8 | 4 个 `half2`，每次 4 bytes | 8 次标量 `__hadd` | 已实现 | 部分观察 | 已测试 |
| `elementwise_add_f16x8_pack_kernel` | FP16 | 8 | 128-bit load/store，每次 16 bytes | 4 次 `__hadd2` | 已实现 | 部分观察 | 已测试 |

“部分观察”表示用户输出中每个版本的前两个结果与对应 PyTorch 输出一致；测试没有比较完整 Tensor，也没有覆盖向量宽度不能整除 `N` 的情况，因此不能标记为完整正确性验证。

## 执行链路

### PyTorch binding 与 launcher

`TORCH_BINDING_ELEM_ADD` 为六个版本生成 launcher。binding 根据 `n_elements` 决定每线程处理的元素数，并将 Tensor data pointer 转换成 kernel 使用的 `float*` 或 `half*`。

二维输入采用两种 launch 方式：

```text
K / n_elements <= 1024:
    block = K / n_elements
    grid  = S

否则:
    block = 256 / n_elements
    grid  = ceil(N / 256)
```

非二维输入始终采用第二种方式。第一种方式让一个 block 对应一行，第二种方式让一个 block 覆盖最多 256 个标量元素。

本次 benchmark 中的实际 threads/block 为：

| implementation | K=1024 | K=2048 | K=4096 |
| --- | ---: | ---: | ---: |
| `f32` / `f16` | 1024 | 256 | 256 |
| `f32x4` | 256 | 512 | 1024 |
| `f16x2` | 512 | 1024 | 128 |
| `f16x8` / `f16x8pack` | 128 | 256 | 512 |

因此，即使两个 shape 的 `N` 相同，实际 block 配置也可能不同。性能不能只按总元素数归因于 kernel 内部的向量宽度。

### 标量版本

`f32` 和 `f16` 都让一个线程处理一个元素。相邻线程访问相邻地址，因此标量版本本身已经具备合并访存条件。FP16 版本使用 `__hadd` 明确执行 half 加法。

### `f32x4`

每个线程从 `idx = 4 * global_thread_id` 开始处理四个连续 FP32 元素。`FLOAT4` 将地址重新解释为 `float4*`，源码表达一次 16-byte 向量 load/store；四个分量仍分别执行标量 FP32 加法。

完整向量路径要求 `idx + 3 < N`。最后不足四个元素时转入标量循环。

### `f16x2`

每个线程处理两个连续 FP16 元素。load/store 使用 `half2`，但计算分别读取 `.x` 和 `.y` 并调用两次 `__hadd`，因此该版本只打包访存，没有使用 `__hadd2` 的双 lane 算术。

### `f16x8`

每个线程处理八个 FP16 元素，通过四组 `half2` 完成 load/store。八个元素仍逐 lane 调用 `__hadd`。与 `f16x2` 相比，它进一步减少参与同一标量元素数量所需的线程数，并增加每线程临时值。

### `f16x8pack`

每个线程同样处理八个 FP16 元素，但完整路径将 8 个 half 作为一个 16-byte 数据包：

```text
1 × 128-bit load(a)
1 × 128-bit load(b)
4 × __hadd2
1 × 128-bit store(c)
```

`LDST128BITS` 通过 `float4` 完成位级重解释，不把 FP16 数值转换成 FP32。`#pragma unroll` 展开四次 `half2` 加法。最后不足八个元素时退回标量 `__hadd` 循环。

## 版本差异

| version | 每线程工作量 | 相邻线程起点间隔 | 额外临时值 | 尾部条件 | 主要待验证点 |
| --- | ---: | ---: | --- | --- | --- |
| `f32` | 1 个 FP32 | 4 bytes | 1 个标量结果 | `idx < N` | baseline |
| `f32x4` | 4 个 FP32 | 16 bytes | 3 个 `float4` | 不足 4 个时标量处理 | 16-byte 对齐、实际向量指令 |
| `f16` | 1 个 FP16 | 2 bytes | 1 个标量结果 | `idx < N` | FP16 数值行为 |
| `f16x2` | 2 个 FP16 | 4 bytes | 3 个 `half2` | 不足 2 个时标量处理 | 打包访存但仍为标量算术 |
| `f16x8` | 8 个 FP16 | 16 bytes | 12 个 `half2` | 不足 8 个时标量处理 | register pressure、实际 load/store 组合 |
| `f16x8pack` | 8 个 FP16 | 16 bytes | 3 个 8-half 数组 | 不足 8 个时标量处理 | 128-bit 对齐、数组是否进入 local memory |

## 正确性、接口与适用条件

### 源码事实

- kernel 将 Tensor 作为连续的一维数组处理，不实现广播或 stride-aware 索引。
- binding 只检查 `a`、`b`、`c` 的 dtype，没有检查 CUDA device、contiguous、shape、元素数量、同设备或输出容量。
- kernel launch 没有显式传入 PyTorch current stream，也没有执行 launch error check。
- `N`、`S`、`K` 及其乘积使用 `int`，超大 Tensor 存在整数溢出风险。

### 对齐前提

- `f32x4` 和 `f16x8pack` 的完整路径按 16-byte 类型访问；`f16x2`/`f16x8` 按 `half2` 的 4-byte 粒度访问。
- benchmark 使用 CUDA allocator 创建的 contiguous Tensor，且各线程起始偏移是向量宽度的整数倍。
- binding 本身没有验证调用方传入指针的对齐与连续性，因此任意切片或非连续 Tensor 不属于当前已经确认的适用范围。
- `f16x8pack` 的 `half pack_a[8]` 等局部数组没有显式声明 `alignas(16)`。编译器是否提供所需对齐、是否将其标量化到寄存器，需要远端编译产物或 profiler 进一步确认。

### launcher 边界风险

二维快速 launch 使用整数除法 `block = K / n_elements`。当 `K` 不能被向量宽度整除时，启动的总线程数不足以覆盖全部 `N`，kernel 内部尾部分支无法弥补缺失的线程；当 `K < n_elements` 时还会产生 0-thread block。当前 benchmark 的所有 `K` 都能被 8 整除，因此没有暴露该问题。

## Benchmark 与性能结果

完整原始时间、派生 speedup、launch 配置和测量限制见 [H200 elementwise 向量化实验](../../docs/experiments/elementwise-vectorization-h200.md)。

测试条件中已知的信息：

- GPU：NVIDIA H200，Compute Capability 9.0，60 MiB L2；
- CUDA Driver / Runtime：13.0 / 13.0；
- shape：`S,K ∈ {1024, 2048, 4096}`；
- dtype：FP32、FP16；
- warmup：10；iterations：1000；
- statistic：1000 次 Python 调用与异步提交的总墙钟时间除以 1000；
- baseline：对应 dtype 的 `torch.add(..., out=...)`。

### 已验证结果

- `f32x4` 相对仓库内 `f32` 的加速为 `1.073×–1.490×`。
- `f16x8pack` 相对仓库内 `f16` 的加速为 `1.104×–2.545×`。
- 最大 shape `4096×4096` 上，`f32x4` 为 `0.04936385 ms`，PyTorch 为 `0.04976153 ms`；`f16x8pack` 为 `0.02656174 ms`，PyTorch 为 `0.02636409 ms`，两者分别约为 `1.008×` 和 `0.993×` PyTorch baseline。

### 推断与限制

- elementwise add 每个结果只有一次加法，却需要读两个输入并写一个输出，属于低算术强度操作；较大规模下 custom 向量化版本与 PyTorch 趋于接近，符合访存逐渐主导的解释。
- H200 L2 为 60 MiB。FP32 和 FP16 的逻辑工作集分别约为 `12N` 与 `6N` bytes；多个较小 shape 的工作集不超过 L2，且每个实现有 10 次 warmup，因此这些结果可能大量反映热缓存行为。
- 小 shape 的 3–6 微秒均值包含 Python、dispatcher/PyBind 和 launch 开销，不能全部归因于 kernel 指令效率。
- 同 `N` 不同 shape 会触发不同 threads/block。当前数据支持“launch 配置会影响比较”的可能性，但没有 profiler 数据把差异进一步分解为 occupancy、指令或访存原因。

## Nsight Compute 专用入口

[test_for_ncu.py](test_for_ncu.py) 对一个固定 shape 运行单个或全部 implementation。warmup 在 profiler range 外执行，指定数量的目标 kernel launch 被 `cudaProfilerStart()` / `cudaProfilerStop()` 包围；扩展使用 `-lineinfo` 编译，便于 NCU 关联 CUDA source、PTX 和 SASS。

远端采集示例：

```bash
cd kernel/elementwise

ncu \
  --profile-from-start off \
  --set full \
  --kernel-name-base function \
  --kernel-name elementwise_add_f16x8_pack_kernel \
  --launch-count 1 \
  --export ncu-f16x8pack-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation f16x8pack \
    --s 4096 \
    --k 4096
```

支持的 `--implementation` 为：`f32`、`f32x4`、`f16`、`f16x2`、`f16x8`、`f16x8pack` 和 `all`。默认 `warmup=10`、`profile-iters=1`；`--check` 会在 warmup 和 profiler range 之前比较完整输出。

一次采集六个实现并写入同一个 `.ncu-rep`：

```bash
cd kernel/elementwise

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-elementwise-all-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    --s 4096 \
    --k 4096
```

该 profiler range 内按 `f32`、`f32x4`、`f16`、`f16x2`、`f16x8`、`f16x8pack` 的顺序各启动一次。这里不设置 `--kernel-name` 和 `--launch-count`，由脚本中的 `cudaProfilerStart()` / `cudaProfilerStop()` 控制完整采集范围。

在远端终端查看 CUDA 源码与 SASS 对照：

```bash
ncu --import ncu-elementwise-all-4096x4096.ncu-rep \
  --page source \
  --print-source cuda,sass
```

也可以直接在 Nsight Compute UI 中打开同一个 `.ncu-rep`，并在报告中切换六个 kernel entry。

NCU full set 会 replay kernel，因此 profiler 中的执行时间不写回正式 benchmark latency 表。NCU 默认 `--cache-control all`，会在 replay 前清空 GPU cache；脚本的 warmup 用于避开首次执行状态，但不保证 profile 时保持 L2 热缓存。只有明确需要模拟热缓存且接受多 pass 指标可能不一致时，才在远端命令中使用 `--cache-control none`。

## 技巧与原理

完整原理见 [Elementwise Add：从问题到解法的向量化演进](../../docs/concepts/elementwise.md)，包括：

- 合并访存与单线程向量化是两个不同层次的问题；
- `float4`、`half2` 和 128-bit load/store 的工作机制；
- `__hadd` 与 `__hadd2` 的区别；
- 对齐、尾部处理、register/local memory 和 launch geometry 的约束；
- 当前 H200 数据对这些机制提供了什么证据，以及不能证明什么。

## 本地验证说明

本地机器没有 NVIDIA GPU。本次仅根据源码和用户提供的 H200 输出更新文档，没有在本地运行代码、构建、测试、benchmark 或 profiler。
