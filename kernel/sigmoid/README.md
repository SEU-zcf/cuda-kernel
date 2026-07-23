# Sigmoid

## 算子定义

Sigmoid 对输入的每个元素独立计算：

```text
y[i] = 1 / (1 + exp(-x[i]))
```

当前 CUDA 实现将输入和输出作为线性连续数组访问。它不实现广播、stride-aware 索引或元素间归约；Python benchmark 使用二维 `(S, K)` contiguous Tensor。

## 实现清单

| implementation | Python binding | CUDA kernel | dtype | 每线程元素数 | 源码中的访存/计算方式 |
| --- | --- | --- | --- | ---: | --- |
| `f32` | `sigmoid_f32` | `sigmoid_f32_kernel` | FP32 | 1 | 标量 `float` load/store；标量 `expf` |
| `f32x4` | `sigmoid_f32x4` | `sigmoid_f32x4_kernel` | FP32 | 4 | `float4` load/store；4 次标量 `expf` |
| `f16` | `sigmoid_f16` | `sigmoid_f16_kernel` | FP16 | 1 | 标量 `half` load/store；标量 `hexp` |
| `f16x2` | `sigmoid_f16x2` | `sigmoid_f16x2_kernel` | FP16 | 2 | `half2` load/store；两个标量 `hexp` |
| `f16x8` | `sigmoid_f16x8` | `sigmoid_f16x8_kernel` | FP16 | 8 | 4 组 `half2` load/store；8 次标量 `hexp` |
| `f16x8pack` | `sigmoid_f16x8_pack` | `sigmoid_f16x8_pack_kernel` | FP16 | 8 | `float4` 位级重解释的 16-byte load/store；8 次标量 `hexp` |

这里的 `float4` / `half2` / `float4` 位级重解释均为**源码事实**；它们是否分别生成单条宽全局内存指令，以及局部数组是否落入 `.local` memory，仍需远端 Source/SASS 或 NCU 指标确认。

## 执行链路

Python 的 [sigmoid.py](sigmoid.py) 通过 PyTorch extension 加载 [sigmoid.cu](sigmoid.cu)，然后以 `binding(x, y)` 形式调用预分配输出的 launcher。launcher 只检查 `x` 和 `y` 的 dtype，并把 data pointer 重解释为 `float*` 或 `half*` 后启动对应 kernel。

对二维输入，launcher 依据 `K / elements_per_thread` 选择：

```text
K / elements_per_thread <= 1024:
    block = K / elements_per_thread
    grid  = S

otherwise:
    block = 256 / elements_per_thread
    grid  = ceil(N / 256), where N = S * K
```

所以第一个分支中一个 block 对应一行，第二个分支中每个 block 覆盖最多 256 个标量元素。对于 benchmark 使用的 `K ∈ {1024, 2048, 4096}`，所有向量宽度都能整除一行；例如 `K=4096` 时，`f32` / `f16` 使用 fallback 的 256-thread block，`f32x4` 使用 `(grid=S, block=1024)`，`f16x2` 使用 fallback 的 128-thread block，两个 f16x8 版本使用 `(grid=S, block=512)`。

每个 kernel 都先把输入夹到一个指数安全区间，再计算 Sigmoid：

- FP32 夹到 `[-88.3762626647949, 88.3762626647949]`，然后使用 `expf`。
- FP16 夹到约 `[-9.70406, 11.08987]`，然后使用 `hexp`。

这避免了 `exp(-x)` 的上溢，但意味着极端输入不完全等价于未夹值的数学 Sigmoid；数值差异和 `--use_fast_math` 的实际影响均为**待验证**。

## 各版本的执行过程

### 标量 `f32` 与 `f16`

每个线程处理 `idx = blockIdx.x * blockDim.x + threadIdx.x` 的一个元素，先检查 `idx < N`，再执行 load、clamp、`exp` 和 store。相邻线程访问相邻元素，因此标量版本本身已有合并访存的地址模式。

### `f32x4`

线程起点为 `4 * global_thread_id`，并把 `x[idx]` 重解释为 `float4` 读取。四个 lane 分别 clamp 并调用标量 `expf`，最后把四个结果按 `float4` 写回。该版本减少了覆盖同一元素数所需的线程数，但没有采用四 lane 的向量数学函数。

### `f16x2` 与 `f16x8`

`f16x2` 用一组 `half2` 读取与写回两个 FP16 元素，两个 lane 分别调用 `hexp`。`f16x8` 以四组 `half2` 处理八个元素；它同样逐 lane 计算，不使用 `half2` packed 指数运算。因此，二者的向量化首先体现在每线程处理的连续元素和 load/store 表达式，而不是 packed `exp` 算术。

### `f16x8pack`

该版本将 `x[idx]` 的八个 half 通过 `LDST128BITS` 重解释为 `float4`，写入 `pack_x[8]`，循环计算八个标量 `hexp`，再将 `pack_y[8]` 重解释为 `float4` 写回。源码注释把两个数组称为临时寄存器/`.local` 候选；它们最终是寄存器、local memory，还是被编译器标量化，不能只据此断言。

## 约束与已知边界风险

### 源码事实

- binding 不检查 CUDA device、contiguous、shape、相同元素数、同一设备、输出容量或指针的向量对齐；调用者必须满足这些隐含前提。
- `N`、`S`、`K` 及其乘积使用 `int`，超大 Tensor 有整数溢出风险。
- launcher 没有显式传入 PyTorch current stream，也没有进行 kernel launch error check。
- 二维行级 launch 使用整数除法 `K / elements_per_thread`。当 `K` 不能整除向量宽度时，row-block 分支的线程数不足以覆盖尾部；当 `K < elements_per_thread` 时可能产生 0-thread block。
- `f32x4`、`f16x2` 与 `f16x8` 都在边界判断之前执行向量 load；其条件 store 也可能写入一个不完整的向量。`f16x8pack` 也会无条件读取完整 8-half 数据包，且仅在完整八元素可写时写回。因此这些 vector kernel 当前不安全地处理尾部。

因此 `test_for_ncu.py` 对选中的向量实现要求 `--k` 能被其宽度整除（`f32x4`: 4，`f16x2`: 2，`f16x8` / `f16x8pack`: 8）。默认 `4096×4096` 满足这些条件。对齐是否由调用者分配、类型重解释和实际编译产物共同满足，仍是**待验证**。

## 正确性与性能状态

`sigmoid.py` 对 `S,K ∈ {1024, 2048, 4096}` 分别运行各个实现和 `torch.sigmoid(..., out=y)`。用户已回传完整的 9 shape benchmark stdout；完整的原始时间、派生 speedup、测量口径与限制见 [H200 Sigmoid 向量化实验](../../docs/experiments/sigmoid-vectorization-h200.md)。

`test_for_ncu.py --check` 会在 warmup 和 profiler range 之外，以完整 Tensor 的 `torch.sigmoid(x)` 对输出进行比较；FP32 使用 `rtol=1e-5, atol=1e-6`，FP16 使用 `rtol=2e-3, atol=1e-4`。这些是 NCU 采集前的保护检查，不等同于覆盖所有 dtype、shape、尾部和特殊值的完整测试。

### 已验证 benchmark 结果（H200）

- `f32x4` 相对仓库标量 `f32` 在全部 9 组 shape 更快，范围为 `1.036×–1.865×`；相对同 dtype PyTorch 的范围为 `0.957×–1.489×`。
- `f16x8pack` 相对仓库标量 `f16` 在全部 9 组 shape 更快，范围为 `1.183×–2.362×`；相对 `f16x8` 的范围为 `0.991×–1.231×`，包含 `1024×1024` 的轻微退化。
- 最大 `4096×4096` 上，f32x4 为 `0.03579187 ms`、PyTorch FP32 为 `0.03520656 ms`；f16x8pack 为 `0.02147102 ms`、PyTorch FP16 为 `0.02030849 ms`。

每次 benchmark 只打印前两个输出。custom 版本在每个同 dtype shape 内的两个打印值一致，但这不是完整正确性验证；与 PyTorch 的个别打印值存在末位或 FP16 值差异，完整误差范围仍为待验证。

### 已有 NCU Summary（H200）

用户提供了一次包含全部六个 kernel 的 H200 NCU Summary 截图。由 grid/block 与当前 launcher 推断，其输入为 `4096×4096`；截图本身没有完整命令、正确性输出或 report 文件。该 capture 的 profiler Duration 为：f32 `55.94 µs`、f32x4 `33.28 µs`、f16 `55.01 µs`、f16x2 `42.75 µs`、f16x8 `27.42 µs`、f16x8pack `27.20 µs`。这些是 **NCU profiler 数据**，不能替代常规 benchmark latency。

完整的问题链、原始 Summary 指标、可确认结论与 Source/SASS 证据缺口见 [Sigmoid：从每线程粒度到 FP16 16-byte pack](../../docs/concepts/sigmoid.md)。

## Nsight Compute 专用入口

[test_for_ncu.py](test_for_ncu.py) 支持 `--implementation`：`f32`、`f32x4`、`f16`、`f16x2`、`f16x8`、`f16x8pack` 或 `all`；shape 为 `--s`、`--k`（默认均为 `4096`）。还支持 `--warmup`（默认 10）、`--profile-iters`（默认 1）、`--device`、`--seed` 和 `--check`。

输入与输出均在 profiler range 外分配；可选正确性检查和 warmup 也在该范围外。脚本同步后，以 `cudaProfilerStart()` / `cudaProfilerStop()` 包围目标 kernel launch，并添加一个外层 NVTX range 和每个 implementation 的内层 NVTX range。选择 `all` 时，六个实现会在同一 profiler range 内按表格顺序各启动 `profile-iters` 次，所以一次 NCU 调用会生成包含全部 kernel 的单个报告。

在远端采集所有实现：

```bash
cd kernel/sigmoid

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-sigmoid-all-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    --s 4096 \
    --k 4096 \
    --check
```

该入口以脚本路径派生 `sigmoid.cu` 的绝对路径，并加入 `-lineinfo`，便于关联 CUDA source、PTX 与 SASS。不要给上述 all-implementation 命令增加 `--kernel-name` 或 `--launch-count`；完整采集范围由脚本的 profiler start/stop 控制。

远端查看 CUDA 源码与 SASS 对照：

```bash
ncu --import ncu-sigmoid-all-4096x4096.ncu-rep \
  --page source \
  --print-source cuda,sass
```

同一份 `.ncu-rep` 也可在 Nsight Compute UI 中打开，并在各 kernel entry 之间切换。`--set full` 可能对每个捕获 kernel 执行 replay，NCU 时长不能替代常规 benchmark latency。NCU 默认 `--cache-control all`，会在 replay pass 前清空 GPU cache；脚本 warmup 用于避开首次执行状态，但不保证 L2 热缓存。只有在明确做应用式缓存实验、且接受多 pass 指标可能不一致时，才显式使用 `--cache-control none`。

## 本地验证说明

本机没有 NVIDIA GPU。本次只阅读源码并新增 README 与 NCU 入口，未在本机运行 CUDA 构建、测试、benchmark 或 profiler。远端执行后，请回传 commit、完整命令、GPU/CUDA/PyTorch 环境、shape、dtype、warmup、迭代数、stdout、stderr 和 NCU 报告或导出指标；届时可将已验证结果与源码推断分开补入本文档。
