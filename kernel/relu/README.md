# ReLU

## 算子定义

ReLU 对输入的每个元素独立计算：

```text
y[i] = max(0, x[i])
```

当前实现将输入和输出作为线性连续数组处理；不实现广播、stride-aware 索引或元素间归约。Python benchmark 使用二维 `(S, K)` contiguous Tensor，并由调用方预分配输出 Tensor。

## 实现清单

| implementation | Python binding | CUDA kernel | dtype | 每线程元素数 | 源码中的访存/计算方式 |
| --- | --- | --- | --- | ---: | --- |
| `f32` | `relu_f32` | `relu_f32_kernel` | FP32 | 1 | 标量 `float` load/store；`fmaxf` |
| `f32x4` | `relu_f32x4` | `relu_f32x4_kernel` | FP32 | 4 | `float4` load/store；4 次 `fmaxf` |
| `f16` | `relu_f16` | `relu_f16_kernel` | FP16 | 1 | 标量 `half` load/store；`__hmax` |
| `f16x2` | `relu_f16x2` | `relu_f16x2_kernel` | FP16 | 2 | `half2` load/store；两个 `__hmax` |
| `f16x8` | `relu_f16x8` | `relu_f16x8_kernel` | FP16 | 8 | 4 组 `half2` load/store；8 个 `__hmax` |
| `f16x8pack` | `relu_f16x8_pack` | `relu_f16x8_pack_kernel` | FP16 | 8 | `float4` 位级重解释的 16-byte load/store；4 次 `__hmax2` |

`float4`、`half2`、`LDST128BITS` 与 `__hmax2` 都是**源码事实**。是否生成单条宽全局访问、局部数组是否落入 local memory、以及任一版本是否更快，都需要远端编译产物、benchmark 或 NCU 证据确认。

## 执行链路

Python 的 [relu.py](relu.py) 加载 [relu.cu](relu.cu) 的 PyTorch extension，并以 `binding(x, y)` 调用预分配输出。binding 只检查 `x`、`y` 的 dtype，随后把 data pointer 重解释为 `float*` 或 `half*` 后启动 kernel。

二维输入的 launcher 使用：

```text
K / elements_per_thread <= 1024:
    block = K / elements_per_thread
    grid  = S

otherwise:
    block = 256 / elements_per_thread
    grid  = ceil(N / 256), where N = S * K
```

第一分支令一个 block 对应一行，第二分支令一个 block 覆盖最多 256 个标量元素。对 benchmark 的 `K ∈ {1024, 2048, 4096}`，所有向量宽度都能整除 K。例如 `K=4096` 时，f32/f16 使用 fallback 的 256-thread block，f32x4 为 `(grid=S, block=1024)`，f16x2 使用 fallback 的 128-thread block，两个 f16x8 版本为 `(grid=S, block=512)`。

## 各版本的执行过程

### 标量 `f32` 与 `f16`

每个线程处理一个 `idx`，在 `idx < N` 时读取一个元素，计算 `max(0, x[idx])`，写回一个元素。相邻线程访问相邻地址，因此标量版本已具有连续的 warp 地址映射。

### `f32x4`

线程从 `4 * global_thread_id` 开始，以 `float4` 读取四个连续 FP32 元素，四个 lane 分别 `fmaxf(0, x)`，最后以 `float4` 写回。它扩大每线程连续处理的数据，但并没有把四个 ReLU 合成一个 FP32 向量算术指令。

### `f16x2` 与 `f16x8`

`f16x2` 以一个 `half2` 读取两个 half，分别对 `.x`、`.y` 调用 `__hmax`。`f16x8` 以四组 `half2` 覆盖八个 half，并逐 lane 调用八次 `__hmax`。`f16x2` 在写入前还从 `y[idx]` 读取一个 `half2`，但随后两个 lane 均被覆盖；该输出读取是否被编译器消除需由 SASS 确认。

### `f16x8pack`

该版本以 `LDST128BITS` 将八个 half 位级重解释为 `float4` 读入 `pack_x[8]`，每次用 `__hmax2` 处理两个 half，共四次，然后按 `float4` 写回 `pack_y[8]`。它同时在源码层面表达 16-byte 搬运和 packed FP16 max；局部数组最终是寄存器、local memory 还是被完全标量化，不能只从源码注释判断。

## 正确性、接口与已知边界风险

### 源码事实

- binding 不检查 CUDA device、contiguous、shape、元素数相等、同一设备、输出容量或向量指针所需对齐；调用者必须满足这些隐含前提。
- `N`、`S`、`K` 及其乘积使用 `int`，超大 Tensor 有整数溢出风险；launcher 未显式传入 PyTorch current stream，也没有执行 kernel launch error check。
- 二维 row-block 分支使用整数除法 `K / elements_per_thread`。K 不能整除宽度时可能缺少尾部线程；K 小于宽度时可能产生 0-thread block。
- `f32x4`、`f16x2` 在只检查 `idx < N` 后执行/写入完整向量；最后不足完整向量时可能越界。`f16x8` 和 `f16x8pack` 在任何边界判断前读取完整八元素数据包；f16x8 的 `half2` 条件 store 与 f16x8pack 的完整 pack store 也不能安全覆盖不完整尾部。

因此当前向量实现要求连续、适当对齐，且二维 `K` 能被各自宽度整除：f32x4 为 4、f16x2 为 2、f16x8/f16x8pack 为 8。`test_for_ncu.py` 会拒绝不满足这些约束的 profiling shape；这不修复 kernel 的尾部路径。

## 正确性与性能状态

`relu.py` 对 `S,K ∈ {1024, 2048, 4096}` 运行 custom 实现与 `torch.relu`。用户已回传完整 9 shape benchmark stdout；原始 latency、speedup、测量口径与限制见 [H200 ReLU 向量化实验](../../docs/experiments/relu-vectorization-h200.md)。

**源码事实**：custom 调用传入预分配 `y`，而当前 benchmark 的 `torch.relu` 调用未传 `out=`，`run_benchmark` 会在每次计时迭代取得一个新输出 Tensor。因此未来 custom 与 `torch.relu` 的时间比值包含不同的输出分配/allocator 条件，不是严格的纯 kernel 对比；记录性能时必须保留这一测量口径。

`test_for_ncu.py --check` 在 warmup 与 profiler range 之外比较完整输出 `torch.relu(x)`，但不覆盖尾部、非连续输入或特殊值。

### 已验证 benchmark 结果（H200）

- `f32x4` 相对仓库标量 `f32` 在全部 9 组 shape 更快，范围 `1.030×–1.887×`。
- `f16x8pack` 相对仓库标量 `f16` 在全部 9 组更快，范围 `1.037×–3.418×`；相对 `f16x8` 为 `0.971×–1.170×`，包含 3 组轻微退化。
- 最大 `4096×4096` 上，f16x8pack 为 `0.01902509 ms`，当前 PyTorch baseline 为 `0.01986933 ms`；该 `1.044×` 比值受输出分配条件不等价影响，不能视为纯 kernel 结论。

### 已有 NCU Summary（H200）

用户提供了一次包含全部六个 kernel 的 H200 NCU Summary。由 grid/block 与 launcher 推断输入为 `4096×4096`；f32、f32x4、f16、f16x2、f16x8、f16x8pack 的 profiler Duration 分别为 `53.73`、`34.14`、`48.22`、`42.53`、`17.95`、`16.74 µs`。这些是 NCU replay 数据，不能替代 benchmark latency。

完整问题链、NCU rule、原始 Summary 指标和 Source/SASS 证据缺口见 [ReLU：每线程粒度、packed FP16 max 与测量边界](../../docs/concepts/relu.md)。

## Nsight Compute 专用入口

[test_for_ncu.py](test_for_ncu.py) 支持 `--implementation`：`f32`、`f32x4`、`f16`、`f16x2`、`f16x8`、`f16x8pack` 或 `all`；shape 为 `--s`、`--k`（默认均为 `4096`）。还支持 `--warmup`（默认 10）、`--profile-iters`（默认 1）、`--device`、`--seed` 和 `--check`。

输入、输出、可选正确性检查和 warmup 都在 profiler range 外完成。脚本同步后以 `cudaProfilerStart()` / `cudaProfilerStop()` 包围目标 kernel launch，并使用外层 capture NVTX range 与每个 implementation 的内层 range。选择 `all` 时六个实现均在同一个 profiler range 中启动，因此一次 NCU 调用会生成包含所有 kernel 的一个报告。

远端采集全部实现：

```bash
cd kernel/relu

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-relu-all-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    --s 4096 \
    --k 4096 \
    --check
```

脚本通过自身路径定位 `relu.cu`，并以 `-lineinfo` 编译，仅用于 CUDA source、PTX 与 SASS 的行关联，不改变 kernel 语义。上述 all-implementation 命令不要加 `--kernel-name` 或 `--launch-count`，由脚本的 profiler start/stop 控制完整采集范围。

查看 CUDA source 与 SASS：

```bash
ncu --import ncu-relu-all-4096x4096.ncu-rep \
  --page source \
  --print-source cuda,sass
```

同一 `.ncu-rep` 可在 Nsight Compute UI 中打开并切换六个 kernel entry。`--set full` 可能 replay 捕获的 kernel；NCU Duration 不能替代普通 benchmark latency。NCU 默认 `--cache-control all`，replay pass 会清空 GPU cache，因此脚本 warmup 不保证 L2 热缓存。只有明确进行应用式缓存实验、并接受多 pass 指标可能不一致时，才显式使用 `--cache-control none`。

## 本地验证说明

本机没有 NVIDIA GPU。本次只阅读源码、创建 README 与 NCU 入口；没有在本机运行 CUDA 构建、测试、benchmark 或 profiler。待用户回传远端结果后，再更新性能记录和 `docs/concepts/relu.md`。
