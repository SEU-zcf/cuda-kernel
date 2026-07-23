# Sigmoid：从每线程粒度到 FP16 16-byte pack

本文沿着当前六个 Sigmoid kernel 的问题链解释源码、用户提供的 H200 Nsight Compute Summary 与 benchmark stdout。代码来自 [sigmoid.cu](../../kernel/sigmoid/sigmoid.cu)，算子接口和 NCU 入口见 [Sigmoid README](../../kernel/sigmoid/README.md)，完整 benchmark 原始数据见 [H200 Sigmoid 向量化实验](../experiments/sigmoid-vectorization-h200.md)。

结论使用以下证据标签：**源码事实**来自当前工作树；**已验证**来自用户提供的 NCU Summary 截图或 benchmark stdout；**推断**需要源码与部分数据共同支持；**待验证**需要额外的远端产物。

## 1. 计算与数据移动背景

算子为：

```text
y[i] = 1 / (1 + exp(-clamp(x[i])))
```

**源码事实**：每个版本都读取一个 `x[i]`、计算一次指数相关表达式并写回一个 `y[i]`；没有跨元素重用、归约或融合。单个结果的逻辑读写量为 8 bytes（FP32）或 4 bytes（FP16）。

标量版本中，同一个 warp 的相邻线程访问相邻元素；因此它已经有连续的 warp 地址映射。后续版本要解决的具体问题不是把“完全不连续”变成连续，而是让一个线程承担更多连续元素，并尝试减少覆盖同一数据量所需的地址计算与访存/控制指令。Sigmoid 仍需要逐元素 `expf` 或 `hexp`，所以单线程数据包变大也不会自动变成宽指数算术。

## 2. 证据范围与 NCU 记录

截图包含一个 NCU report 的六个 kernel Summary entry，设备为 NVIDIA H200（Compute Capability 9.0，132 SM），截图时 SM Frequency 显示为 1.45 GHz，进程为 `python3.12`。从每行 grid/block 及当前 launcher 可反推本次输入是 `(S, K) = (4096, 4096)`：例如 f16x8 系列为 `grid=(4096,1,1)`、`block=(512,1,1)`，正好对应 `K / 8 = 512`。

这只是**推断**的 shape 还原：截图未提供 commit、完整命令、CUDA/PyTorch 版本、warmup、profile iterations、cache-control、`--check` 输出或 `.ncu-rep` 文件。下表的 Duration 是 NCU profiler 的单 kernel duration，不能与常规 benchmark latency 混用。

| kernel | dtype | Duration (µs) | registers/thread | grid | block | Compute Throughput 显示值 | Memory Throughput 显示值 | NCU Estimated Speedup |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `sigmoid_f32_kernel` | FP32 | 55.94 | 16 | 65536 | 256 | 47.82 | 42.89 | 52.18% |
| `sigmoid_f32x4_kernel` | FP32 | 33.28 | 16 | 4096 | 1024 | 32.34 | 70.75 | 29.25% |
| `sigmoid_f16_kernel` | FP16 | 55.01 | 16 | 65536 | 256 | 56.36 | 18.72 | 41.51% |
| `sigmoid_f16x2_kernel` | FP16 | 42.75 | 16 | 65536 | 128 | 54.98 | 23.72 | 41.71% |
| `sigmoid_f16x8_kernel` | FP16 | 27.42 | 24 | 4096 | 512 | 78.49 | 68.24 | 69.20% |
| `sigmoid_f16x8_pack_kernel` | FP16 | 27.20 | 32 | 4096 | 512 | 73.86 | 35.98 | 17.34% |

表中的 Compute/Memory Throughput 采用截图 Summary 的显示值；截图没有完整显示列单位，故不将其扩展解释为具体带宽或利用率百分比。`NCU Estimated Speedup` 是 NCU 针对单个 kernel 规则给出的潜在上界提示，不是六个实现之间的实测速率，也不应用来替代 Duration 比较。

当前选中的 `sigmoid_f16x8_pack_kernel` 还显示两项 rule：`Low Compression Rate` 的 Estimated Speedup 为 17.34%，并提示传给 L2 Compression unit 的 33,577,696 bytes 中 0.00% 被压缩；`FP32 Non-Fused Instructions` 的 Estimated Speedup 为 5.25%，并报告 1,572,864 条 fused 与 524,288 条 non-fused FP32 instructions。它们都是 **已验证** 的 NCU rule 输出，但只是在“保持整体算法结构不变”的前提下给出的潜在上界。尤其前者随输入值分布和压缩策略变化，不能把它写成当前源码的可稳定获得加速，也不据此改变本次实现。

## 3. 实现全景：每一步解决的具体问题

| kernel | 前一阶段的具体问题 | 新引入的机制 | 能解决什么 | 剩余限制 | 证据 |
| --- | --- | --- | --- | --- | --- |
| `sigmoid_f32_kernel` | 无，FP32 标量起点 | 1 thread = 1 FP32 | 建立连续标量访问基线 | 每个元素仍单独承担索引、load/store 与指数计算 | 源码事实；NCU Summary |
| `sigmoid_f32x4_kernel` | FP32 每线程粒度过细 | `float4`，1 thread = 4 FP32 | 源码表达 16-byte 连续读取/写回，减少参与同一元素数的线程 | 四次仍是标量 `expf`；launch geometry 同时变化；宽指令未确认 | 源码事实；Duration 已验证 |
| `sigmoid_f16_kernel` | 无，FP16 标量起点 | 1 thread = 1 half | 建立 FP16 标量基线 | 每线程只覆盖 2 bytes | 源码事实；NCU Summary |
| `sigmoid_f16x2_kernel` | FP16 标量粒度过细 | `half2`，1 thread = 2 half | 一次处理两个连续 half | `.x/.y` 仍分别 `hexp`；2-byte tail 不安全 | 源码事实；Duration 已验证 |
| `sigmoid_f16x8_kernel` | x2 每线程工作量仍小 | 4 组 `half2`，1 thread = 8 half | 继续减少线程数与地址/控制工作 | 四组访问仍是独立的 `half2` 表达式；指数仍逐 lane；launch geometry 改变 | 源码事实；Duration 已验证 |
| `sigmoid_f16x8_pack_kernel` | x8 需 4 组 `half2` load/store | `float4` 位级重解释的 16-byte 数据包 | 源码表达 1 次 16-byte load 和 1 次 16-byte store | 无 packed `hexp`；局部数组与更高 register 使用；是否生成宽指令待确认 | 源码事实；NCU register/Duration 已验证 |

下文将 FP32 与 FP16 作为独立链路讨论。两条链的 dtype、每线程元素数与 launch geometry 都不同，不能直接把 FP32/FP16 Duration 排成同一性能排名。

## 4. FP32 链：标量到 `float4`

### 标量基线

`sigmoid_f32_kernel` 中线程 `t` 负责一个元素：

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
float v = x[idx];
v = fminf(fmaxf(v, MIN_EXP_F32), MAX_EXP_F32);
y[idx] = 1.0f / (1.0f + expf(-v));
```

相邻线程处理连续 float。**源码事实**：对 `(4096,4096)`，二维 launcher 因 `K > 1024` 使用 fallback，即 `65536` 个 block、每 block `256` 线程。

### `f32x4`：扩大单线程搬运粒度

`sigmoid_f32x4_kernel` 将线程起点改为 `4 * global_thread_id`，以 `float4` 读取四个连续 FP32 并分别执行四次 `expf`：

```cpp
int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
float4 reg_x = FLOAT4(x[idx]);
// reg_x.x/y/z/w 分别 clamp 与 expf
FLOAT4(y[idx]) = reg_y;
```

一个 warp 的相邻线程起点相差 16 bytes，整体覆盖连续 512 bytes。**推断**：这样可摊薄线程、索引和动态访存指令的管理成本；但它没有减少每个元素一次指数运算的需求。

**已验证**：该 NCU capture 中，`f32x4` 的 Duration 为 `33.28 µs`，标量 f32 为 `55.94 µs`，同 report 内的比值为 `55.94 / 33.28 = 1.681×`。这证明当前编译产物、shape 与 profile 条件下的组合更短；不能把全部差异归因于 `float4`，因为 block/grid 同时从 `(65536, 256)` 改为 `(4096, 1024)`。

**待验证**：需要 `sigmoid_f32x4_kernel` 的 NCU Source 页面中 CUDA 对应行及 `LDG`/`STG` SASS 行，才能确认 `FLOAT4` 实际是否落为 128-bit 全局访问。

## 5. FP16 链：先扩大每线程元素数，再尝试 16-byte pack

### `f16` 到 `f16x2`

`sigmoid_f16_kernel` 每线程处理一个 half；`sigmoid_f16x2_kernel` 用一个 `half2` 读写两个 half：

```cpp
half2 reg_x = HALF2(x[idx]);
reg_y.x = f / (f + hexp(-reg_x.x));
reg_y.y = f / (f + hexp(-reg_x.y));
HALF2(y[idx]) = reg_y;
```

**源码事实**：`half2` 只打包寄存器/访存表达式；两个 lane 仍是两个标量 `hexp`，没有 `half2` 指数运算。对于本 shape，标量 f16 为 `(grid=65536, block=256)`，f16x2 为 `(grid=65536, block=128)`。

**已验证**：Duration 从 `55.01 µs` 降至 `42.75 µs`，report 内比值为 `1.287×`。由于 block size 也变为一半，这个差异只能说明“当前版本组合更短”，不能精确拆给 `half2` 本身。

### `f16x2` 到 `f16x8`

`sigmoid_f16x8_kernel` 让一个线程读取四组 `half2`，覆盖八个 half：

```cpp
half2 reg_x_0 = HALF2(x[idx + 0]);
half2 reg_x_1 = HALF2(x[idx + 2]);
half2 reg_x_2 = HALF2(x[idx + 4]);
half2 reg_x_3 = HALF2(x[idx + 6]);
// 八个 lane 分别 clamp 与 hexp
```

**源码事实**：这仍是四组独立 `half2` 访问和八次标量 `hexp`。对当前 shape，launch 从 `65536 × 128` 个线程转为 `4096 × 512` 个线程：总线程数从 `8,388,608` 降到 `2,097,152`，每线程覆盖的元素数从 2 增至 8。

**已验证**：Duration 为 `27.42 µs`，相对 f16 标量为 `2.006×`，相对 f16x2 为 `1.559×`。这支持更大的每线程工作量与新 launch 配置的组合在本次 profile 中有效。截图中 f16x8 的 register count 为 24；这是当前编译配置的实测资源结果，而不是所有环境的固定属性。

### `f16x8` 到 `f16x8pack`

`sigmoid_f16x8_pack_kernel` 保持 `idx = 8 * global_thread_id` 和相同 `(4096,512)` launch，但把四组 `half2` load/store 的源码表达改为一次 `float4` 位级 load 和一次 `float4` 位级 store：

```cpp
half pack_x[8], pack_y[8];
LDST128BITS(pack_x[0]) = LDST128BITS(x[idx]);

#pragma unroll
for (int i = 0; i < 8; ++i)
  pack_y[i] = f / (f + hexp(-pack_x[i]));

LDST128BITS(y[idx]) = LDST128BITS(pack_y[0]);
```

**源码事实**：它减少的是源码层面的访存表达式数量；循环仍是八次标量 `hexp`，并没有引入 packed 指数计算。

**已验证**：同 report 中 `f16x8pack` 为 `27.20 µs`，仅比 f16x8 的 `27.42 µs` 缩短 `0.22 µs`（`1.008×`）。它的 register count 从 24 增至 32，Summary 的 Memory Throughput 显示值从 68.24 降至 35.98。这些结果不支持将 pack 版本描述为在本次 NCU profile 中有显著的 Duration 优势。

**已验证（另一测量口径）**：用户 benchmark 的 9 个 shape 中，f16x8pack/f16x8 为 `0.991×–1.231×`；最大 `4096×4096` 为 `1.231×`。该 benchmark 包含 Python/launch 开销并使用 warmup，NCU 则会 replay kernel，二者不能互相替代。两种测量都保留：它们共同表明 pack 的效果依赖 shape 与测量条件，而不是在所有口径下表现为固定收益。

**推断**：可寻址的 `pack_x[8]`/`pack_y[8]` 数组和不同的 load/store 表达可能增加寄存器需求；但仅凭 32 registers/thread 不能断言发生了 local-memory spill，也不能把较低的 Summary throughput 显示值单独解释成瓶颈原因。

**待验证**：需要该 kernel 的 Source/SASS 对照确认 `LDST128BITS` 是否真正生成宽 `LDG`/`STG`；需要 Local Memory、L1TEX Access Pattern、Long Scoreboard 和 Memory Workload Analysis 指标判断数组、访存请求和等待来源。

## 6. 正确性与适用条件

**源码事实**：向量版本具有共同的完整向量前提。

- `f32x4`、`f16x2`、`f16x8` 在边界判断前执行向量 load，且条件 store 仍会写出整个向量；
- `f16x8pack` 无条件读取 8 个 half，只有完整 8 个元素时才写回；
- 二维 launcher 使用 `block = K / width` 的整数除法。`K` 不能被向量宽度整除时，row-block launch 不能覆盖完整尾部；`K < width` 时可产生 0-thread block；
- binding 不检查 device、contiguous、shape、同设备、输出容量或指针所需对齐。

因此这些版本当前只适用于满足 dtype、连续布局、足够对齐并且 `K` 能被对应 width 整除的调用。`test_for_ncu.py` 已据此拒绝不满足条件的 NCU shape。

**待验证**：截图没有 `--check` 或单独正确性输出，不能把本次 NCU 数据标为正确性已验证；也没有 Source/SASS 证据确认 16-byte access 的实际指令宽度或局部数组是否产生 local-memory traffic。

## 7. 可复用的分析顺序

1. 从标量 warp 地址映射开始，先判断相邻线程是否已经连续访问。
2. 将“每线程处理的字节数”与“每条已生成的 memory instruction 宽度”分开；前者不能证明后者。
3. 将 `half2` 的存储打包与数学函数打包分开；本实现的 `hexp` 仍逐 lane 执行。
4. 对版本时间差同时记录 grid、block、registers 和 profile 条件，避免把 launch geometry 的变化误归因于一个宏。
5. 用 Source/SASS、L1TEX pattern、local-memory 指标和 stall 指标验证下一个结论，而不把 NCU rule 的 Estimated Speedup 当作实测性能结论。

## 8. 结论与最小证据缺口

**已验证**：在这一次 `(4096,4096)` 推断 shape 的 H200 NCU capture 中，f32x4 比 f32 短 `1.681×`；FP16 的 `f16 → f16x2 → f16x8` Duration 依次为 `55.01 → 42.75 → 27.42 µs`。f16x8pack 与 f16x8 同 grid/block，但只有 `1.008×` 的 NCU Duration 差异，并使用更多 registers/thread（32 对 24）。独立 benchmark 则显示 f32x4/f32 在 9 组均为 `1.036×–1.865×`，f16x8pack/f16 在 9 组均为 `1.183×–2.362×`。

**推断**：较大每线程工作量是当前 profile 的有效方向之一；16-byte pack 的预期宽访存收益尚没有在这张 Summary 截图中被单独证实。

要确认最关键的开放问题，最小补充材料是：

```text
请提供 sigmoid_f32x4_kernel 与 sigmoid_f16x8_pack_kernel 的 NCU Source 页面中对应 CUDA 行和 SASS 行（包含 LDG/STG）。
```

如需解释 f16x8pack 的 register/throughput 变化，还需要同 shape 下这两个 FP16 x8 kernel 的 Local Memory、L1TEX Global Load/Store Access Pattern、Memory Workload Analysis 和 Scheduler stall 页面。本文没有提出或实施新的优化版本。

## 本地执行说明

本文仅阅读当前源码并整理用户提供的远端 NCU 截图与 benchmark stdout；本机没有运行 CUDA 构建、测试、benchmark 或 profiler。
