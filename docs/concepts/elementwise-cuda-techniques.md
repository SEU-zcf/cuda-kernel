# 当前 Elementwise CUDA 算子的技巧地图

本文从当前仓库已经实现并记录的三个算子——[Elementwise Add](elementwise.md)、[Sigmoid](sigmoid.md) 和 [ReLU](relu.md)——归纳技巧的因果链：**什么问题出现、为什么会出现、用什么机制处理、机制的硬件原理和边界是什么**。

它不是“所有算子都应套用的优化清单”。每项性能结论只在已有源码、H200 benchmark 或 NCU 证据的范围内成立；不同算子的输入数量、数学操作、launch geometry 与测量口径不同，不能把一个算子的数值直接迁移到另一个算子。

证据标签沿用算子文档：**源码事实**、**已验证**、**推断**、**待验证**、**环境相关**。

## 1. 总览：从问题到机制

| 问题 | 根本原因 | 当前机制 | 代表代码 | 能解决什么 | 不能自动证明什么 |
| --- | --- | --- | --- | --- | --- |
| 单线程只覆盖一个元素 | 同一数据量需要更多线程、索引与标量 load/store | `float4` 或更大的每线程连续元素数 | Add/Sigmoid/ReLU 的 `f32x4` | 摊薄线程、地址与控制开销 | 宽类型一定变成宽 SASS 指令；收益只来自向量化 |
| FP16 每条访问/计算粒度仍小 | `half` 只有 2 bytes，逐 lane 计算 | `half2`、x8 每线程工作量 | 三个算子的 `f16x2`、`f16x8` | 减少参与同一元素数的线程与部分访存表达式 | 使用 `half2` 就等于 packed 算术 |
| x8 仍由多条窄访问组成 | 一个线程的 16 bytes 被拆成若干独立 4-byte 指令 | 16-byte pack，`LDST128BITS` | 三个算子的 `f16x8pack` | 源码层面减少 load/store 表达式；可能改善每条指令的 sector 利用率 | 一定生成 `LDG/STG.E.128`；一定比 x8 更快 |
| FP16 算术仍逐 lane 执行 | memory packing 与 arithmetic packing 是两层机制 | `__hadd2` / `__hmax2` | Add、ReLU 的 pack 版本 | 一条 32-bit FP16 指令覆盖两个 lane | Sigmoid 的 `hexp` 也能自动变成 packed 指数 |
| 宽访问引入资源或等待问题 | 局部数组、寄存器占用、load 依赖和缓存状态都可能变化 | 通过 NCU Source/SASS、register、local-memory、stall 指标验证 | 三个算子的 x8pack | 区分真实宽指令、spill、memory wait | Summary rule 或源码注释可单独定位根因 |
| 向量版本对任意输入不安全 | 对齐、尾部 load/store、launcher 覆盖是额外契约 | 连续/对齐/宽度整除前提与 NCU 参数保护 | 三个算子的向量 binding/launcher | 限定可安全 profile 的 shape | kernel 内有 if 就代表尾部已完整覆盖 |

下面按因果关系展开，而不是把 `float4`、`half2` 和 NCU 指标当作彼此独立的名词。

## 2. 起点：先判断标量版本真正的问题

三个算子的标量 kernel 都将线程 `t` 映射到线性 `idx`，相邻线程访问相邻元素。对一个 warp：

```text
thread 0 -> element 0
thread 1 -> element 1
...
thread 31 -> element 31
```

所以第一个结论是：**标量连续访问本身已满足基本的 warp 连续地址条件**。不能把后续向量化解释成“把完全不合并的访问改成合并”。

真正存在的是粒度问题：同样处理 4 个 FP32 或 8 个 FP16 时，标量版本需要更多线程分别执行索引、控制、load、计算与 store。每线程工作量小也会让 launch geometry 更容易成为观测时间的一部分。

算子背景决定这个问题的重要性不同：

| 算子 | 单结果逻辑读写 | 主要计算 | 因果含义 |
| --- | ---: | --- | --- |
| Add | FP32 12 bytes / FP16 6 bytes | 1 次加法 | **源码事实**：算法算术强度低，数据移动与访存指令粒度特别重要 |
| ReLU | FP32 8 bytes / FP16 4 bytes | 1 次 max | **源码事实**：同样没有元素复用，且计算更轻 |
| Sigmoid | FP32 8 bytes / FP16 4 bytes | clamp、指数、除法 | **源码事实**：每元素仍有较长的数学依赖链，不能直接套用 Add 的“纯搬运型”结论 |

这一步的作用是防止错误归因：同样使用 `float4`，在 Add、ReLU、Sigmoid 中可能减少类似的线程与访存表达式开销，但剩余瓶颈不必相同。

## 3. 第一条机制链：扩大每线程连续工作量

### 问题与思路

当线程只处理一个元素时，处理连续 4 个 FP32 需要四个线程。`f32x4` 将线程 `t` 的起点改为 `4t`：

```cpp
int idx = 4 * global_thread_id;
float4 value = FLOAT4(x[idx]);
// 分别处理 x/y/z/w
FLOAT4(y[idx]) = result;
```

一个线程因此负责 16 bytes；warp 的相邻线程起点相差 16 bytes，整体覆盖连续 512 bytes。

### 原理

**推断**：更大的每线程连续工作量会摊薄索引、控制和动态访存指令的开销；`float4` 还向编译器表达了“可按 16 bytes 访问”的源码意图。它不改变算法必需的数据量，也不把四个 FP32 数学操作自动合成一条 FP32 SIMD 指令。

### 当前证据

**已验证**：各算子的 benchmark 均显示当前 f32x4 与本仓库 f32 的组合更短：

| 算子 | f32x4 / f32 benchmark 范围 | 必须同时保留的条件 |
| --- | ---: | --- |
| Add | 1.073×–1.490× | block/grid 随版本与 shape 改变 |
| Sigmoid | 1.036×–1.865× | 同时有 `expf` 和不同 launch geometry |
| ReLU | 1.030×–1.887× | PyTorch baseline 另有输出分配差异；这里仅比较 custom 版本 |

这些数据支持“当前源码与 launch 配置组合有效”，不支持把全部差异独自归给 `float4`。Sigmoid 与 ReLU 的 f32x4 Source/SASS 尚未提供，因此宽 global memory 指令本身仍是**待验证**；Add 的 pack 版本已有 `LDG.E.128` / `STG.E.128` 的 H200 Source/SASS 证据，但那不能自动证明其他算子的 f32x4。

## 4. 第二条机制链：区分 FP16 的搬运打包与算术打包

### 4.1 `half2` 先改变搬运/寄存器粒度

`half2` 将两个 FP16 元素作为一个 32-bit 对象 load/store。`f16x2` 的典型形态是：

```cpp
half2 v = HALF2(x[idx]);
out.x = scalar_op(v.x);
out.y = scalar_op(v.y);
HALF2(y[idx]) = out;
```

它解决的是“一个线程一次只触及 2 bytes”的问题；两个 lane 如果分别调用 `__hadd`、`__hmax` 或 `hexp`，数学操作仍是逐 lane 的。

```text
half2 load/store + 2 × scalar op
= 搬运打包 + 标量算术
```

**源码事实**：当前 Add 的 `f16x2` 用两次 `__hadd`，ReLU 的 `f16x2` 用两次 `__hmax`，Sigmoid 的 `f16x2` 用两次 `hexp`。因此“看见 `half2` 就认为用了双 lane FP16 算术”是错误的。

### 4.2 x8 继续提高工作量，但不必然提高单条访问宽度

三个 `f16x8` 都让一个线程负责 8 个 half（16 bytes），通常表现为四组 `half2`。这减少总线程数，但对每一条 4-byte `half2` 指令，warp lane 地址间隔为 16 bytes：

```text
thread 0 -> bytes [ 0,  3]
thread 1 -> bytes [16, 19]
thread 2 -> bytes [32, 35]
```

线程总体处理的数据连续，不等于每条独立的 memory instruction 都充分利用 sector。

**已验证（Add）**：H200 NCU 对 Add f16x8 直接报告每个 32-byte sector 平均使用 `8 / 32 bytes`，并有 75% excessive sectors。这是当前仓库唯一已经用 access-pattern 指标确认的“x8 但窄请求”案例。对 Sigmoid 与 ReLU，x8 是否有同样的 sector 问题仍是**推断/待验证**，需要各自的 L1TEX Access Pattern，而不能从相似源码直接升级为事实。

## 5. 第三条机制链：16-byte pack 与 packed FP16 算术

### 5.1 问题：x8 的 16 bytes 被拆成多条窄指令

对于 Add 的 f16x8，每个输入需四条 4-byte `half2` load，输出需四条 store；一个线程虽处理 16 bytes，但指令层面的 lane 映射导致 sector 利用不足。解决思路不是继续增加逻辑元素数，而是让这 16 bytes 在**同一条**访问表达式中搬运。

### 5.2 机制：`LDST128BITS` 用位级重解释表达完整数据包

三个 x8pack 都使用类似结构：

```cpp
half pack_x[8], pack_y[8];
LDST128BITS(pack_x[0]) = LDST128BITS(x[idx]);
// 对 pack_x 中的 8 个 half 计算
LDST128BITS(y[idx]) = LDST128BITS(pack_y[0]);
```

`LDST128BITS` 通过 `float4` 做位级重解释；它不是 FP16 到 FP32 的数值转换。理想的 warp 映射为每线程 16 bytes、相邻线程相差 16 bytes，因此同一条访问可由两个线程填满一个连续 32-byte sector。

### 5.3 机制：是否有 packed 算术由算子决定

| 算子 | x8pack 的计算表达 | 机制含义 |
| --- | --- | --- |
| Add | 4 × `__hadd2` | **源码事实**：每条 32-bit 指令覆盖两个 FP16 lane |
| ReLU | 4 × `__hmax2` | **源码事实**：每条 32-bit 指令对两个 FP16 lane 取 max |
| Sigmoid | 8 × 标量 `hexp` | **源码事实**：只改变源码层面的搬运表达，不存在 packed 指数计算 |

这解释了一个通用原则：**宽访存与 packed 算术是可独立组合的两件事**。Add x8pack 同时改变两者；ReLU x8pack 也同时改变两者；Sigmoid x8pack 只明确改变前者，指数计算链仍逐 lane。

### 5.4 证据与限制

**已验证（Add）**：H200 Source/SASS 已观察到两条 `LDG.E.128` 与一条 `STG.E.128`，并且 f16x8pack 的 NCU duration 比 f16x8 低约 19.5%。这确认 Add 的当前编译产物实现了预期的宽访存。

**已验证（ReLU）**：f16x8pack 与 f16x8 在同 `(4096,512)` NCU launch 下为 `1.072×`，benchmark 的 9 个 shape 为 `0.971×–1.170×`；pack 有三组轻微退化，说明这不是固定收益。

**已验证（Sigmoid）**：f16x8pack 与 f16x8 的 NCU duration 仅为 `1.008×`，benchmark 范围为 `0.991×–1.231×`。其 pack 版本当前使用更多寄存器（32 对 24）。

**待验证**：ReLU/Sigmoid 的 `LDST128BITS` 是否在当前编译产物中生成宽 `LDG/STG`，以及局部数组是否产生 local-memory traffic。不能把 Add 的 Source/SASS 结论复制到它们。

## 6. 第四条机制链：宽访问后仍可能等待数据

一次窄访问问题解决后，剩余问题可能变成数据到达时间、资源占用或调度，而不是继续用“没合并访问”解释所有结果。

### 6.1 Long Scoreboard 的含义

**已验证（Add）**：x8pack 的 H200 NCU 显示 Long Scoreboard 平均 108.7 cycles，结合 Memory Workload 与 Source/SASS，支持 warp 在消费已发出 load 的结果时等待数据依赖。

**已验证（ReLU）**：x8pack 的 NCU Summary rule 显示 Long Scoreboard 平均 65.1 cycles，占平均发射间隔 75.4 cycles 的约 86.3%。这证明存在 L1TEX 相关依赖等待；截图没有生产该数据的 SASS load，所以不能把 stall 直接归到某一行 max 指令。

**推断**：Sigmoid 的 x8pack 由于包含指数链和更高 register count，可能同时受算术依赖、资源和访存影响；当前 Summary 不足以分解。

### 6.2 局部数组、寄存器与 local memory 要分开

`half pack[8]` 是可寻址局部数组。前端/PTX 的 `.local` 表示并不等于运行时真的读写 local memory：后端可能完全标量化到寄存器，也可能生成 `LDL`/`STL`。

- **已验证（Add）**：当前 H200 report 的 Local Memory Spilling Requests 为 0；结合固定循环和 `#pragma unroll`，支持该编译产物没有可见 spill。
- **已验证（Sigmoid）**：x8pack 为 32 registers/thread，f16x8 为 24；这是资源变化的事实，不是 spill 证据。
- **已验证（ReLU）**：x8 与 x8pack 均为 16 registers/thread；这也不能单独证明局部数组没有 local-memory traffic。

要确认 spill，需要 Local Memory 指标与 `LDL`/`STL` SASS，而不是根据数组声明或寄存器数猜测。

### 6.3 occupancy 与 NCU rule 不等于直接行动结论

ReLU x8pack Summary 显示理论 occupancy 100%、achieved occupancy 66.7%，并给出潜在 speedup rule；Add/Sigmoid 也有各自的 NCU Summary 提示。**已验证**的是这些指标/规则出现；**待验证**的是具体根因和任何单项改动的实际收益。尤其三个算子都没有输入元素重用，不能只因 Long Scoreboard rule 就推断 shared memory 必然有益。

## 7. 正确性契约：向量化不只是性能改写

### 7.1 对齐与连续布局

| 访问表达 | 通常所需自然对齐 |
| --- | ---: |
| `half2` | 4 bytes |
| `float4` | 16 bytes |
| 16-byte pack | 16 bytes |

只要基址已正确对齐、`idx` 按相应宽度倍增，线程偏移会保持对齐。当前 benchmark 使用 CUDA allocator 分配的 contiguous Tensor，通常满足这些条件；但三个 binding 都未完整检查 contiguous、stride、起始指针或输出容量。因此非连续 tensor 或错位切片不属于已确认的适用范围。

### 7.2 尾部：有条件语句不代表尾部安全

当前向量 kernel 可能在边界判断前读取完整 `float4`/`half2`/16-byte 数据包，或在 `idx < N` 时仍写出完整向量。二维 row-block launcher 又使用 `block = floor(K / width)`：当 K 不能整除 width 时，遗漏的线程根本没有机会执行尾部逻辑；K 小于 width 时 block 还可能为零。

因此现有 NCU 入口要求 `K` 可分别被 4、2、8 整除。这是为避免采集不安全形状的参数保护，不是对 CUDA kernel 的修复。现有 benchmark 全部满足宽度整除，尾部正确性仍是**待验证**。

### 7.3 数值语义同样属于接口契约

Add/ReLU 的当前输出样本与对应 PyTorch 样本一致，但都是部分观察。Sigmoid 额外有 clamp、`--use_fast_math` 与 FP16 `hexp`；其极端输入及完整误差范围不能由前两个打印值确认。性能文档不能用“样本前两项相同”替代完整正确性状态。

## 8. 测量与归因：为何 benchmark、NCU 和版本时间不能混用

1. **保持 baseline 对等。** 输出分配、输入、dtype、shape 与缓存状态都会改变测量对象。当前 ReLU benchmark 的 PyTorch path 每次分配输出，而 custom path 复用输出，故它们的比值不是纯 kernel 比较。
2. **分开 NCU replay 与普通 benchmark。** NCU full set 可能 replay kernel，默认 cache-control 也改变 cache；普通 benchmark 包含 Python/launch 开销。Sigmoid 与 ReLU 的 x8pack/x8 都显示两种口径下不同的相对差异，这是测量语义不同，不是数据冲突。
3. **分开 kernel 变化与 launch 变化。** 当前 launcher 随 `K / elements_per_thread` 改变 grid/block。一个版本更快可能同时来自线程工作量、访问表达、packed arithmetic、寄存器、block size 和 cache 状态。
4. **NCU Estimated Speedup 是诊断上界。** 它不是实现间实测 speedup，也不应写入 benchmark 表。

## 9. 一套可复用的分析顺序

```text
算子数据移动与数学依赖
  -> 标量 warp 地址映射是否已连续
  -> 每线程元素数是否过小
  -> 单条 memory instruction 是否仍过窄
  -> 是否存在独立的 packed arithmetic
  -> Source/SASS 是否实现源码期望
  -> registers/local-memory/occupancy/stall 的资源证据
  -> 对齐、尾部、launcher、数值语义的正确性契约
  -> 用相同测量口径解释 benchmark 或 NCU
```

这个顺序的价值是每一步只回答一个问题：先用源码定位机制，再用最小 NCU 证据确认生成物或瓶颈，最后才解释时间。它避免了把“用了 `float4`”“看到 Long Scoreboard”或“NCU 给出 Estimated Speedup”直接写成性能结论。

## 10. 当前结论与证据缺口

**已验证**：扩大每线程工作量在三个算子的当前 benchmark/NCU 条件下多次带来更短时间；Add 已经有完整的“sector 浪费 → 128-bit load/store → packed arithmetic”证据链；ReLU 的 `__hmax2` 和 Sigmoid 的逐 lane `hexp` 展示了同一 pack 机制在算术层的不同边界。

**推断**：x8pack 是否受益取决于算子计算链、shape、launch 和测量条件；它不是普适最优模板。

**待验证**：Sigmoid 与 ReLU x8pack 的 Source/SASS（`LDG`/`STG` 宽度）、Local Memory 指标和 L1TEX Access Pattern；各向量版本的完整正确性、尾部输入与非连续布局；以及当前 NCU stall 的具体生产者。本文未提出或实施新的优化版本。

## 本地执行说明

本文只归纳当前概念文档、源码事实和用户提供的远端数据；本机没有运行 CUDA 构建、测试、benchmark 或 profiler。
