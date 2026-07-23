# Elementwise Add：从问题到解法的向量化演进

本文不把 `float4`、`half2`、128-bit load/store 当作孤立技巧罗列，而是沿着当前六个 kernel 的演进回答三个问题：

1. 前一个实现留下了什么具体问题；
2. 后一个 kernel 用什么机制解决了它；
3. 该机制为什么有效、依赖什么前提，以及它没有解决什么。

代码示例来自 [elementwise.cu](../../kernel/elementwise/elementwise.cu)。性能与 NCU 证据来自用户提供的 H200 结果，完整 benchmark 见 [H200 Elementwise Add 向量化实验](../experiments/elementwise-vectorization-h200.md)。

## 1. 先确定真正的问题：这是数据搬运型算子

算子是：

```text
c[i] = a[i] + b[i]
```

每产生一个结果，需要读 `a[i]`、读 `b[i]`、写 `c[i]`，但只做一次加法：

| dtype | 计算 | 逻辑数据量 | 算术强度 |
| --- | ---: | ---: | ---: |
| FP32 | 1 FLOP | 12 bytes | 1 / 12 FLOP/byte |
| FP16 | 1 FLOP | 6 bytes | 1 / 6 FLOP/byte |

**源码事实**：这六个实现都没有改变“两个输入读取加一个输出写回”的算法数据量。因此它们不能靠减少算法必需的 HBM 流量获得数量级收益；主要可改善的是每线程处理量、地址与访存指令数量、warp 对内存 sector 的利用率，以及 FP16 算术打包方式。

一个常见误解要先排除：标量版本的相邻线程本来就访问相邻元素，所以它已经具备合并访问的基本条件。向量化不是把“完全不合并”变成“合并”，而是改变每个线程一次搬运和计算多少连续数据，以及这些请求怎样落到硬件 sector 上。

## 2. 实现全景：每个 kernel 位于哪一环

| kernel | 前一阶段遗留的问题 | 这个版本采用的方式 | 实际解决的内容 | 仍然保留的问题 |
| --- | --- | --- | --- | --- |
| `elementwise_add_f32_kernel` | 无，FP32 标量起点 | 1 thread = 1 FP32 | 建立最简单正确的数据映射 | 每个元素需要独立线程、地址计算和标量 load/store 参与 |
| `elementwise_add_f32x4_kernel` | FP32 标量粒度过细 | `float4` 读写，1 thread = 4 FP32 | 以 16 bytes 表达连续 load/store，减少参与同一数据量的线程与指令开销 | 计算仍是 4 次标量 FP32 加法；要求 16-byte 对齐；宽访问是否落为目标指令依赖编译结果 |
| `elementwise_add_f16_kernel` | 无，FP16 标量起点 | 1 thread = 1 `half`，`__hadd` | 建立 FP16 标量基线 | 线程与访存指令粒度仍是 2 bytes/元素 |
| `elementwise_add_f16x2_kernel` | FP16 标量粒度过细 | `half2` 读写，1 thread = 2 FP16 | 每线程连续处理两个 half，减少线程与部分地址/访存开销 | `half2` 内仍拆成两次 `__hadd`，没有 packed arithmetic |
| `elementwise_add_f16x8_kernel` | x2 每线程工作量仍小 | 4 组 `half2`，1 thread = 8 FP16 | 继续提高每线程工作量 | 四次 4-byte `half2` 访问在 warp 内产生低 sector 利用率；仍是 8 次标量 `__hadd` |
| `elementwise_add_f16x8_pack_kernel` | x8 的窄访问使 sector 利用率低，且算术未打包 | 两次 128-bit load、一次 128-bit store、4 次 `__hadd2` | 让每线程连续搬运 16 bytes，并以一条指令计算两个 FP16 lane | 对齐、尾部与 launch 覆盖仍是契约；当前大规模瓶颈仍主要是内存数据到达延迟 |

下面按这条问题链展开，而不是把后面的版本直接称为“更高级”。每个版本只解决表中明确的一部分问题。

## 3. 第一条链：从标量 FP32 到 `float4`

### 问题 1：标量 FP32 的线程与指令粒度过细

`elementwise_add_f32_kernel` 中，线程 `t` 只负责一个元素：

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
c[idx] = a[idx] + b[idx];
```

一个 warp 的 32 个线程覆盖连续 32 个 float，即 128 bytes。地址是连续的，因此这里的首要问题不是“相邻线程不连续”，而是每处理 4 个 FP32，仍需让 4 个线程分别执行索引、load、加法和 store。

### 解法：`f32x4` 用 `float4` 扩大单线程工作量

`elementwise_add_f32x4_kernel` 把线程 `t` 的起点改为 `4t`：

```cpp
int idx = 4 * global_thread_id;
float4 reg_a = FLOAT4(a[idx]);
float4 reg_b = FLOAT4(b[idx]);
// reg_c.x/y/z/w 分别相加
FLOAT4(c[idx]) = reg_c;
```

这让一个线程负责 4 个连续 FP32，即 16 bytes。warp 中相邻线程的起点相差 16 bytes，整个 warp 连续覆盖 512 bytes。

`FLOAT4` 是 [pack.cuh](../../kernel/common/pack.cuh) 中的位级重解释：它告诉编译器“从这里按 `float4` 读取/写入 16 bytes”。它不是 4 个数的类型转换，也不减少算法所需读写的总字节数。

### 为什么可能有效

- 同样的 4 个 FP32，通常由更少线程参与，索引与控制开销被摊薄；
- 源码以宽类型表达 load/store，给后端生成宽访存指令的机会；
- 每线程的连续数据更多，通常更利于减少动态内存指令和地址生成工作。

### 它没有解决什么

`f32x4` 的四个分量仍是四次普通 FP32 加法；它不是 SIMD/packed 的“四个 FP32 一条算术指令”。此外，向量化收益会和 block 配置共同变化，不能把 benchmark 中的差异全部归因于 `float4`。

**已验证**：本次 H200 benchmark 的 9 个 shape 中，`f32x4` 均快于仓库标量 `f32`，范围为 `1.073x–1.490x`。这证明当前测试条件下组合方案有效，不证明收益只来自宽访存。

## 4. 第二条链：FP16 的“打包搬运”与“打包计算”是两件事

### 问题 2：FP16 标量版本仍然过细

`elementwise_add_f16_kernel` 与 FP32 标量版的映射相同，只是元素缩小为 2 bytes：

```cpp
c[idx] = __hadd(a[idx], b[idx]);
```

相邻线程依然连续，但一个线程只处理一个 half。FP16 数据量更小，不代表每条程序指令自动能覆盖更多数据。

### 解法 2a：`f16x2` 用 `half2` 先解决搬运粒度

`elementwise_add_f16x2_kernel` 每线程读取两个连续 half：

```cpp
half2 reg_a = HALF2(a[idx]);
half2 reg_b = HALF2(b[idx]);
reg_c.x = __hadd(reg_a.x, reg_b.x);
reg_c.y = __hadd(reg_a.y, reg_b.y);
HALF2(c[idx]) = reg_c;
```

`half2` 的内存占用是 4 bytes，因此它解决的是“两个 half 一起作为一个寄存器/访问对象搬运”。但是 `.x` 和 `.y` 分别调用 `__hadd`，所以算术仍是两条标量 half 加法。

```text
half2 load/store + 2 × __hadd
= 打包搬运 + 标量计算
```

这一区分很重要：只要看到 `half2` 就断言“使用了双 lane FP16 指令”是错误的。

### 解法 2b：`f16x8` 继续扩大每线程工作量

`elementwise_add_f16x8_kernel` 让每个线程处理 8 个 half，使用四个 `half2`：

```cpp
half2 reg_a_0 = HALF2(a[idx + 0]);
// ... reg_a_1/2/3 与 reg_b_0/1/2/3
reg_c_0.x = __hadd(reg_a_0.x, reg_b_0.x);
// 共 8 次 __hadd
```

这延续了“每线程处理更多连续元素”的方向：与 `f16` 相比，完成同样的 8 个元素不再需要 8 个线程。但它并没有把四个 `half2` 合并成一次 16-byte 请求，也没有使用 `__hadd2`。

## 5. 第三条链：`f16x8` 暴露的 sector 利用率问题

### 问题 3：每线程处理 8 个 half，不代表每次内存指令也足够宽

`f16x8` 的每个线程确实负责 16 bytes，但它是通过四次独立的 4-byte `half2` load 完成的。对其中任意一条，例如读取 `a[idx + 0]`：

```text
thread 0: a[0:1]      -> 4 bytes
thread 1: a[8:9]      -> 4 bytes
thread 2: a[16:17]    -> 4 bytes
...
```

相邻线程的该次访问相差 16 bytes。一个 32-byte sector 中通常只落入两个线程的 4-byte 请求，实际使用 8 bytes，剩余 24 bytes 在这条指令中没有被利用。对 `a[idx+2]`、`a[idx+4]`、`a[idx+6]` 也是同一模式。

这不是说线程总体访问不连续：整个 warp 处理的数据总体仍连续。问题在于硬件对**每一条 load/store 指令**分别合并请求；四条窄指令各自看到的是 stride-16 的 lane 地址，因此无法共享成一个利用充分的 sector。

### NCU 证据

**已验证**：用户提供的 `4096x4096` H200 NCU Summary 中，`elementwise_add_f16x8_kernel` 报告：

- `Uncoalesced Global Accesses`：12,582,912 个总 sector 中有 9,437,184 个 excessive sectors，即 75%；
- Global Load 和 Global Store Access Pattern：平均每个 32-byte sector 只使用 `8.0 / 32 bytes`。

这与上述四次 4-byte `half2` 指令的 warp lane 映射相符。它是当前报告中直接看到的、可以定位到 `f16x8` 的性能问题；不只是泛泛地说“向量不够宽”。

## 6. 第四条链：`f16x8pack` 如何解决 `f16x8` 的窄请求

### 解法：把每线程的 8 个 half 真正作为一个 16-byte 包搬运

`elementwise_add_f16x8_pack_kernel` 仍然令：

```cpp
int idx = 8 * global_thread_id;
```

但完整向量路径改成：

```cpp
LDST128BITS(pack_a[0]) = LDST128BITS(a[idx]);
LDST128BITS(pack_b[0]) = LDST128BITS(b[idx]);

#pragma unroll
for (int i = 0; i < 8; i += 2)
  HALF2(pack_c[i]) = __hadd2(HALF2(pack_a[i]), HALF2(pack_b[i]));

LDST128BITS(c[idx]) = LDST128BITS(pack_c[0]);
```

这里 `LDST128BITS` 同样通过 `float4` 位级重解释表达 16-byte 访问。对一个 warp：

```text
thread 0: bytes [  0, 15]
thread 1: bytes [ 16, 31]
thread 2: bytes [ 32, 47]
...
```

相邻线程在**同一条 16-byte load/store 指令**中正好拼成连续 32-byte sector；因此每个 sector 可以由两个线程填满，而不是 `f16x8` 的每条 `half2` 指令仅使用其中 8 bytes。

### 该 kernel 同时采用的第二项技巧：`__hadd2`

```cpp
__hadd2(HALF2(pack_a[i]), HALF2(pack_b[i]))
```

将同一个 32-bit `half2` 寄存器的两个 lane 分别相加：

```text
out.low  = a.low  + b.low
out.high = a.high + b.high
```

循环执行四次，正好覆盖 8 个 half：

```text
8 half = 4 × half2 = 4 × __hadd2
```

因此它与 `f16x8` 的区别可精确写成：

| 处理 8 个 half 的阶段 | `f16x8` | `f16x8pack` |
| --- | ---: | ---: |
| 输入读取 | 8 个 4-byte `half2` load（a、b 各 4 个） | 2 个 16-byte load（a、b 各 1 个） |
| FP16 加法 | 8 个 `__hadd` | 4 个 `__hadd2` |
| 输出写回 | 4 个 4-byte `half2` store | 1 个 16-byte store |

### 编译后的证据

**已验证**：用户提供的 NCU Source/SASS 截图中，`f16x8pack` 对应的完整路径出现两条 `LDG.E.128` 和一条 `STG.E.128`。这证实当前 H200 编译产物确实生成了源码期望的 128-bit 全局 load/store，而不只是停留在 `float4` 的源码意图。

截图还显示 `HADD2` 与 `HFMA2.MMA` 混用。后者在这里是两个 FP16 lane 的 fused multiply-add 形式，可用乘数 1 实现等效加法；它不是 Tensor Core 矩阵乘。无论后端为某些 lane 选择 `HADD2` 还是 `HFMA2`，该源码循环表达的都是四组 `half2` 加法。

### 数据是否支持这两个改动有效

**已验证**：同一份 `4096x4096` NCU 报告中，`f16x8pack` 的 profiler duration 为 `23.94 us`，`f16x8` 为 `29.73 us`；前者低约 19.5%。这是一份 profiler 测量，不能替代正式 benchmark latency。

**已验证**：正式 H200 benchmark 的 9 个 shape 中，`f16x8pack` 相对标量 `f16` 为 `1.104x–2.545x`；相对非 pack 的 `f16x8` 为约 `1.003x–1.710x`。这支持该组合在现有 shape 与测量方法下有效，但不能将全部差异单独归因于 128-bit 访问或 `__hadd2` 中的任一项。

## 7. `f16x8pack` 解决后，为什么仍然看到 Long Scoreboard

`f16x8pack` 解决的是 `f16x8` 中“宽度为 16 bytes 的线程工作被拆成多条 4-byte 指令”这一问题；它没有改变 elementwise add 的数据依赖：先等 `a`、`b` 从 L1TEX/L2/DRAM 到达，才可执行加法，再写回 `c`。

**已验证**：用户提供的 `4096x4096` NCU 结果中，`f16x8pack` 有：

| 指标 | 值 | 含义 |
| --- | ---: | --- |
| Memory Throughput | 3.57 TB/s | 当前 kernel 观测到的总内存吞吐，不是理论峰值 |
| Max Bandwidth | 74.31% | 距该 NCU 指标的峰值仍有余量 |
| Mem Busy | 55.90% | 内存单元忙碌度中等，不是满载 |
| Mem Pipes Busy | 14.03% | 不是 load/store 指令发射管线已饱和 |
| L1/TEX Hit Rate | 0% | 此次流式访问没有观察到 L1 重用 |
| L2 Hit Rate | 34.10% | 其余访问仍需向更低层缓存/DRAM 获取 |
| Local Memory Spilling Requests | 0 | 没有观察到局部数组造成的 local-memory spill |
| Long Scoreboard | 平均 108.7 cycles | warp 常在等待 L1TEX 数据依赖 |

**推断**：这表明当前瓶颈从 `f16x8` 的明显 sector 浪费，转为流式数据加载延迟及其隐藏不足。SASS/Source 视图把大量 stall 采样标在 `__hadd2` 源行，并不表示加法本身昂贵；该加法是先前 `LDG.E.128` 结果的消费者，warp 在此处第一次必须等待数据到位，所以等待被归因到这里。

**不能由当前数据推出**：shared memory 一定能加速，或只调大/调小 block 一定能加速。此算子每个输入元素只使用一次，显式搬入 shared memory 不会制造重用，反而会增加同步与额外指令；是否存在 launch 配置带来的小幅收益，需要单独远端实验验证。

## 8. 这些技巧成立的共同前提

### 8.1 对齐：宽访问的正确性契约

| 访问形式 | 所需自然对齐 |
| --- | ---: |
| `half2` | 4 bytes |
| `float4` | 16 bytes |
| `f16x8pack` 的 128-bit 访问 | 16 bytes |

`idx` 分别按 2、4、8 倍增，因而只要基址已满足对齐，线程偏移也会维持相应对齐。当前 benchmark 使用 CUDA allocator 产生的 contiguous Tensor，通常满足这个前提。

但 binding 没有检查 contiguous、起始地址或 stride。一个错位切片即使 dtype 正确，也可能不适合这些宽访问。`f16x8pack` 的局部数组也没有显式 `alignas(16)`；当前 SASS 与“无 local spill”证明这次编译/运行没有出现可见 spill，但源码层面仍应把局部对象的 16-byte 访问对齐当作前提而非自动保证。

### 8.2 尾部：kernel 分支正确，不等于 launch 覆盖正确

宽版本都写了安全尾部：

```cpp
if (idx + width - 1 < N) {
  // 完整向量
} else if (idx < N) {
  // 标量 tail
}
```

但 tail branch 只有在线程真的被启动时才能执行。当前二维 launcher 对快速分支使用：

```text
block = floor(K / width)
grid  = S
```

当 `K` 不能整除 `width` 时，它创建的线程少于 `ceil(N / width)`，遗漏的 thread 根本不会进入 tail 分支；`K < width` 时 block 甚至可能为零。当前 benchmark 的 `K` 都能被 8 整除，因此尚未验证这种输入。

### 8.3 宽访问、寄存器与 local memory 不是同一个概念

`f16x8pack` 写了：

```cpp
half pack_a[8], pack_b[8], pack_c[8];
```

固定长度数组在 CUDA 前端可先表示为可寻址的 PTX `.local` 对象；后端可能把它完全标量化进寄存器，也可能因为地址可见、动态索引或寄存器压力生成 local-memory 访问。源码中的“local”不等于最终真的读写显存。

当前 `#pragma unroll` 使循环次数固定，且 NCU 报告 `Local Memory Spilling Requests = 0`，支持这次 H200 编译结果没有可见 spill。它不构成对所有 CUDA 版本、编译参数和后续代码修改的保证。

### 8.4 block/grid 配置会混入版本比较

当前 launcher 让 block size 依赖 `n_elements` 与二维 shape。以现有测试为例，`f16x8`/`f16x8pack` 会出现 128、256、512 threads/block，而 `f16x2` 会出现 512、1024 或 128 threads/block。每线程元素数的变化和 block geometry 的变化同时发生。

所以正确的归因层次是：

```text
benchmark 的版本差异
= 向量宽度 + 指令形式 + packed arithmetic + launch geometry + cache 状态
```

不能只凭一个时间差就断言其中任一项独自贡献了全部收益。

## 9. 可复用的分析顺序

这组 kernel 提供的可迁移方法不是“总是用 x8 pack”，而是以下顺序：

1. **先看基线的 warp 地址映射**：标量相邻线程是否已连续；若已连续，就不要误诊为普通 uncoalesced access。
2. **区分线程工作量和单条访存宽度**：一个线程处理 16 bytes，仍可能被拆成多条窄指令并浪费 sector。
3. **区分 memory packing 与 packed arithmetic**：`half2` 的 4-byte 搬运，不自动等于 `__hadd2` 双 lane 运算。
4. **用 NCU 验证源码意图**：查看实际 `LDG.E.128`/`STG.E.128`、sector 利用率、local spill 和 stall 原因；不要把 `float4` 宏直接当作性能事实。
5. **把对齐、尾部与 launch 纳入接口契约**：这些不是实现细节，而是向量化版本正确覆盖输入的条件。
6. **在一个问题解决后重新定位瓶颈**：`f16x8pack` 消除了可观测的窄访问 sector 浪费，但 NCU 显示剩余问题是流式内存等待；不能继续用同一条“访存不合并”的解释。

## 10. 结论与适用范围

当前实现展示的是一条清晰的递进关系：

```text
标量版本
  -> 用更大每线程工作量摊薄控制与访存开销
  -> 发现 half2 窄指令在 x8 映射下浪费 sector
  -> 用 128-bit pack 让每条指令的 warp 地址连续填满 sector
  -> 用 __hadd2 将两个 FP16 lane 一起计算
  -> 剩余瓶颈回到流式数据加载延迟
```

其中 `f16x8pack` 并非“普适最优模板”。它适用于连续、对齐、能够按 8 个 FP16 分组且 launcher 覆盖正确的场景。对带广播、任意 stride、频繁错位切片、短向量或不同 GPU/编译器版本，需要重新检查这些前提与 profiler 证据。
