# ReLU：每线程粒度、packed FP16 max 与测量边界

本文解释当前六个 ReLU kernel 的问题链，并结合用户提供的 H200 NCU Summary 与 benchmark stdout。代码来自 [relu.cu](../../kernel/relu/relu.cu)，完整 benchmark 数据见 [H200 ReLU 向量化实验](../experiments/relu-vectorization-h200.md)。

证据标签：**源码事实**来自当前工作树；**已验证**来自用户 NCU 截图或 benchmark stdout；**推断**需要源码与部分数据共同支持；**待验证**需要更多远端产物。

## 1. 计算背景

ReLU 为：

```text
y[i] = max(0, x[i])
```

**源码事实**：每个结果读取一个输入、进行一次 max 并写一个输出，逻辑读写量为 FP32 8 bytes、FP16 4 bytes；没有跨元素重用或归约。标量 kernel 的相邻线程访问相邻元素，已具备连续 warp 地址映射。后续版本针对的是每线程工作量和访存/控制粒度，而不是把不连续访问改为连续访问。

## 2. NCU 记录与证据范围

截图显示 H200（CC 9.0、132 SM、SM Frequency 1.48 GHz、`python3.12`）的一个六 kernel report。由 x8 行 `grid=(4096,1,1)`、`block=(512,1,1)` 和 launcher 可**推断**输入为 `(4096,4096)`。截图未给出 commit、完整命令、CUDA/PyTorch 版本、`--check` 输出或 report 文件；NCU Duration 不进入常规 benchmark 性能表。

| kernel | Duration (µs) | registers/thread | grid | block | Compute Throughput 显示值 | Memory Throughput 显示值 | NCU Estimated Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `relu_f32_kernel` | 53.73 | 16 | 65536 | 256 | 50.22 | 44.62 | 49.78% |
| `relu_f32x4_kernel` | 34.14 | 16 | 4096 | 1024 | 20.10 | 68.52 | 31.48% |
| `relu_f16_kernel` | 48.22 | 16 | 65536 | 256 | 54.84 | 21.25 | 45.16% |
| `relu_f16x2_kernel` | 42.53 | 16 | 65536 | 128 | 31.23 | 23.88 | 68.77% |
| `relu_f16x8_kernel` | 17.95 | 16 | 4096 | 512 | 17.49 | 73.95 | 64.40% |
| `relu_f16x8_pack_kernel` | 16.74 | 16 | 4096 | 512 | 12.19 | 57.71 | 42.29% |

Compute/Memory Throughput 仅按 Summary 的显示值记录，截图未显示完整列单位，不能延伸为具体带宽或利用率。Estimated Speedup 是 NCU rule 的潜在上界，不是实现间实测速率。

## 3. 实现全景

| kernel | 前一版的具体问题 | 新机制 | 解决内容 | 剩余限制 | 证据 |
| --- | --- | --- | --- | --- | --- |
| `relu_f32_kernel` | 无，FP32 标量起点 | 1 thread = 1 FP32 | 建立连续标量基线 | 每元素仍有独立线程、索引与 load/store | 源码事实；NCU Summary |
| `relu_f32x4_kernel` | FP32 每线程粒度过细 | `float4`，1 thread = 4 FP32 | 源码表达 16-byte 连续搬运 | 4 次标量 max；launch 也变化；宽指令未确认 | 源码事实；Duration 已验证 |
| `relu_f16_kernel` | 无，FP16 标量起点 | 1 thread = 1 half | 建立 FP16 标量基线 | 每线程只覆盖 2 bytes | 源码事实；NCU Summary |
| `relu_f16x2_kernel` | FP16 标量粒度过细 | `half2`，1 thread = 2 half | 两个连续 half 的打包读写 | 两次标量 `__hmax`；多余输出读取是否消除未知 | 源码事实；Duration 已验证 |
| `relu_f16x8_kernel` | x2 每线程工作量仍小 | 4 组 `half2`，1 thread = 8 half | 继续减少参与相同数据量的线程 | 4 组独立访存表达，8 次标量 max | 源码事实；Duration 已验证 |
| `relu_f16x8_pack_kernel` | x8 的 4 组 `half2` 访问 | 16-byte pack + 4 次 `__hmax2` | 源码表达宽搬运和两 lane FP16 max | 宽指令/local memory 待确认；仍有尾部契约 | 源码事实；Duration 已验证 |

## 4. FP32：从标量到 `float4`

标量 f32 的线程 `t` 处理一个 `x[idx]`；f32x4 将起点改为 `4 * global_thread_id`，以 `float4` 读取和写回四个元素，并分别执行四次 `fmaxf`。一个 warp 的 x4 线程起点间隔 16 bytes，整体覆盖连续 512 bytes。

**已验证**：本次 NCU 中 f32x4/f32 为 `53.73 / 34.14 = 1.574×`；benchmark 的 9 个 shape 中为 `1.030×–1.887×`。这支持当前源码与 launch 配置组合有效，但 f32 的 `(65536,256)` 与 f32x4 的 `(4096,1024)` 同时不同，不能把收益完全归因于 `float4`。

**待验证**：需 f32x4 的 Source/SASS 中对应 CUDA 行与 `LDG`/`STG`，才能确认 `FLOAT4` 是否实际生成 128-bit 全局访问。

## 5. FP16：从 `half2` 到 `__hmax2` 与 16-byte pack

`f16x2` 用 `half2` 访问两个 half，但源码将 `.x/.y` 分别用 `__hmax` 计算；`HALF2(y[idx])` 的初始读取随后两个 lane 都被覆盖，是否被后端删除需 SASS 确认。`f16x8` 用四组 `half2` 覆盖八个 half，仍是八次标量 `__hmax`。

`f16x8pack` 保持 8 half/thread，但使用：

```cpp
LDST128BITS(pack_x[0]) = LDST128BITS(x[idx]);
for (int i = 0; i < 8; i += 2)
  HALF2(pack_y[i]) = __hmax2(HALF2(pack_x[i]), z2);
LDST128BITS(y[idx]) = LDST128BITS(pack_y[0]);
```

**源码事实**：这同时表达一次 16-byte 输入/输出搬运和四组 packed FP16 max；它不同于 Sigmoid 的 x8pack，后者仍逐 lane 调用 `hexp`。

**已验证**：NCU 中 f16x8pack/f16x8 为 `17.95 / 16.74 = 1.072×`，两者都是 16 registers/thread、相同 `(4096,512)` launch。benchmark 的 9 个 shape 中该比值为 `0.971×–1.170×`，其中 3 组 pack 略慢。因此，pack 效果是 shape/测量条件相关的，不能只报更快的组。

**待验证**：`LDST128BITS` 是否变为宽 `LDG`/`STG`、数组是否发生 local-memory traffic、以及 `__hmax2` 的最终指令形式，都必须由 Source/SASS 与 Local Memory 指标确认。

## 6. 如何解读当前 NCU rule

当前选中的 f16x8pack kernel 的截图显示：

- **已验证**：Long Scoreboard 平均为 65.1 cycles，占平均 75.4 个发射间隔 cycles 的约 86.3%；它表明采样 warp 常在等待 L1TEX 相关数据依赖，但截图未显示被等待 load 的 SASS 生产者。
- **已验证**：理论 occupancy 为 100%，achieved occupancy 为 66.7%。这不是自动等于 block size 错误或可直接获得 33.34% 加速；需要 active warps、scheduler 与 workload-balance 指标解释。
- **已验证**：33,569,024 bytes 发送至 L2 Compression unit，压缩成功率 0.00%。这条 rule 随数据分布和压缩策略变化，不是稳定的源码收益。

**源码事实**：ReLU 的每个输入元素只使用一次，没有可复用的数据块。因此仅凭 Long Scoreboard rule 不能推出 shared memory 会加速；是否等待 global load、cache miss 或其他依赖，需要 Source/SASS、Memory Workload Analysis、L1TEX access pattern 与 scheduler stall 页面共同确认。

## 7. 正确性与测量前提

- 向量版本要求连续、对齐，且二维 `K` 可被对应宽度整除；当前 kernel 的尾部访问不安全，详见 [ReLU README](../../kernel/relu/README.md)。
- benchmark 的 9 组仅打印前两个值。它支持这 18 个样本的一致性观察，不替代完整输出校验。
- custom benchmark 复用预分配输出，PyTorch baseline 每轮分配新输出。任何 `torch_latency / custom_latency` 都保留这个口径，不是纯 kernel 对比。
- NCU replay Duration 与普通 benchmark latency 是不同测量，不能互相替换。

## 8. 可复用的分析顺序

1. 先检查标量 warp 是否已连续访问；不要把每线程标量访问自动称为不合并。
2. 区分每线程元素数、源码中的访问类型和最终 SASS 指令宽度。
3. 区分 `half2` 打包搬运与 `__hmax2` packed FP16 算术。
4. 记录 grid、block、register 与 cache/测量条件，再解释版本时间差。
5. 用 Source/SASS、local-memory、L1TEX pattern 和 stall 页面验证 Summary rule，避免把 Estimated Speedup 写成实测加速。

## 本地执行说明

本文只分析当前源码和用户提供的远端 benchmark/NCU 结果；本机没有运行 CUDA 构建、测试、benchmark 或 profiler。
