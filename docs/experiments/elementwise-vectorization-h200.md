# H200 Elementwise Add 向量化实验

## 实验目的

比较仓库中六个 elementwise add CUDA 实现与对应 dtype 的 `torch.add(..., out=...)`，观察每线程工作量、向量化 load/store 和 packed FP16 算术在当前 NVIDIA H200 环境中的表现。

## 环境与复现信息

| 字段 | 值 | 状态 |
| --- | --- | --- |
| commit | 未提供 | 待补充 |
| GPU | NVIDIA H200 | 用户提供 |
| Compute Capability | 9.0 | 用户提供 |
| Global Memory | 143156 MiB | 用户提供 |
| L2 Cache | 62914560 bytes（60 MiB） | 用户提供 |
| CUDA Driver / Runtime | 13.0 / 13.0 | 用户提供 |
| PyTorch | 未提供 | 待补充 |
| 执行命令 | 未提供 | 待补充 |
| stdout | 已提供 benchmark 主体 | 已记录 |
| stderr | 未提供 | 待补充 |

由于 commit 未提供，本文使用当前工作树源码解释结果，但不能确认远端运行代码与当前工作树逐字一致。

## Benchmark 方法

源码位置：[test.py](../../kernel/elementwise/test.py)。

- 输入：随机 contiguous CUDA Tensor，shape 为 `(S, K)`；
- `S,K ∈ {1024, 2048, 4096}`，共 9 个 shape；
- dtype：FP32 和 FP16；
- warmup：10 次；
- iterations：1000 次；
- baseline：相同输出 Tensor 上的 `torch.add(..., out=...)`；
- 计时：warmup 后执行一次 `torch.cuda.synchronize()`，使用 `time.time()` 包围 1000 次 Python 调用，最后再次同步；
- statistic：总墙钟时间除以 1000 的 arithmetic mean，单位 ms；
- 编译、扩展加载、输入生成、dtype 转换和结果拷回 CPU不在计时区间内。

该方法测量的是 Python 调用、dispatcher/PyBind、kernel launch 和 GPU 执行组成的批量平均成本，不是通过 CUDA event 隔离出的纯 device kernel latency。

## 正确性观察

每次 benchmark 仅打印输出展平后的前两个元素。用户输出中所有 custom implementation 的这两个值都与相同 dtype 的 PyTorch 输出一致。

这只能标记为部分观察，不能标记为完整正确性验证：

- 没有对完整 Tensor 执行 `allclose` 或误差统计；
- 所有 `N` 都能被 8 整除，未覆盖任何向量化尾部路径；
- 没有覆盖空 Tensor、小于向量宽度、非连续 Tensor、不同 shape 或不同 device；
- 没有提供独立的错误输出或 sanitizer 结果。

## 原始 latency 与相对 PyTorch speedup

派生数据统一使用：

```text
speedup = torch_latency / implementation_latency
```

`speedup > 1` 表示 custom implementation 快于本次 PyTorch baseline。

### FP32

| shape | f32 (ms) | vs torch | f32x4 (ms) | vs torch | torch (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 0.00422525 | 1.409× | 0.00393581 | 1.513× | 0.00595498 |
| 1024×2048 | 0.00704432 | 0.859× | 0.00474811 | 1.274× | 0.00605011 |
| 1024×4096 | 0.01737261 | 0.766× | 0.01346993 | 0.988× | 0.01331067 |
| 2048×1024 | 0.00629067 | 0.950× | 0.00466895 | 1.279× | 0.00597382 |
| 2048×2048 | 0.01705122 | 0.775× | 0.01333618 | 0.991× | 0.01321626 |
| 2048×4096 | 0.03223252 | 0.828× | 0.02645063 | 1.009× | 0.02668524 |
| 4096×1024 | 0.02004647 | 0.664× | 0.01345420 | 0.989× | 0.01330495 |
| 4096×2048 | 0.03253150 | 0.818× | 0.02657247 | 1.002× | 0.02662492 |
| 4096×4096 | 0.06112003 | 0.814× | 0.04936385 | 1.008× | 0.04976153 |

### FP16

表中每个 custom 单元格为 `latency / speedup vs torch`。

| shape | f16 (ms / ×) | f16x2 (ms / ×) | f16x8 (ms / ×) | f16x8pack (ms / ×) | torch (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | 0.00402021 / 1.504× | 0.00368285 / 1.642× | 0.00365257 / 1.655× | 0.00364304 / 1.660× | 0.00604653 |
| 1024×2048 | 0.00704145 / 0.858× | 0.00432658 / 1.396× | 0.00432014 / 1.398× | 0.00363040 / 1.663× | 0.00603843 |
| 1024×4096 | 0.01190352 / 0.510× | 0.01206732 / 0.503× | 0.00800800 / 0.759× | 0.00468445 / 1.297× | 0.00607467 |
| 2048×1024 | 0.00617671 / 0.981× | 0.00403619 / 1.502× | 0.00429511 / 1.411× | 0.00361848 / 1.675× | 0.00606203 |
| 2048×2048 | 0.01188946 / 0.510× | 0.00664806 / 0.913× | 0.00669622 / 0.906× | 0.00467157 / 1.299× | 0.00606918 |
| 2048×4096 | 0.02692461 / 0.502× | 0.02297831 / 0.588× | 0.01585340 / 0.852× | 0.01339221 / 1.009× | 0.01351309 |
| 4096×1024 | 0.01033664 / 0.586× | 0.00581217 / 1.042× | 0.00717211 / 0.844× | 0.00486827 / 1.244× | 0.00605679 |
| 4096×2048 | 0.02669787 / 0.506× | 0.02023101 / 0.668× | 0.01552153 / 0.870× | 0.01337957 / 1.010× | 0.01350880 |
| 4096×4096 | 0.05090380 / 0.518× | 0.04282641 / 0.616× | 0.02908897 / 0.906× | 0.02656174 / 0.993× | 0.02636409 |

## Launcher 配置对结果的影响

当前 launcher 对二维 Tensor 使用 shape-dependent 配置。以下为本次 shape 的 threads/block；`grid=S` 表示一个 block 对应一行，`fallback` 表示 `grid=ceil(N/256)`。

| implementation | K=1024 | K=2048 | K=4096 |
| --- | --- | --- | --- |
| `f32` / `f16` | 1024，grid=S | 256，fallback | 256，fallback |
| `f32x4` | 256，grid=S | 512，grid=S | 1024，grid=S |
| `f16x2` | 512，grid=S | 1024，grid=S | 128，fallback |
| `f16x8` / `f16x8pack` | 128，grid=S | 256，grid=S | 512，grid=S |

**源码事实**：同一个 implementation 在不同 `K` 下可能使用不同 threads/block。因此相同 `N` 的 shape 不是严格相同的 launch 实验。

例如 `N=4,194,304` 时，`f16x2` 的三组数据为：

| shape | threads/block | latency |
| --- | ---: | ---: |
| 1024×4096 | 128 | 0.01206732 ms |
| 2048×2048 | 1024 | 0.00664806 ms |
| 4096×1024 | 512 | 0.00581217 ms |

**推断**：launch geometry 是这组三倍 shape 差异的重要候选原因。没有 occupancy、register 或 scheduler profiler 指标，不能进一步断言具体硬件瓶颈。

## 源码内版本比较

### FP32

`f32x4` 相对 `f32` 在全部 shape 上均更快：

```text
speedup range: 1.073×–1.490×
```

该数据支持“当前源码和 launch 配置组合下，四元素/线程版本减少了平均执行时间”，但不能单独证明收益全部来自一条 128-bit load/store，因为两个版本的 threads/block 也不同。

### FP16

`f16x8pack` 相对 `f16` 在全部 shape 上均更快：

```text
speedup range: 1.104×–2.545×
```

与 `f16x8` 相比，pack 版本从四组 `half2` load/store 和逐 lane `__hadd`，变为源码表达的一组 128-bit load/store 和四次 `__hadd2`。本次 pack 相对 x8 的结果范围约为 `1.003×–1.710×`。

这是向量化访存和 packed arithmetic 组合的证据，不能把差值精确拆分给其中任一因素；两个版本需要 profiler 指令计数才能完成归因。

## 工作集与 H200 L2

忽略 cache line 和额外运行时流量，一次 elementwise add 的逻辑数据量为：

```text
FP32: N × (4-byte a + 4-byte b + 4-byte c) = 12N bytes
FP16: N × (2-byte a + 2-byte b + 2-byte c) = 6N bytes
```

H200 的用户提供 L2 容量为 60 MiB。各元素规模的逻辑工作集为：

| N | FP32 | FP16 |
| ---: | ---: | ---: |
| 1,048,576 | 12 MiB | 6 MiB |
| 2,097,152 | 24 MiB | 12 MiB |
| 4,194,304 | 48 MiB | 24 MiB |
| 8,388,608 | 96 MiB | 48 MiB |
| 16,777,216 | 192 MiB | 96 MiB |

**推断**：每个实现计时前连续 warmup 10 次。逻辑工作集小于 60 MiB 的测试可能大量命中 L2，因此这些 latency 不应直接解释为 HBM 冷读带宽。

最大 shape 的有效数据移动率按逻辑字节数计算为：

```text
f32x4:     201326592 bytes / 0.04936385 ms ≈ 4.078 TB/s
f16x8pack: 100663296 bytes / 0.02656174 ms ≈ 3.789 TB/s
```

这些是派生的有效数据移动率，不是 profiler 测得的 DRAM bandwidth。

## 结论

- **已验证**：在本次 H200 输出覆盖的 shape 上，`f32x4` 始终快于仓库内 `f32`，`f16x8pack` 始终快于仓库内 `f16`。
- **已验证**：最大 shape 上，`f32x4` 与 PyTorch 分别为 `0.04936385 ms` 和 `0.04976153 ms`；`f16x8pack` 与 PyTorch 分别为 `0.02656174 ms` 和 `0.02636409 ms`，已经基本持平。
- **推断**：较大工作集下 custom 向量版本与 PyTorch 收敛，符合 elementwise add 逐渐受数据移动限制的解释。
- **环境相关**：小 shape 结果同时受热缓存、launch/Python 开销和不同 block 配置影响，不能仅按 kernel 内向量宽度排序。
- **待验证**：完整正确性、尾部路径、实际向量 load/store 指令、register/local-memory 使用、occupancy 与实际 DRAM/L2 throughput。

## 本地执行说明

本文仅整理用户提供的远端结果并分析当前源码。本地未运行 Python、CUDA、测试、benchmark、编译或 profiler。
