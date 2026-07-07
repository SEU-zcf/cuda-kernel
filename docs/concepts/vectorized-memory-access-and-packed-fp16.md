# 向量化访存与 Packed FP16 算术

## 1. 问题背景

Elementwise add 对每个输出只做一次加法：

```text
c[i] = a[i] + b[i]
```

但每个结果至少需要读 `a`、读 `b`、写 `c`。忽略 cache 和 write policy：

```text
FP32: 1 FLOP / 12 bytes
FP16: 1 FLOP / 6 bytes
```

其算术强度很低。实现优化的重点通常不是增加算术吞吐，而是减少地址计算、load/store 指令、线程调度等开销，并让数据移动路径有效工作。

当前仓库用 [elementwise.cu](../../kernel/elementwise/elementwise.cu) 展示四个相互关联但不能混为一谈的机制：

1. warp 级合并访存；
2. 单线程处理多个连续元素；
3. 使用宽类型表达向量 load/store；
4. 使用 `half2` packed arithmetic 在一条指令中计算两个 FP16 lane。

## 2. 合并访存不等于向量化访存

标量版本中，相邻线程分别访问：

```text
thread 0 -> a[0]
thread 1 -> a[1]
thread 2 -> a[2]
...
```

这已经满足相邻线程访问相邻地址的合并访存模式。改成 `float4` 或每线程八个 half，并不是把“未合并”变成“合并”；它改变的是单线程指令粒度和 warp 内参与同一元素数量所需的线程数。

以 FP32 为例：

```text
scalar: 每线程 1 个 float，warp 一轮覆盖 128 bytes
float4: 每线程 4 个 float，warp 一轮覆盖 512 bytes
```

两者都可以在 warp 层面形成连续访问。`float4` 的潜在收益来自更少的动态 load/store 指令和地址/索引工作，而不是减少算法必须移动的逻辑字节数。

## 3. 宽类型只改变解释方式

[pack.cuh](../../kernel/common/pack.cuh) 中的宏通过指针重解释构造宽访问：

```cpp
#define FLOAT4(value) \
  (reinterpret_cast<float4 *>(&(value))[0])

#define HALF2(value) \
  (reinterpret_cast<half2 *>(&(value))[0])

#define LDST128BITS(value) \
  (reinterpret_cast<float4 *>(&(value))[0])
```

`LDST128BITS(a[idx])` 将从 `a[idx]` 开始的 16 bytes 解释为一个 `float4` 对象。用于 FP16 数组时，它仍然复制原始 128 bits，不会把八个 half 数值转换成四个 float 数值。

源码中的宽类型表达了编译器生成宽 load/store 的机会；是否最终形成预期指令，需要检查编译产物。源码层面的 `float4` 不能直接升级为“已生成单条 128-bit GPU 指令”的性能事实。

## 4. 每线程多个元素

### 4.1 `float4`：宽访存，标量计算

`elementwise_add_f32x4_kernel` 让线程 `t` 从 `4t` 开始处理四个 FP32：

```cpp
float4 reg_a = FLOAT4(a[idx]);
float4 reg_b = FLOAT4(b[idx]);

reg_c.x = reg_a.x + reg_b.x;
reg_c.y = reg_a.y + reg_b.y;
reg_c.z = reg_a.z + reg_b.z;
reg_c.w = reg_a.w + reg_b.w;

FLOAT4(c[idx]) = reg_c;
```

load/store 以 16-byte 类型表达，但四个分量仍是四次普通 FP32 加法。

### 4.2 `half2`：打包存储不代表 packed arithmetic

`elementwise_add_f16x2_kernel` 以 `half2` 加载两个 half，但计算是：

```cpp
reg_c.x = __hadd(reg_a.x, reg_b.x);
reg_c.y = __hadd(reg_a.y, reg_b.y);
```

这里是两次标量 half 加法。`half2` 仅承担打包 load/store 和临时存储。

`elementwise_add_f16x8_kernel` 重复四组相同模式：每线程八个 half、四组 `half2` load/store、八次标量 `__hadd`。

### 4.3 `__hadd2`：两个 lane 的 packed arithmetic

`elementwise_add_f16x8_pack_kernel` 使用：

```cpp
HALF2(pack_c[i]) =
    __hadd2(HALF2(pack_a[i]), HALF2(pack_b[i]));
```

一次 `__hadd2` 同时计算两个 FP16 lane。循环 `i=0,2,4,6`，因此四次 packed add 覆盖八个元素。

这一区别很重要：

```text
half2 load + 两次 __hadd  = 打包访存、标量算术
half2 load + 一次 __hadd2 = 打包访存、packed 算术
```

## 5. 128-bit pack 的完整执行过程

每个线程负责 `idx = 8 × global_thread_id` 开始的八个 half：

```text
load a[idx:idx+8]  -> 16 bytes
load b[idx:idx+8]  -> 16 bytes
4 × __hadd2        -> 8 results
store c[idx:idx+8] -> 16 bytes
```

相邻线程的起始地址相差 16 bytes，因此一个 warp 的线程起点覆盖连续的 512-byte 区间。硬件仍会把这些请求拆分成适合 cache sector、内存事务和总线的数据单元；“每线程一条 128-bit load”不等于“整个 warp 只发生一次显存事务”。

## 6. 对齐是宽访问的正确性前提

宽类型通常要求对应的自然对齐：

```text
half2:  4-byte alignment
float4: 16-byte alignment
128-bit FP16 pack: 16-byte alignment
```

当前 kernel 的 `idx` 分别乘以 2、4 或 8，因此只要 base pointer 已对齐，线程偏移会继续保持所需对齐。当前 benchmark 使用 CUDA allocator 创建的 contiguous Tensor，通常满足这一前提。

但 binding 没有检查 contiguous 或 pointer alignment。一个 dtype 正确但起始地址偏移的切片，可能不满足宽访问契约。

另一个独立问题是局部数组：

```cpp
half pack_a[8], pack_b[8], pack_c[8];
LDST128BITS(pack_a[0]) = LDST128BITS(a[idx]);
```

数组元素类型只自然要求 2-byte 对齐，而代码用 `float4*` 访问它。编译器可能根据实际访问提高 local object 对齐，但源码没有显式提供 16-byte 对齐保证。这是正确性和代码生成的待验证前提。

## 7. register、local address space 与 local memory

固定长度局部数组是可寻址对象，CUDA 前端可能先把它表示在 PTX `.local` address space。随后编译器可能：

- 完全展开并把元素标量化到 registers；
- 保留可寻址 local object；
- 因动态索引、地址使用或 register pressure 产生 local-memory traffic。

因此，“源码里是局部数组”不能直接推出“数据一定在 registers”；看到 PTX `.local` 也不能单独说明每次访问最终都发生在显存。最终结果需要结合 SASS、register count 和 local load/store profiler 指标判断。

`f16x8` 使用多个显式 `half2` 临时值，`f16x8pack` 使用三个八元素数组。二者的源码组织不同，资源使用不能仅按变量个数判断。

## 8. 尾部路径与线程覆盖

宽版本只在完整向量存在时执行宽访问：

```cpp
if (idx + width - 1 < N) {
  // vector path
} else if (idx < N) {
  // scalar tail
}
```

这个模式避免最后一个向量越界，但它有一个前提：launcher 必须至少创建 `ceil(N / width)` 个线程。

当前二维 launcher 使用：

```text
block = floor(K / width)
grid  = S
```

当 `K` 不能被 `width` 整除时，总线程数少于 `ceil(N/width)`，遗漏的不只是最后一个线程内部的尾部；kernel 的 tail 分支没有机会执行。尾部处理正确性由 kernel 条件和 launch 覆盖共同决定，不能只检查 kernel 内的 `else if`。

## 9. Launch geometry 与向量宽度耦合

当前 launcher 用 `256 / n_elements` 作为 fallback block size，因此向量越宽，fallback threads/block 越少：

```text
width 1 -> 256 threads
width 2 -> 128 threads
width 4 -> 64 threads
width 8 -> 32 threads
```

二维快速分支又使用 `K / width`，本次测试中可产生 128、256、512、1024 等不同 block size。

这会同时改变：

- 每个 block 的 warp 数；
- 每个 SM 可驻留 block/warp 的约束；
- 调度和 latency hiding；
- 每 block 的 register 总量；
- grid 中 block 的数量。

因此比较两个向量版本时，观测差异是 kernel 指令结构与 launch geometry 的组合结果。只有保持其他变量一致或使用 profiler 分解，才能进一步归因。

## 10. 当前 H200 数据提供的证据

完整数据见 [H200 Elementwise Add 向量化实验](../experiments/elementwise-vectorization-h200.md)。

### 已验证

- `f32x4` 在 9 个 shape 上均快于仓库内标量 `f32`，加速范围为 `1.073×–1.490×`。
- `f16x8pack` 在 9 个 shape 上均快于仓库内标量 `f16`，加速范围为 `1.104×–2.545×`。
- pack 相对非 pack `f16x8` 的范围约为 `1.003×–1.710×`。
- 在最大 shape 上，`f32x4` 和 `f16x8pack` 与 PyTorch baseline 分别约为 `1.008×` 和 `0.993×`，基本持平。

### 推断

- 数据支持“增加每线程工作量并组合宽访存与 packed FP16 算术，可以降低当前实现的平均时间”。
- 较大 shape 下 custom 与 PyTorch 收敛，符合低算术强度 elementwise add 逐渐受数据移动限制的解释。
- H200 有 60 MiB L2，benchmark 又在计时前 warmup 10 次。逻辑工作集小于 L2 的 shape 可能主要反映热缓存和 launch 开销，而不是 HBM 极限。

### 数据不能证明的事项

- 不能证明源码一定生成预期数量的 128-bit 指令；
- 不能把 pack 相对 x8 的差值单独归因于 `__hadd2` 或 128-bit load/store；
- 不能证明局部 pack 数组完全驻留 registers；
- 不能从当前结果确认尾部路径、非连续输入或错位指针正确；
- 不能把单次 bulk mean 推广到其他 GPU、CUDA/PyTorch 版本或冷缓存场景。

## 11. 常见错误

1. 把标量访问称为“未合并”，忽略相邻线程本来就在访问相邻元素。
2. 把 `float4` 位级重解释误认为 FP16 到 FP32 的数值转换。
3. 使用 `half2` load/store，却逐 lane 计算，然后宣称使用了 packed arithmetic。
4. 只保证 `idx` 是向量宽度倍数，没有保证 base pointer 对齐。
5. kernel 写了 tail branch，但 launcher 没有创建足够线程覆盖尾部。
6. 看到局部数组就断言它在 registers，或看到 `.local` 就断言一定产生 DRAM traffic。
7. 比较向量宽度时同时改变 block size，却把全部差异归因于 load/store 指令。
8. 用经过多次 warmup 的小工作集结果计算“HBM 带宽”，忽略 L2 命中。

## 12. 可迁移经验

这些原则可迁移到 activation、bias add、scale、clamp 等逐元素算子：

- 先判断标量 warp 访问是否已经合并，再定义向量化真正要减少的开销；
- 把 memory packing 与 packed arithmetic 分开分析；
- 将 alignment、tail coverage 和 launcher geometry 视为向量化接口契约的一部分；
- 用逻辑字节数描述算法流量，用 profiler 区分 L2 与 DRAM 实际流量；
- 对性能结果同时记录每线程元素数、threads/block、grid、register 和工作集相对 cache 的大小。

具体 speedup 只适用于当前 H200 环境和本次测试方法，不应直接迁移到其他算子或设备。
