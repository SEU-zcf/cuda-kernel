# Block All Reduce：线程粒度、分层归约与全局原子合并

## 问题背景

当前算子把连续输入的全部元素归约为一个标量。每个 block 先独立求 partial sum，随后一个线程以 `atomicAdd` 合并到长度为 1 的输出。因而实现同时包含三层：线程局部累加、warp shuffle 归约、跨 warp 的 shared-memory 归约，以及跨 block 的全局原子合并。

以下讨论只覆盖 [reduce.cu](../../kernel/reduce/reduce.cu) 中已有的 20 个 binding/kernel。性能证据来自 [H200 benchmark 与 NCU Summary](../experiments/reduce-block-all-reduce-h200.md)；未在本机运行任何 CUDA 工具。

## 实现全景与问题链

| kernel | 前一版具体问题 | 新机制 | 解决内容 | 剩余限制 | 证据 |
| --- | --- | --- | --- | --- | --- |
| `f32_f32` | — | 每线程 1 个 FP32；warp shuffle + shared memory + `atomicAdd` | 建立分层 all-reduce | 16384 个 block 对同一标量原子合并 | 源码事实；NCU 已验证 16384×1024、16 regs |
| `f32x4_f32` | FP32 标量线程粒度为 1 | `float4` 源级 pack，每线程 4 个元素 | 4096×4096 时减少到 4096 个 block | 需 4 对齐且无尾部；实际 SASS 宽度未知 | benchmark 已验证 2.530×；NCU 已验证 4096×1024 |
| `f16_f16` | — | FP16 warp 累加，warp 间转 FP32 | 基线低精度归约路径 | FP16 warp 内舍入 | 源码事实；NCU 已验证 16384×1024 |
| `f16_f32` | `f16_f16` 的 warp 内 FP16 累加 | 每线程 half 转 FP32 后 shuffle | 改变 warp 内累加 dtype | 未改变 block 数或原子合并 | 源码事实；本次 benchmark 未显示大 shape 明显时间差 |
| `f16x2_f16` | 每线程仅覆盖一个 half | `half2` load，局部 FP16 加法 | 每线程 2 元素、512-thread fallback | 需偶数 K/对齐；FP16 舍入仍在 | benchmark 已验证 4096×4096 为 1.472× vs scalar；NCU 已验证 16384×512 |
| `f16x2_f32` | 同上 | `half2` 局部加法后转 FP32 shuffle | 同样的粒度变化与较高累加精度路径 | 局部 pair 已在 FP16 相加 | benchmark 已验证 1.471× vs scalar；NCU 已验证 16384×512 |
| `f16x8_pack_f16` | x2 仍有更多线程/block | 16-byte 源级 pack；每线程 8 half | 4096×4096 时 4096 个 512-thread row block | pack load 在尾部前发生；FP16 累加 | benchmark 已验证 4.109× vs scalar；NCU 已验证 4096×512 |
| `f16x8_pack_f32` | `f16x8_pack_f16` 的 FP16 局部累加 | 8 个 half 转 FP32 累加与 shuffle | 同样 pack 粒度的 FP32 累加路径 | pack 安全前提不变 | benchmark 已验证 4.121× vs scalar；NCU 已验证 4096×512 |
| `bf16_bf16` | — | BF16 warp/shared-memory 累加 | BF16 标量基线 | BF16 舍入 | 源码事实；NCU 已验证 16384×1024 |
| `bf16_f32` | `bf16_bf16` 的 BF16 warp 累加 | BF16 转 FP32 shuffle | 改变 warp 内累加 dtype | block 数未变 | 源码事实；NCU 已验证 16384×1024 |
| `bf16x2_bf16` | 每线程 1 个 BF16 | `__nv_bfloat162` load，局部 BF16 加法 | 每线程 2 元素 | 对齐/尾部与 BF16 舍入 | benchmark 已验证 1.574× vs scalar；NCU 已验证 16384×512 |
| `bf16x2_f32` | 同上 | pair 后转 FP32 shuffle | 同样的粒度变化与 FP32 warp path | pair 已先做 BF16 加法 | benchmark 已验证 1.576× vs scalar；NCU 已验证 16384×512 |
| `bf16x8_pack_bf16` | x2 仍有更多线程/block | 16-byte 源级 pack，8 个 BF16 | row-based 4096×512 launch | BF16 局部/warp 误差；尾部不安全 | benchmark 已验证 4.465× vs scalar；NCU 已验证 4096×512 |
| `bf16x8_pack_f32` | packed BF16 的低精度 warp path | BF16 局部加法后转 FP32 shuffle | FP32 warp/inter-warp path | 8 个元素局部仍在 BF16 加 | benchmark 已验证 4.365× vs scalar；NCU 已验证 4096×512 |
| `fp8_e4m3_f16` / `fp8_e5m2_f16` | — | 每线程 1 个 FP8 转 FP16 | FP8 标量基线 | FP8 输入量化、FP16 累加 | 源码事实；NCU 已验证 16384×1024 |
| `fp8_*x16_pack_f16` | FP8 标量线程粒度为 1 | 16-byte pack；每线程 16 个 FP8 转 FP16 | 4096×4096 时 4096×256 row launch | 需 16 元素完整 pack；实际宽 load 待 SASS 确认 | E4M3/E5M2 分别已验证 4.324×/4.288× vs scalar；NCU 已验证 4096×256 |
| `i8_i32` | — | INT8 转 INT32 后 shuffle | INT8 标量基线 | 仍是大量跨 block `atomicAdd` | 源码事实；NCU 已验证 16384×1024 |
| `i8x16_pack_i32` | 每线程 1 个 INT8 | 16-byte pack，16 个 INT8 累加为 INT32 | 4096×4096 时 4096×256 row launch | pack 对齐/尾部前提；INT32 溢出风险 | benchmark 已验证 4.071× vs scalar；NCU 已验证 4096×256 |

## 共同的分层归约机制

FP32 基线在 [reduce.cu](../../kernel/reduce/reduce.cu) 中先读取一个元素（第 41 行），利用 XOR shuffle 在 warp 内相加（第 45 行），每个 warp 的 lane 0 写入 shared memory（第 47–49 行），第一个 warp 再归约这些 partial（第 51–53 行），最后线程 0 原子加到全局 `y`（第 54–55 行）。其它 dtype 复用该结构，只改变局部读取、转换和累加类型。

**源码事实：**标量 FP32/FP16/BF16/FP8/INT8 的 `4096×4096` launcher 使用 flattened fallback：每个 1024-element block 产生一个 partial，因此 grid 为 16384。x2 仍使用 fallback，但 block 为 512 threads；pack 版本因 `K/E <= 1024` 进入 row-based 分支，grid 为 4096。这些不是只从公式推测：NCU Summary 已直接显示相应 grid/block，且所有 entry 都是 16 registers/thread。

**推断：**大 shape 上 pack 版本的端到端缩短主要与“每个线程处理更多元素”和“grid 从 16384 降至 4096”同时发生有关。benchmark 不能把这两个变化与任何单条内存指令的影响分离；因此不能仅凭 `float4` 或 `LDST128BITS` 宣称获得了特定的 128-bit SASS load。

## dtype 与数值边界

FP16 `f16_f16` 在 warp 内采用 `__hadd`，但把每个 warp 的结果转换为 FP32 后做 block 间 warp 归约；`f16_f32` 则在进入 shuffle 前已转 FP32。BF16 也有同构的两条路径。x2 版本先在低精度下做 pair sum，再选择低精度或 FP32 的 warp reduce，所以 “f32” 后缀并不意味着整条归约链都是 FP32。

用户 stdout 中同一 shape 的低精度输出确有差异，例如 `4096×4096` 的 BF16 custom 输出分布在约 `-1377.20` 至 `-1336.98`，而同次 PyTorch 行为 `-1352.00`。这是**已验证的数值结果**，但没有完整误差统计、输入 seed 或高精度 reference，不能据此给出误差上界或判定某个版本正确/错误。INT8 两个 custom 版本在这 9 组 stdout 中的整数结果一致；仍未单独覆盖 INT32 溢出边界。

## NCU 规则与证据缺口

选中的 FP16 x8 pack Summary 给出两个 rule：L2 compression rate 的 Estimated Speedup `52.00%`（屏幕所示 compression 成功率 `0.00%`）与 FP32 non-fused instructions 的 `12.66%`。它们均是固定算法结构下的潜在上界，不是相对其它实现的结果；本次实测 speedup 只应引用 experiment 文档的 mean-ms 比值。

要确认 pack 是否真的形成宽 LDG/STG、局部数组是否 spill，最小缺口是该 kernel 的 NCU Source 页面（含 CUDA 行与 SASS）以及 Local Memory、L1TEX Global Load/Store Access Pattern 页面。现有 Summary 不足以支持这些结论。

