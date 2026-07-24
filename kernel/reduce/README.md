# Block All Reduce Sum

## 算子定义

当前 extension 对输入 Tensor 的全部元素求和，返回一个长度为 1 的 CUDA Tensor：

```text
y[0] = sum(x[i])
```

`reduce.py` 以二维、连续的 `(S, K)` Tensor 调用所有版本，也可以把其他维度输入在 launcher 中展平。它不是按指定维度 reduce，也不实现 keepdim、stride-aware 索引或多阶段输出。

## 实现清单

| implementation | Python binding | CUDA kernel | 输入 dtype | 每线程元素数 | block 内累加 |
| --- | --- | --- | --- | ---: | --- |
| `f32_f32` | `block_all_reduce_sum_f32_f32` | `block_all_reduce_sum_f32_f32_kernel` | FP32 | 1 | FP32 |
| `f32x4_f32` | `block_all_reduce_sum_f32x4_f32` | `block_all_reduce_sum_f32x4_f32_kernel` | FP32 | 4 | FP32 |
| `f16_f16` | `block_all_reduce_sum_f16_f16` | `block_all_reduce_sum_f16_f16_kernel` | FP16 | 1 | warp 内 FP16，warp 间 FP32 |
| `f16_f32` | `block_all_reduce_sum_f16_f32` | `block_all_reduce_sum_f16_f32_kernel` | FP16 | 1 | FP32 |
| `f16x2_f16` | `block_all_reduce_sum_f16x2_f16` | `block_all_reduce_sum_f16x2_f16_kernel` | FP16 | 2 | 每线程/warp 内 FP16，warp 间 FP32 |
| `f16x2_f32` | `block_all_reduce_sum_f16x2_f32` | `block_all_reduce_sum_f16x2_f32_kernel` | FP16 | 2 | 每线程先 FP16 相加，随后 FP32 |
| `f16x8pack_f16` | `block_all_reduce_sum_f16x8_pack_f16` | `block_all_reduce_sum_f16x8_pack_f16_kernel` | FP16 | 8 | FP16 |
| `f16x8pack_f32` | `block_all_reduce_sum_f16x8_pack_f32` | `block_all_reduce_sum_f16x8_pack_f32_kernel` | FP16 | 8 | FP32 |
| `bf16_bf16` | `block_all_reduce_sum_bf16_bf16` | `block_all_reduce_sum_bf16_bf16_kernel` | BF16 | 1 | BF16 |
| `bf16_f32` | `block_all_reduce_sum_bf16_f32` | `block_all_reduce_sum_bf16_f32_kernel` | BF16 | 1 | FP32 |
| `bf16x2_bf16` | `block_all_reduce_sum_bf16x2_bf16` | `block_all_reduce_sum_bf16x2_bf16_kernel` | BF16 | 2 | 每线程/warp 内 BF16 |
| `bf16x2_f32` | `block_all_reduce_sum_bf16x2_f32` | `block_all_reduce_sum_bf16x2_f32_kernel` | BF16 | 2 | 每线程先 BF16 相加，随后 FP32 |
| `bf16x8pack_bf16` | `block_all_reduce_sum_bf16x8_pack_bf16` | `block_all_reduce_sum_bf16x8_pack_bf16_kernel` | BF16 | 8 | BF16 |
| `bf16x8pack_f32` | `block_all_reduce_sum_bf16x8_pack_f32` | `block_all_reduce_sum_bf16x8_pack_f32_kernel` | BF16 | 8 | BF16 局部相加，warp reduce 转 FP32 |
| `fp8e4m3_f16` | `block_all_reduce_sum_fp8_e4m3_f16` | `block_all_reduce_sum_fp8_e4m3_f16_kernel` | FP8 E4M3FN | 1 | FP8 转 FP16 后累加 |
| `fp8e4m3x16pack_f16` | `block_all_reduce_sum_fp8_e4m3x16_pack_f16` | `block_all_reduce_sum_fp8_e4m3x16_pack_f16_kernel` | FP8 E4M3FN | 16 | FP8 转 FP16 后累加 |
| `fp8e5m2_f16` | `block_all_reduce_sum_fp8_e5m2_f16` | `block_all_reduce_sum_fp8_e5m2_f16_kernel` | FP8 E5M2 | 1 | FP8 转 FP16 后累加 |
| `fp8e5m2x16pack_f16` | `block_all_reduce_sum_fp8_e5m2x16_pack_f16` | `block_all_reduce_sum_fp8_e5m2x16_pack_f16_kernel` | FP8 E5M2 | 16 | FP8 转 FP16 后累加 |
| `i8_i32` | `block_all_reduce_sum_i8_i32` | `block_all_reduce_sum_i8_i32_kernel` | INT8 | 1 | INT32 |
| `i8x16pack_i32` | `block_all_reduce_sum_i8x16_pack_i32` | `block_all_reduce_sum_i8x16_pack_i32_kernel` | INT8 | 16 | INT32 |

所有 binding 返回的输出 dtype 都由源码固定：INT8 输入返回 INT32，其余输入返回 FP32。表中的 `f16`、`bf16`、`f32` 后缀描述 kernel 内的累加路径，并不表示返回 Tensor 的 dtype。

## 执行链路与版本差异

当前 [reduce.py](reduce.py) 和 [test_for_ncu.py](test_for_ncu.py) 都加载 [reduce.cu](reduce.cu)：前者使用当前工作目录中的文件名，后者以自身路径明确定位源码。

每个 binding 在 C++ 中创建 `zeros({1})` 的输出，启动一个 block all-reduce kernel；每个 block 的线程先做 warp shuffle XOR 归约，各 warp lane 0 写入 shared memory，再由第一个 warp 归约这些 warp partial，最后线程 0 对全局标量执行一次 `atomicAdd`。

二维输入的 launcher 以每线程元素数 `E` 分支：

```text
K / E <= 1024:
    block = K / E
    grid = S

otherwise:
    block = 1024 / E
    grid = ceil(S * K / 1024)
```

第一分支中一个 block 对应一行；仅实例化了 block size `32/64/128/256/512/1024`。第二分支将输入展平，每个 block 名义上覆盖 1024 个原始元素。`x2`、`x4`、`x8pack`、`x16pack` 版本只改变单线程读取和局部相加的粒度；block 内 shared-memory 和 warp-shuffle 归约结构保持相同。

`FLOAT4`、`HALF2`、`BFLOAT2` 与 `LDST128BITS` 是**源码事实**。它们表达位级重解释与更宽的源级 load/store 意图；最终是否是某条特定宽度的全局内存 SASS 指令、局部数组是否落到 local memory，以及哪个实现更快，都需要远端编译产物、benchmark 或 NCU 证据确认。

## 正确性、接口与边界

**源码事实：**

- binding 仅检查输入 dtype；未检查 CUDA device、contiguous、对齐、shape、元素数或 kernel launch error。
- 输出 Tensor 被硬编码创建在 `CUDA:0`，因此当前 NCU 入口拒绝 `--device` 非 0；调用其它 device 的输入并不安全。
- `S`、`K` 和展平后的 `N` 都使用 `int`，超大输入有溢出风险。
- 对二维输入，`K / E` 采用整数除法。`K` 不能整除 `E` 会产生遗漏或不完整 vector；`K / E <= 1024` 但不属于六个已实例化 block size 会抛错。
- 向量版本在完整尾部检查前读取 pack：`f32x4`、`f16x2`、`bf16x2`、`f16x8pack`、`bf16x8pack`、FP8 x16 pack 与 INT8 x16 pack 都不能安全处理不完整末尾。flattened fallback 的最后一个 block 也必须完整覆盖。
- 跨 block 通过 `atomicAdd` 合并；浮点加法顺序随 block 完成次序而变。低精度版本还包含 FP16/BF16 局部累加，结果不应期待与单一确定顺序的 FP32 reference 位一致。INT8 的 INT32 累加在不溢出时应精确。

[test_for_ncu.py](test_for_ncu.py) 只接受满足上述 vector 宽度和 block-size 前提的 shape。可选 `--check` 在 warmup 和 capture 之外，以与 profiler 输入分开的全 1 Tensor 检查完整输出是否恰好为 `S * K`；该数值在当前 `4096×4096` shape 和所有现有累加路径中可精确表示，避免随机浮点输入经 block `atomicAdd` 合并时的顺序相关舍入误差。这会检查元素覆盖、pack 宽度和归约路径，但不衡量随机数据的数值误差，也不覆盖非连续输入、尾部、溢出、特殊值或不同设备。

## 性能状态

用户已回传 9 组 shape 的 benchmark stdout 与一张 `4096×4096`、全部 20 个 custom kernel 的 NCU Summary 截图。完整原始 mean latency、公式、比较边界、launch 配置与 NCU rule 记录在 [H200 benchmark 与 NCU Summary](../../docs/experiments/reduce-block-all-reduce-h200.md)；问题链与可迁移原理见 [Block All Reduce：线程粒度、分层归约与全局原子合并](../../docs/concepts/reduce.md)。

**已验证：**在 `4096×4096`，FP32 x4、FP16 x8pack-f32、BF16 x8pack-bf16、FP8 E4M3 x16pack、INT8 x16pack 相对各自 scalar custom 的 speedup 分别为 `2.530×`、`4.121×`、`4.465×`、`4.324×`、`4.071×`。这是端到端调用 mean latency；各 branch 的 output dtype、累加语义和 PyTorch reference 不完全相同，不能把它们直接解释为严格同语义 kernel-only 排名。

**已验证：**NCU Summary 的 `4096×4096` launch geometry 与源码 launcher 一致，且每个 custom kernel 显示 16 registers/thread。截图没有 Source/SASS、local-memory 或 L1TEX access-pattern 页面，故宽全局访问、spill 与具体瓶颈仍待验证。NCU replay Duration 不写入 benchmark 表。

## Nsight Compute 专用入口

`test_for_ncu.py` 支持上述表中的 implementation 名和 `all`，并提供 `--s`、`--k`（默认均为 `4096`）、`--warmup`（10）、`--profile-iters`（1）、`--device`（仅 0）、`--seed` 和 `--check`。输入构造、可选 reference、正确性检查和 warmup 都在 capture range 外；选择 `all` 时 20 个已有 kernel 在同一 profiler range 内启动，生成一个包含全部实现的报告。

当前 binding 本身在每次调用时创建并清零输出标量，外部脚本无法在调用前预分配该输出。因此 capture 中除目标 reduce kernel 外可能出现 binding 触发的 CUDA allocation/memset activity；这属于当前接口的待改进测量边界，脚本没有修改用户的 CUDA 实现来隐藏它。分析报告时应按 kernel name 选择上述 20 个 reduce entry，而不要把额外 memory activity 当作 reduce kernel 指标。

远端一次采集全部实现：

```bash
cd kernel/reduce

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-reduce-all-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    --s 4096 \
    --k 4096 \
    --check
```

脚本用自身路径定位 `reduce.cu`，并额外传入 `-lineinfo` 以关联 CUDA source、PTX 和 SASS；这不改变 kernel 语义。all-implementation 命令不要加 `--kernel-name` 或 `--launch-count`，由 `cudaProfilerStart()` / `cudaProfilerStop()` 决定完整 capture 范围。

查看 CUDA source 与 SASS：

```bash
ncu --import ncu-reduce-all-4096x4096.ncu-rep \
  --page source \
  --print-source cuda,sass
```

同一 `.ncu-rep` 可以在 Nsight Compute UI 中打开，并为每个实现查看独立 kernel entry。`--set full` 可能 replay 被捕获的 kernel；NCU Duration 不能代替普通 benchmark latency。NCU 默认 `--cache-control all`，replay pass 会清空 GPU cache，故 warmup 不保证 L2 热缓存。只有明确做应用式缓存实验、并接受多 pass 指标可能不一致时，才显式使用 `--cache-control none`。`.ncu-rep` 不提交仓库。

## 本地验证说明

本机没有 NVIDIA GPU。本次仅检查源码并创建 README 与 NCU 入口；没有在本机运行 CUDA 构建、测试、benchmark 或 profiler。远端结果回传后，再记录已验证的正确性、性能和 NCU 结论。
