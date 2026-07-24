# Matrix Transpose

## 算子定义

对连续 FP32 输入 `x[M, N]` 生成连续 FP32 输出 `y[N, M]`：

```text
y[j, i] = x[i, j]
```

[mat_transpose.py](mat_transpose.py) 加载 [mat_transpose.cu](mat_transpose.cu) 与 [mat_transpose_cute.cu](mat_transpose_cute.cu)，并将 caller 预分配的 `(N, M)` 输出传入 custom binding。CuTe 实现还依赖 CUTLASS 的 `include/cute/` 头文件。

## 当前测试实现清单

| implementation | Python binding | kernel | 机制 |
| --- | --- | --- | --- |
| `f32_col2row` / `f32_row2col` | `mat_transpose_f32_*` | `mat_transpose_f32_*_kernel` | 1D 线性索引，256-thread block |
| `f32_col2row2d` / `f32_row2col2d` | `mat_transpose_f32_*2d` | `mat_transpose_f32_*2d_kernel` | 16×16 2D block |
| `f32_diagonal2d` | `mat_transpose_f32_diagonal2d` | `mat_transpose_f32_diagonal2d_kernel` | 方阵 diagonal block 重排 |
| `f32x4_col2row` / `f32x4_row2col` | `mat_transpose_f32x4_*` | `mat_transpose_f32x4_*_kernel` | 1D 每线程 4 个 FP32 |
| `f32x4_col2row2d` / `f32x4_row2col2d` | `mat_transpose_f32x4_*2d` | `mat_transpose_f32x4_*2d_kernel` | 2D 每线程 4 个 FP32 |
| `f32x4_shared_col2row2d` / `f32x4_shared_row2col2d` | `mat_transpose_f32x4_shared_*2d` | `mat_transpose_f32x4_shared_*2d_kernel` | 16×16 tile 经过 shared memory |
| `f32x4_shared_bcf_col2row2d` / `f32x4_shared_bcf_row2col2d` | `mat_transpose_f32x4_shared_bcf_*2d` | `mat_transpose_f32x4_shared_bcf_*2d_kernel` | shared tile 增加 1 个 padding 列 |
| `f32x4_shared_bcf_merge_write_row2col2d` | 同名 binding | 同名 kernel | padded shared tile，合并的 `float4` 输出 |

当前学习、正确性检查、benchmark 与 NCU 对比范围仅为上表的 **14 个手写 CUDA 实现**。

## 源码中存在但当前不纳入测试范围的 CuTe 实现

| implementation | Python binding | kernel | 机制 |
| --- | --- | --- | --- |
| `cute_col2row_reg` / `cute_row2col_reg` | `mat_transpose_cute_*_reg` | `mat_transpose_cute_reg_kernel` 的 layout 实例 | CuTe global-memory layout/copy |
| `cute_col_smem` / `cute_row_smem` | `mat_transpose_cute_*_smem` | `mat_transpose_cute_smem_kernel` 的 layout 实例 | CuTe shared-memory tile |
| `cute_col_smem_swizzled` / `cute_row_smem_swizzled` | `mat_transpose_cute_*_smem_swizzled` | 同上 | CuTe `Swizzle` shared-memory layout |
| `cute_row_cvectorized` / `cute_row_rvectorized` | `mat_transpose_cute_row_*vectorized` | `mat_transpose_cute_smem_vectorized_kernel` 的实例 | CuTe auto-vectorizing copy |
| `cute_row_cvectorized_swizzled` / `cute_row_rvectorized_swizzled` | `mat_transpose_cute_row_*vectorized_swizzled` | 同上 | vectorized copy 加 shared swizzle |
| `cute_row_rvectorized_swizzled_optimized` | 同名 binding | `mat_transpose_cute_smem_vectorized_optimized_kernel` | register-tile transpose 后写入 swizzled shared memory |

这些 11 个 CuTe binding 仍在源码和 Python extension source list 中，因此构建当前 extension 仍需要 CUTLASS；但不作为本算子的当前测试用例，也不会写入后续 benchmark、NCU 对比或性能结论。CuTe 的 C++ kernel 名是模板名；最终 report 的 demangled entry 还会携带 layout 模板参数，不能仅凭表中的基名断言不同 binding 是否生成同一 SASS。

## 执行与约束

手写 1D launcher 使用宏名为 `WARP_SIZE` 的 256 作为 block size；这里它代表 block threads，不是 CUDA 硬件 warp size。手写 2D launcher 使用 16×16 block。当前测试范围内的 x4 binding 依赖连续、16-byte 对齐的 `float*`，并要求 `M`、`N` 都能被 4 整除；`f32_diagonal2d` 只适用于方阵。当前 binding 只检查 dtype，未检查 CUDA device、contiguous、输入输出 shape/容量、对齐或同一设备；手写 CUDA binding 也不做 launch error check。

当前测试范围中的 `float4`、`LDST128BITS` 与 shared-memory padding 都是**源码事实**。它们是否生成特定宽度的 LDG/STG、是否避免 bank conflict、是否 spill，及其性能影响均需远端 benchmark/NCU 证据。

## 正确性与性能状态

当前没有用户回传的本算子远端 benchmark 或 NCU 结果，故没有已验证的性能结论。`mat_transpose.py` 的每个 custom 调用使用预分配输出；PyTorch baseline 使用 `out=y`，`torch.compile` baseline 也使用预分配输出。一次 benchmark 的 `validate` 仅比较最后一次输出与 `x.T`，不能替代不同 shape、尾部和对齐条件的完整测试。

## Nsight Compute 专用入口

[test_for_ncu.py](test_for_ncu.py) 只列出上表的 14 个手写 CUDA implementation 及 `all`；CuTe binding 不能作为 `--implementation` 参数。shape 参数为 `--m`、`--n`（默认 `4096`），另有 `--warmup`、`--profile-iters`、`--device`、`--seed`、`--check` 与 `--cutlass-repo`。它会在 capture 外分配输入/输出、运行完整 `x.transpose(0, 1)` 检查与 warmup。

### 远端 CUTLASS 初始化

CUTLASS 已作为仓库的 `third-party/cutlass` Git submodule 固定在当前记录的 commit。新 clone 仓库时：

```bash
git clone --recurse-submodules <repo-url> cuda-kernel
cd cuda-kernel
```

已有远端工作树在拉取包含 submodule 的提交后执行：

```bash
git submodule sync --recursive
git submodule update --init --recursive --depth 1
test -f third-party/cutlass/include/cute/tensor.hpp
```

默认情况下 [mat_transpose.py](mat_transpose.py) 与 NCU 入口会使用这个 `third-party/cutlass` 路径。若需要临时使用其它 CUTLASS checkout，才设置：

```bash
export CUTLASS_REPO_PATH=/path/to/cutlass
```

`--implementation all` 会在同一个 profiler range 中依次启动全部 14 个手写 CUDA kernel，不会 capture CuTe implementation。远端一次采集当前范围：

```bash
cd kernel/mat_transpose

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-mat-transpose-all-4096x4096 \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    --m 4096 \
    --n 4096 \
    --check
```

不要添加 `--kernel-name` 或 `--launch-count`；脚本的 `cudaProfilerStart()` / `cudaProfilerStop()` 定义完整 capture 范围。`-lineinfo` 只提供 CUDA source、PTX 与 SASS 的行关联，不改变 kernel 语义。

查看 CUDA source 与 SASS：

```bash
ncu --import ncu-mat-transpose-all-4096x4096.ncu-rep \
  --page source \
  --print-source cuda,sass
```

`--set full` 可 replay 每个捕获 kernel，因此 NCU Duration 不是普通 benchmark latency。NCU 默认 `--cache-control all`，replay pass 会清空 GPU cache；仅在明确进行应用式缓存实验且接受多 pass 指标可能不一致时，才使用 `--cache-control none`。`.ncu-rep` 不提交仓库。

## 本地验证说明

本机没有 NVIDIA GPU。本次只读取源码并创建 README 与 NCU 入口；没有在本机运行 CUDA 构建、测试、benchmark 或 profiler。
