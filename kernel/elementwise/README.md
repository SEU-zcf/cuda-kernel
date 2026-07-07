# Elementwise

## 算子定义

本目录用于记录用户选定的 elementwise add 实现。具体输入输出约束、shape、布局、边界处理和计算公式将在实现代码提供后补充。

## 实现清单

> 此处的清单表示用户选定的实现范围，不表示已经实现或验证。

### CUDA kernels

- [ ]  `elementwise_add_f32_kernel`（待实现）
- [ ]  `elementwise_add_f32x4_kernel`（float4 向量化版本，待实现）
- [ ]  `elementwise_add_f16_kernel`（fp16 版本，待实现）
- [ ]  `elementwise_add_f16x2_kernel`（fp16 向量化版本，待实现）
- [ ]  `elementwise_add_f16x8_kernel`（fp16 向量化版本，待实现）
- [ ]  `elementwise_add_f16x8_pack_kernel`（fp16 向量化版本，pack，待实现）

### 集成

- [ ]  PyTorch bindings（待实现）

## 版本状态


| implementation                      | dtype | 用户指定的技巧或版本说明 | 实现状态 | 正确性 | 性能   |
| ----------------------------------- | ----- | ------------------------ | -------- | ------ | ------ |
| `elementwise_add_f32_kernel`        | f32   | 未说明                   | 待实现   | 待验证 | 待测试 |
| `elementwise_add_f32x4_kernel`      | f32   | float4 向量化            | 待实现   | 待验证 | 待测试 |
| `elementwise_add_f16_kernel`        | fp16  | fp16 版本                | 待实现   | 待验证 | 待测试 |
| `elementwise_add_f16x2_kernel`      | fp16  | fp16 向量化              | 待实现   | 待验证 | 待测试 |
| `elementwise_add_f16x8_kernel`      | fp16  | fp16 向量化              | 待实现   | 待验证 | 待测试 |
| `elementwise_add_f16x8_pack_kernel` | fp16  | fp16 向量化、pack        | 待实现   | 待验证 | 待测试 |

## 实现说明与版本差异

待实现代码提供后，按实际源码补充每个版本的执行流程、thread/block/grid 映射、访存粒度、额外资源、边界条件和版本差异。当前不推断对齐方式、线程映射或性能效果。

## 正确性验证

所有实现均为待验证。实现完成后，根据用户选定的测试范围记录以下信息：


| shape  | dtype  | implementation | reference |  error | status |
| ------ | ------ | -------------- | --------- | -----: | ------ |
| 待补充 | 待补充 | 待补充         | 待补充    | 待补充 | 待验证 |

正确性测试命令、容差和完整输出将在用户提供远端 GPU 验证结果后补充。

## Benchmark

所有实现均为待测试。benchmark 的 shape、dtype、warmup、重复次数、统计量和 baseline 由用户确定后记录。


| shape  | dtype  | implementation | latency | baseline | speedup | status |
| ------ | ------ | -------------- | ------: | -------: | ------: | ------ |
| 待补充 | 待补充 | 待补充         |  待补充 |   待补充 |  待补充 | 待测试 |

其中派生数据按 `speedup = baseline_latency / implementation_latency` 计算，并同时保留原始 latency 与单位。

## 性能结果

暂无远端性能数据。后续只记录用户提供的完整结果，并注明 commit、GPU、CUDA、PyTorch、执行命令、shape、dtype、warmup、重复次数和统计量。

## 技巧与原理

- `float4` 向量化：等待实现代码后分析实际使用方式、前提和限制。
- fp16 向量化：等待实现代码后分析 `f16x2`、`f16x8` 的实际使用方式、前提和限制。
- pack：等待实现代码后分析 `elementwise_add_f16x8_pack_kernel` 中的实际机制、前提和限制。

## 已知限制与待确认项

- 算子的具体数学定义、输入输出数量和广播语义待实现代码确认。
- 支持的 shape、布局、对齐条件和边界处理待实现代码确认。
- PyTorch bindings 的接口和输入约束待实现后确认。
- 正确性、数值精度和性能均待远端 GPU 验证。

## 本地验证说明

本仓库本地环境没有 NVIDIA GPU。本文档涉及的构建、正确性测试和 benchmark 命令均应在远端 GPU 机器执行；本次初始化未在本地运行任何命令、代码、测试、构建或 benchmark。
