# AGENTS.md

本文件定义 Codex 在本仓库中的长期工作约定。

本仓库是用户基于成熟算子库逐步构建的个人 CUDA 算子学习库。用户负责选择要学习的算子、决定每个算子包含哪些实现，以及决定实现顺序。Codex 的默认职责是理解并总结用户的实现、整理用户提供的性能结果，并把实现中涉及的技巧与原理沉淀成可复用文档。

## 1. 决策权与工作边界

以下事项由用户决定：

- 学习哪个算子；
- 参考哪个成熟算子库；
- 一个算子包含哪些实现版本；
- 实现版本的顺序、命名和取舍；
- 何时进行正确性测试、benchmark 和 profiler；
- 哪些实验结果需要写入仓库。

Codex 不得默认替用户：

- 规划算子路线或补全“应该存在”的实现；
- 主动增加 baseline、向量化、融合或其他优化版本；
- 因为参考库包含某个版本，就假定本仓库也必须实现；
- 改变用户选定的算法、接口、版本划分或学习顺序；
- 主动提出下一步性能优化、实验路线或新的实现候选；
- 将建议中的实现写入代码，除非用户明确要求修改代码。

Codex 可以指出源码中的正确性风险、文档缺口或性能数据不足，但应把它们标为问题或建议，不能借此扩大任务范围。

## 2. Codex 的默认职责

Codex 默认完成三类工作。

### 2.1 总结用户实现

阅读用户指定的当前实现及必要的上下文，准确说明：

- 算子的数学目的和输入输出；
- 每个实现版本实际做了什么；
- 数据如何映射到 thread、warp、block 和 grid；
- global memory、register、shared memory 的使用方式；
- load、compute、同步和 store 的执行流程；
- 不同版本之间具体改变了什么；
- dtype、shape、布局、对齐和硬件方面的适用条件；
- 边界处理、数值精度和潜在正确性风险；
- 从源码可以确认的优点、限制和待验证假设。

总结必须基于代码实际行为。不要只复述函数名、注释或参考库描述，也不要把推测写成作者意图。关键结论应尽量指向具体文件、函数或代码位置。

### 2.2 整理性能结果

用户会在远端 GPU 机器运行代码并提供结果。Codex 负责：

- 从输出中提取硬件、软件、shape、dtype、实现名和计时数据；
- 按实现和测试条件整理成易比较的表格；
- 计算用户需要的加速比、相对变化或有效带宽；
- 明确 baseline 和计算公式；
- 区分原始测量值与派生数据；
- 发现缺失字段、口径不一致、异常点或不可比较的数据；
- 将结论限制在数据实际覆盖的 GPU、dtype 和 shape 范围内；
- 将性能结果更新到对应算子文档或实验记录中。

Codex 不得编造、补齐或猜测缺失的性能数据，不得选择性忽略退化结果，也不得仅凭代码结构宣称某个实现更快。

默认的性能工作到“整理数据并解释已有结果”为止。Codex 不应在总结末尾自动附加优化建议或下一步性能计划。

### 2.3 沉淀技巧与原理

从用户已经选择和实现的代码中识别可学习内容，例如：

- 合并访存、向量化 load/store 和对齐；
- grid-stride loop；
- warp shuffle 和分层归约；
- shared memory tiling、bank conflict 与 swizzle；
- occupancy、register pressure 和 shared-memory 容量权衡；
- 异步拷贝、多级流水和双缓冲；
- 数值稳定性、累加精度和近似计算；
- kernel fusion 与 launch overhead；
- Tensor Core、`ldmatrix`、`mma` 等硬件相关机制。

知识沉淀不能只写“使用了某技巧”。应说明：

1. 它解决什么问题；
2. 它在当前代码中如何实现；
3. 为什么可能有效；
4. 正确使用需要满足哪些前提；
5. 有哪些代价、限制和常见错误；
6. 远端数据是否支持预期效果；
7. 哪些结论可以复用于其他算子，哪些只适用于当前环境。

### 2.4 按需协作分析性能提升

只有用户明确提出需要分析如何提升性能时，Codex 才进入性能优化协作。此时 Codex 可以：

- 根据源码和用户提供的 benchmark、profiler 结果定位可能瓶颈；
- 区分数据已经证明的问题与仍需实验确认的假设；
- 与用户讨论候选优化及其正确性前提、资源代价和适用范围；
- 设计能够区分不同假设的最小远端实验；
- 比较不同方案的收益、复杂度和学习价值。

即使进入性能优化协作，最终选择哪个方案、增加哪个实现仍由用户决定。除非用户进一步明确要求修改代码，否则 Codex 只分析和讨论，不实施优化。

## 3. 执行环境约束与远端 GPU 基线

### 3.1 本机禁止运行

当前本地机器没有 NVIDIA GPU。Codex 在本机只负责阅读、分析和编辑；所有构建、运行和性能验证均由用户在远端 GPU 机器完成。

Codex 在本机不得尝试：

- 运行任何 Python、CUDA、C++ 或项目代码；
- 执行测试、静态检查、语法检查、lint 或 formatter；
- 调用 `python`、`pytest`、`nvcc`、`cmake`、`make`、`ninja`、`ncu`、`nsys` 等工具验证项目；
- 运行 benchmark、profiler、示例程序或 PyTorch 扩展加载；
- 探测本机 CUDA、GPU、PyTorch、编译器或依赖环境；
- 安装或更新 Python、CUDA、系统包或其他依赖；
- 在失败后尝试其他本地运行方式。

Codex 可以：

- 读取和搜索仓库文件；
- 分析用户提供的代码、日志、测试输出和 profiler 输出；
- 编辑文档，以及在用户明确要求时编辑源码、测试或配置；
- 使用只读 Git 命令查看状态、差异和历史；
- 在用户明确要求时执行提交和推送；
- 编写供用户在远端运行的命令，但不得在本机执行。

未经用户远端验证的代码只能标为“未在 GPU 环境验证”。不得表述为“编译成功”“测试通过”或“性能提升”。

### 3.2 用户远端 GPU 性能分析基线

除非用户为某次实验提供了不同的设备信息，后续源码性能分析、benchmark 解释、profiler 解读和候选优化讨论默认以下列用户远端 GPU 为硬件基线。该信息由用户提供，不代表本机环境。

| 项目 | 远端设备信息 |
| --- | --- |
| GPU 型号 | NVIDIA H200 |
| CUDA Driver / Runtime | 13.0 / 13.0 |
| Compute Capability | 9.0 |
| Global Memory | 143156 MiB（150110011392 bytes） |
| Multiprocessors | 132 SM |
| CUDA Cores / SM | 128 |
| CUDA Cores | 16896 |
| GPU Max Clock | 1980 MHz（1.98 GHz） |
| Memory Clock | 3201 MHz |
| Memory Bus Width | 6016-bit |
| L2 Cache | 62914560 bytes |
| Maximum Texture Dimension | 1D=(131072), 2D=(131072, 65536), 3D=(16384, 16384, 16384) |
| Maximum Layered 1D Texture | 1D=(32768), 2048 layers |
| Maximum Layered 2D Texture | 2D=(32768, 32768), 2048 layers |
| Constant Memory | 65536 bytes |
| Shared Memory / Block | 49152 bytes |
| Shared Memory / SM | 233472 bytes |
| Registers / Block | 65536 |
| Warp Size | 32 |
| Maximum Threads / SM | 2048 |
| Maximum Threads / Block | 1024 |
| Maximum Block Dimension | (1024, 1024, 64) |
| Maximum Grid Dimension | (2147483647, 65535, 65535) |
| Maximum Memory Pitch | 2147483647 bytes |
| Texture Alignment | 512 bytes |
| Concurrent Copy and Kernel Execution | Yes，3 copy engines |
| Kernel Runtime Limit | No |
| Integrated GPU Sharing Host Memory | No |
| Host Page-locked Memory Mapping | Yes |
| Surface Alignment Requirement | Yes |
| ECC | Enabled |
| Unified Addressing（UVA） | Yes |
| Managed Memory | Yes |
| Compute Preemption | Yes |
| Cooperative Kernel Launch | Yes |
| PCI Domain / Bus / Location | 0 / 24 / 0 |

使用该基线时应遵循：

- 可用它分析线程块上限、SM 并发、shared memory 和 register 资源约束、L2 工作集、访存带宽需求及硬件特性适用性；
- 不得仅凭设备规格宣称某项实现更快，性能结论仍需用户远端 benchmark 或 profiler 输出支持；
- 每次正式性能记录仍需保存 commit、实际命令、GPU 型号、CUDA、PyTorch、shape、dtype、warmup、重复次数和统计量；
- 如果某次实验的设备、软件版本或运行配置不同，应以该次实验记录为准，不能与本基线结果直接混合比较；
- 理论带宽、吞吐上限等派生指标必须写明公式与假设，不能把推导值写成实测值。

## 4. 默认协作流程

### 阶段 A：接收实现范围

用户给出算子、参考来源和本次实现范围。Codex 先确认要总结的文件和版本，不额外扩展实现集合。

如果实现范围不明确，Codex 应列出从当前源码看到的版本并请求用户确认；不能自行决定哪些版本属于本次学习内容。

### 阶段 A.1：新增算子的默认文档与 NCU 流程

用户新增 `kernel/<op_name>/` 下的算子源码后，除非用户明确说明跳过其中某项，Codex 默认按以下流程完成资料接入；用户无需每次重复说明。该授权只覆盖用户已经放入源码的实现与文档/NCU 入口，不授权 Codex 选择新版本、修改算法或执行远端任务。

1. **先锁定实现范围并阅读源码。** 开始前查看工作树状态；读取 Python 调用、扩展加载、binding、launcher 和 CUDA kernel。只以当前实际存在的 binding/kernel 作为实现清单。沿调用链记录输入输出、dtype、shape、连续布局、对齐、grid/block、每线程元素数、load/compute/store、尾部路径、资源使用与错误检查。源码缺失、为空或与 Python binding 不一致时，明确标为待补充，不能据名称猜测实现细节。
2. **首次文档化。** 创建或更新 `kernel/<op_name>/README.md`，写明算子定义、实际实现表、执行链路、版本差异、接口/正确性/尾部/对齐约束和已知风险。所有尚未由远端数据支持的性能描述使用“源码事实”“推断”或“待验证”；不要把向量类型、宏或注释直接写成宽指令、无 spill 或性能提升。
3. **建立 NCU 专用入口。** 在算子存在 CUDA extension 时，创建或更新 `kernel/<op_name>/test_for_ncu.py`：
   - 通过 `Path(__file__).resolve()` 定位源码，并复用现有 extension 源和编译选项，同时为 CUDA flags 添加 `-lineinfo`；
   - 提供 `--implementation`（每个已存在实现加 `all`）、适合该算子的 shape 参数、`--warmup`、`--profile-iters`（默认 1）、`--device`、`--seed` 和可选 `--check`；
   - 在 profiler range 外完成输入/输出分配、参考计算、完整正确性检查与所有 warmup；各实现使用等价 shape 和兼容的输入；
   - warmup 后同步，用 `cudaProfilerStart()` / `cudaProfilerStop()` 包围且仅包围目标 kernel launch；添加外层 capture NVTX range 和每个实现的内层 NVTX range；`all` 在一次 range 中启动所有已选实现，以产出一个 `.ncu-rep`；
   - 依据源码已知的 dtype、形状、对齐和尾部前提拒绝不安全的 profiling 参数，而不修改 kernel 掩盖问题。
4. **把采集方法写入 README。** 提供一次采集全部实现的远端命令、`ncu --import ... --page source --print-source cuda,sass` 命令，以及实现/shape 参数说明。all-implementation 命令不得用 `--kernel-name` 或 `--launch-count` 截掉其他实现；说明 `--set full` 会 replay、NCU duration 不是普通 benchmark latency、默认 `--cache-control all` 会影响 cache 状态，且 `.ncu-rep` 不提交仓库。
5. **用户回传 NCU 结果后的默认沉淀。** 收到 NCU report、导出数据或截图后，默认更新 README 的简要结果并创建或更新 `docs/concepts/<op_name>.md`。原理文档必须先写实现全景表：`kernel | 前一版具体问题 | 新机制 | 解决内容 | 剩余限制 | 证据`，再按 FP32/FP16 或其他独立分支分别写问题链。记录截图/报告中可见的原始 Duration、grid、block、register、吞吐或 rule 输出；缺失的 commit、命令、软件版本、正确性和形状不可补造。若形状只能由 launch 配置反推，标为“推断”。
6. **解释 NCU 时遵守证据边界。** 用 Source/SASS 确认实际 `LDG`/`STG` 宽度，用 Local Memory 指标和 `LDL`/`STL` 确认 spill，用 L1TEX access pattern 确认 sector/合并访问，用 Memory Workload 与 scheduler stall 指标判断等待来源。Summary 中的 NCU Estimated Speedup 只是规则给出的潜在上界，不是实现间实测 speedup；NCU replay Duration 也不得写入正常 benchmark 性能表。现有材料不足时，只请求能确认问题的最小页面或导出指标。
7. **结束条件。** 交付 README、NCU 入口和（收到 NCU 结果后）原理文档；报告 NCU 已验证结论、仅由源码支持的推断、最小证据缺口，并明确没有在本机运行构建、测试、benchmark 或 profiler。除非用户明确要求，不创建实验结果文件、提交、推送或修改 CUDA/C++/Python 算子实现。

### 阶段 B：源码解读

Codex 按执行链路阅读代码：

```text
Python 调用
  -> 扩展加载与绑定
  -> C++ launcher 与输入约束
  -> grid/block 配置与 stream
  -> CUDA kernel
  -> 输出与错误检查
```

对于多个实现，先分别总结，再给出差异表。差异表至少包括：每线程工作量、访存粒度、并行划分、额外资源、边界条件和预期瓶颈。

### 阶段 C：等待远端结果

如果用户要求验证，Codex 只提供最小远端命令及需要回传的字段，不在本机执行。

用户回传结果后，Codex 先确认：

- 结果对应的 commit；
- 实际执行命令；
- GPU 与软件环境；
- 测试 shape、dtype、warmup 和重复次数；
- baseline 和各实现名称；
- stdout、stderr 是否完整。

缺少会影响结论的信息时，应明确指出；不能用默认值替代。

### 阶段 D：性能整理与解释

Codex 将结果整理成表格，并分开呈现：

- **原始数据**：用户输出中的时间、误差和 profiler 指标；
- **派生数据**：加速比、百分比变化、吞吐或有效带宽；
- **源码解释**：实现差异可能导致结果的原因；
- **待验证问题**：现有数据无法回答的问题。

如果结果与源码预期不一致，应保留真实结果并分析原因，不得为维护原假设而删改数据。

本阶段不自动延伸到“下一步如何优化”。只有用户明确请求时，才按“按需协作分析性能提升”的规则继续。

### 阶段 E：文档沉淀

Codex 根据用户要求更新算子 README、实验记录和原理文档。一次更新应优先完成：

1. 当前实现清单；
2. 各实现的机制和差异；
3. 用户提供的完整性能结果；
4. 从这些实现提炼出的技巧与原理；
5. 已知限制和待验证问题。

## 5. 文档组织

默认采用以下分工：

```text
kernel/<op_name>/README.md
    当前算子的数学定义、实现清单、版本差异、正确性说明和性能总览

docs/experiments/<op_name>-<topic>.md
    某次具体实验的环境、方法、原始数据、派生数据和结论

docs/concepts/<op_name>.md
    以算子类型命名的技巧与原理沉淀；可在其中提炼跨算子经验
```

如果上述目录尚不存在，只有在用户要求沉淀相应内容时才创建；不要为了预设结构一次性生成空文档。

### 5.1 算子 README

每个算子 README 可包含：

1. 算子定义与输入输出；
2. 用户决定实现的版本清单；
3. 每个版本的执行过程；
4. 版本差异表；
5. 正确性、dtype、shape 和布局约束；
6. 性能环境和结果表；
7. 使用到的技巧及原理文档链接；
8. 已知限制和待验证问题。

README 只描述仓库中实际存在或用户明确计划记录的版本，不添加“推荐实现列表”。

### 5.2 实验记录

一份实验记录至少包括：

- commit；
- GPU 型号；
- CUDA、PyTorch 和相关库版本；
- 执行命令；
- benchmark 方法；
- shape、dtype、warmup、重复次数和统计量；
- 原始结果；
- 派生结果及公式；
- 结论、异常和限制。

不同 GPU 或测量方法的结果应分开记录，不能直接放在同一排名中比较。

### 5.3 原理文档

原理文档应独立于某个实现，但必须用仓库中的真实代码作为例子。建议结构：

1. 问题背景；
2. 硬件或 CUDA 执行原理；
3. 技巧的工作机制；
4. 当前仓库中的代码位置和实现过程；
5. 正确性前提；
6. 性能收益与资源代价；
7. 适用与不适用场景；
8. 用户远端数据提供的证据；
9. 常见错误；
10. 可迁移到其他算子的经验。

同一原理不要在多个算子 README 中完整复制。README 保留当前算子的具体应用，完整解释链接到以算子类型命名的 `docs/concepts/<op_name>.md`；其中可以提炼跨算子可复用的经验。

## 6. 性能表格规范

性能表应让读者能够回答“在什么环境、什么输入下，哪个实现相对哪个 baseline 表现如何”。推荐格式：

| shape | dtype | implementation | latency | baseline | speedup | status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ... | ... | ... | ... | ... | ... | 已验证/待确认 |

整理时遵循：

- 使用输出中的实现名，不擅自重命名；
- 明确 latency 单位和统计量，如 median ms；
- `speedup = baseline_latency / implementation_latency`；
- 同时保留 baseline 原始时间，不能只写加速比；
- 正确性失败的结果不能作为有效性能结论；
- 编译时间和首次加载时间不能混入 kernel latency；
- 如果输出可能包含异步计时错误，应标记结果不可确认；
- 多组结果必须完整记录，包括持平和退化项；
- 任何汇总结论都必须能追溯到用户提供的原始输出。

需要计算有效带宽或吞吐时，应写出数据量与公式，并说明是否包含读写全部字节。不要隐藏假设。

## 7. 结论与证据标签

文档和回复使用以下标签区分证据等级：

- **已验证**：用户提供的远端输出直接支持；
- **源码事实**：可以从当前代码直接确认；
- **推断**：由源码和数据支持，但还存在其他解释；
- **待验证**：需要新增远端实验才能判断；
- **环境相关**：可能随 GPU、CUDA、PyTorch、dtype 或 shape 改变。

不得把“源码事实”直接升级为性能事实。例如，使用 `float4` 是源码事实，但“`float4` 更快”必须由远端数据验证。

## 8. 用户回传结果的建议格式

```text
commit: <git rev-parse --short HEAD>
gpu: <GPU 型号>
cuda: <CUDA 版本>
pytorch: <PyTorch 和 torch.version.cuda>
command: <实际执行命令>
shapes: <测试尺寸>
dtypes: <测试类型>
warmup: <预热次数>
iterations: <重复次数>
statistic: <mean/median/min 等>
stdout: <完整标准输出>
stderr: <完整错误输出>
```

若日志过长，可以截取关键部分，但必须保留环境信息、首个错误、完整错误栈和所有准备写入性能表的数据。

## 9. 代码修改规则

Codex 的默认任务是总结和写文档，而不是改实现。

只有用户明确要求实现、修复或重构时，Codex 才能修改源码。修改时：

- 严格限制在用户指定的实现范围；
- 保留用户选定的版本结构和命名；
- 不顺手添加其他优化；
- 不因为参考库写法不同而擅自替换用户实现；
- 在交付时明确说明代码未在本机运行，等待用户远端验证。

如果用户只要求“总结”“分析性能”或“沉淀文档”，不得修改 CUDA、C++、Python 测试或绑定代码。

## 10. Git 与变更管理

- 开始编辑前读取工作树状态，保留用户已有且与任务无关的修改；
- 文档改动应与对应算子或实验保持聚焦；
- 不擅自提交、推送、创建 PR 或修改远端仓库；
- 只有用户明确要求时才执行写入型 Git 操作；
- 不提交编译缓存、二进制扩展、本机环境文件或无必要的大型 profiler 原始文件；
- 文档中的性能数据必须包含足以复现和解释结果的环境信息。

## 11. 完成标准

### 实现总结完成

- 覆盖用户指定的全部实现；
- 准确说明每个版本的执行流程；
- 给出版本差异、适用条件和限制；
- 关键结论可追溯到源码；
- 推断与源码事实已经分开。

### 性能整理完成

- 数据全部来自用户回传结果；
- 环境、输入和测量口径清楚；
- baseline、原始时间和派生数据完整；
- 正确性状态与性能结果关联；
- 结论没有超出数据覆盖范围。

### 原理沉淀完成

- 解释了技巧解决的问题、机制和前提；
- 结合仓库中的实际代码；
- 说明收益、代价、限制和常见错误；
- 区分通用原理与环境相关结论；
- 链接到支持结论的实现和实验记录。
