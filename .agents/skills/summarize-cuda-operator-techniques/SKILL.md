---
name: summarize-cuda-operator-techniques
description: Analyze and document the user-selected CUDA implementations of one operator as an evidence-backed problem-to-solution chain. Use when the user asks to summarize an operator's techniques or principles, explain what problem each kernel has and which later kernel addresses it, interpret CUDA source together with benchmark or Nsight Compute results, or rewrite an operator README/concept/experiment document around that narrative.
---

# Summarize CUDA Operator Techniques

Analyze only the operator variants selected by the user. Follow the repository-root `AGENTS.md`; in particular, do not add implementation variants, alter CUDA code, run local CUDA/Python tools, or turn analysis into an optimization plan unless the user explicitly requests it.

## Establish the evidence boundary first

1. Read the binding, launcher, CUDA kernels, and relevant common headers. Trace the actual mapping from input to grid/block/thread/warp, loads, computation, stores, tail path, and resource use.
2. Inventory supplied evidence: benchmark logs, NCU report/screenshots/exports, hardware and software environment, shape, dtype, launch geometry, and correctness status.
3. Prefer NCU evidence whenever it exists. Tie each profiler conclusion to the selected kernel, input, and metric; do not generalize a metric to other shapes or kernels.
4. When NCU evidence is absent or insufficient, analyze from source and CUDA/hardware principles, label the conclusion **推断** or **待验证**, and state exactly what artifact would confirm or falsify it.
5. Never convert source intent into a profiler fact. For example, `float4` in source is not proof of a 128-bit load until source/SASS evidence confirms it.

Use these evidence labels consistently:

- **源码事实**: directly visible in source or generated SASS supplied by the user.
- **已验证**: directly supported by a user-provided benchmark or NCU metric.
- **推断**: plausible interpretation supported by source and/or partial data, with alternatives remaining.
- **待验证**: a necessary conclusion for which the current evidence is insufficient.
- **环境相关**: likely to vary with GPU, CUDA, compiler, shape, dtype, cache state, or launch configuration.

## Build the narrative around problem chains

Do not organize the main explanation as a disconnected list of CUDA concepts. First make one overview table:

| kernel | predecessor's concrete problem | mechanism introduced here | what it resolves | remaining limitation | evidence |
| --- | --- | --- | --- | --- | --- |

Then explain each chain in this order:

1. State the baseline data mapping and the precise problem. Do not call a scalar contiguous warp access uncoalesced without evidence.
2. Identify the next kernel that addresses that problem.
3. Show the relevant source fragment and thread/warp address mapping.
4. Explain why the mechanism can help at the hardware level.
5. State what it does not change and which new limitation it introduces or exposes.
6. Attach benchmark/NCU evidence, or explicitly say the claim remains theoretical.

For multiple independent dtype branches, keep their chains separate until a comparison is justified by equal conditions.

## Use NCU as the primary diagnosis when available

Read the report directly when the environment permits. Otherwise analyze user-provided screenshots, exported metrics, or `ncu --import` output. Never run NCU locally in this repository.

Map common questions to the minimum useful NCU evidence:

| Question | Evidence to use or request |
| --- | --- |
| Is a source vector access emitted as a wide global instruction? | Source-to-SASS correlation showing `LDG`/`STG` width and the corresponding source line. |
| Are global accesses wasting sectors or not coalescing? | Summary rule plus L1TEX global load/store access-pattern metrics, sector utilization, and source counters if available. |
| Is local storage spilling? | Local-memory spill metrics and, when possible, SASS `LDL`/`STL` evidence. |
| Is the kernel waiting for memory data? | Scheduler/stall metrics such as Long Scoreboard together with Memory Workload Analysis. Attribute the wait to the dependency chain, not automatically to the source line where sampling lands. |
| Is throughput limited by memory capacity or memory instruction issue rate? | Memory Throughput, Max Bandwidth, Mem Busy, Mem Pipes Busy, cache hit rates, and read/write DRAM metrics. |
| Could launch geometry or resources matter? | Grid/block size, registers/thread, theoretical and achieved occupancy, active warps, and workload imbalance indicators. |

Interpret NCU metrics together. For example, a low sector utilization result can support a narrow-access diagnosis, but it does not by itself prove that all observed latency comes from that cause. A stall attributed to an arithmetic source line can be the first consumer waiting for an earlier global load.

If a report exists but does not contain the needed section, request only the smallest additional artifact. Use a concrete request such as:

```text
要确认 128-bit pack 是否真的落成宽指令，请提供该 kernel 的 NCU Source 页面中对应 CUDA 行和 SASS 行（包含 LDG/STG）。
```

or:

```text
要判断 f16x8 是否因 sector 浪费而退化，请提供同一 shape 下该 kernel 的 L1TEX Global Load/Store Access Pattern 与 Uncoalesced Global Accesses 提示。
```

If no NCU report is available, identify the exact theoretical mapping, label it **推断**, and point to the dedicated `profile-cuda-with-ncu` skill only when the user asks to capture a report or needs instructions.

## Explain techniques only after their problem is established

For every technique actually present in the user-selected source, document:

1. the concrete problem it addresses in this operator;
2. the exact code location and execution mechanism;
3. the hardware reason it may work;
4. correctness and applicability preconditions: dtype, layout, alignment, shape, tail coverage, and launch coverage;
5. costs or remaining bottlenecks: register pressure, local-memory risk, occupancy, cache behavior, synchronization, or instruction granularity as applicable;
6. the evidence level and what current remote data supports;
7. what can transfer to other operators and what is specific to this implementation or environment.

Keep related mechanisms separate: coalescing versus per-thread vector width, wide memory access versus packed arithmetic, PTX `.local` versus actual local-memory traffic, and profiler duration versus normal benchmark latency.

## Preserve measurement integrity

- Preserve all user results, including regressions.
- Record baseline, raw latency, statistic, correctness scope, shapes, dtypes, warmup, iterations, GPU, CUDA, PyTorch, command, and commit when supplied.
- Compute derived metrics with visible formulas and label cache/measurement assumptions.
- Do not compare NCU replay duration with normal benchmark latency as if they were interchangeable.
- Do not claim a performance cause solely from hardware specifications or a single timing number.
- Separate kernel-internal changes from changed block/grid geometry, cache state, or measurement method.

## Write the documentation

Use the repository layout selected by the task:

- `kernel/<op>/README.md`: operator-specific execution chain, implementation table, correctness constraints, and a concise link to the deeper analysis.
- `docs/experiments/<op>-<topic>.md`: experimental environment, raw and derived results, profiler evidence, and limits.
- `docs/concepts/<op_name>.md`: the full problem-to-solution narrative, named after the operator type; extract reusable experience within that document.

Begin the concept document with the operator's data-movement or computation context, followed by the implementation overview table and problem chains. End with common preconditions, evidence gaps, and a reusable analysis sequence; do not append unsolicited optimization proposals.

## Finish

Report the document changed, the core problem chains captured, the NCU-backed conclusions, the theory-only conclusions, and the smallest missing artifacts required for any open question. State that no local CUDA build, test, benchmark, or profiler was run.
