---
name: init-cuda-operator
description: Initialize one CUDA operator category in this repository from an implementation list supplied by the user. Use when the user asks to initialize, scaffold, or create a kernel/<operator>/ directory and README before implementation, including planned implementation status, correctness validation, benchmark, performance-result, and technique-documentation sections. Do not choose implementations, generate operator code, or run commands.
---

# Initialize CUDA Operator

Create only the operator directory and its initial README. Follow the repository-root `AGENTS.md` throughout.

## Parse the request

1. Take the implementation list as the complete user-selected scope.
2. Use an explicit operator directory name when provided. Otherwise infer it only when all implementation names make the name unambiguous; ask one short question if ambiguous.
3. Treat `[X]` in a pre-implementation list as “selected for this operator”, not “implemented” or “verified”, unless the user explicitly says otherwise.
4. Preserve implementation names exactly. Preserve user descriptions while normalizing only obvious formatting.
5. Separate binding or integration entries such as `PyTorch bindings` from CUDA kernel variants.
6. Do not add variants found in a reference library but absent from the user list.

## Protect existing work

Inspect `kernel/<operator>/` before editing.

- If the directory does not exist, create it with `README.md` only.
- If an empty directory exists, add `README.md`.
- If `README.md` or implementation files already exist, do not overwrite or restructure them. Report what exists and ask whether to merge the initialization framework.
- Do not create `.cu`, `.cpp`, `.py`, test, benchmark, or profiler files unless the user separately requests them.

## Build the README

Use [operator-readme-template.md](assets/operator-readme-template.md) as the required structure and customize it to the supplied list.

When rendering the template:

1. Replace every placeholder; do not leave `{{...}}` tokens.
2. Mark every selected kernel as `待实现`, correctness as `待验证`, and performance as `待测试`.
3. Put binding entries in the integration checklist and mark them `待实现`.
4. Describe planned variants only with facts stated by the user. For example, a user-provided “float4 向量化版本” may be labeled `float4 向量化`; do not invent alignment handling, thread mapping, or expected speedup before code exists.
5. Build a version table with one row per implementation and columns for dtype, user-stated technique, implementation status, correctness, and performance.
6. Build correctness and benchmark frameworks without fabricating cases the user did not select. Generic placeholders for shape, dtype, environment, latency, baseline, and speedup are allowed.
7. Do not add performance numbers, completion claims, inferred bottlenecks, or optimization recommendations.
8. Under “技巧与原理”, list only techniques explicitly named by the user. Mark each as waiting for implementation analysis; leave the section empty with a pending note if none were named.
9. State that all commands are for the remote GPU machine and have not been run locally.

## Finish

Report:

- the created directory and README;
- the exact selected implementations recorded;
- ambiguities or missing information retained as pending;
- that no code, tests, builds, or benchmarks were run;
- that implementation details and performance tables will be updated only after the user supplies code and remote results.

Do not commit or push unless the user explicitly asks.
