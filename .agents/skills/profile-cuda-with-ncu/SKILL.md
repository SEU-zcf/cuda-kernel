---
name: profile-cuda-with-ncu
description: Create or update a CUDA operator's dedicated Nsight Compute test entry and README instructions so one configurable shape can capture all user-selected CUDA implementations into one .ncu-rep report with CUDA source-to-SASS correlation. Use when the user asks to add, scaffold, standardize, or revise NCU profiling for an operator in this repository, including requests for test_for_ncu.py, one-report multi-kernel capture, configurable shapes, -lineinfo, or CUDA/SASS inspection commands.
---

# Profile CUDA With NCU

Create or update one operator-specific NCU test and its usage documentation. Follow the repository-root `AGENTS.md` throughout.

## Inspect the operator

1. Read `kernel/<operator>/` and the necessary common headers.
2. Identify only implementations already selected by the user and present in the operator source.
3. Record each implementation's Python binding name, CUDA kernel name, dtype, input/output signature, and shape requirements.
4. Reuse the operator's existing extension sources and compile flags. Add `-lineinfo` to CUDA flags for CUDA source, PTX, and SASS correlation.
5. Preserve unrelated working-tree changes.

Do not invent implementations, change CUDA algorithms, or modify launch geometry as part of profiling setup.

## Build the dedicated test

Create or update `kernel/<operator>/test_for_ncu.py` with these properties:

- Load sources through paths derived from `Path(__file__).resolve()`, not the caller's current directory.
- Expose `--implementation` with one choice per selected implementation plus `all`.
- Expose configurable shape arguments appropriate for the operator. Default to the user's profiling shape when supplied; otherwise use the operator's documented benchmark shape.
- Expose `--warmup`, `--profile-iters`, `--device`, and `--seed` where applicable.
- Optionally expose `--check`; run complete correctness comparison before warmup and outside the profiler range.
- Allocate all inputs and outputs before profiling. Share compatible inputs across implementations when that preserves identical conditions.
- Run warmup for every selected implementation, then synchronize before profiling.
- Call `torch.cuda.cudart().cudaProfilerStart()` immediately before the capture range and `cudaProfilerStop()` in a `finally` block after synchronization.
- Put only selected operator kernel launches inside the profiler range. Do not create tensors, compute references, print tensors, or launch unrelated PyTorch operations inside it.
- When `--implementation all` is selected, launch every selected implementation inside the same profiler range so one NCU invocation produces one report containing all kernels.
- Add an outer NVTX range for the capture and a nested range per implementation.
- Default `--profile-iters` to 1. Multiple iterations must be explicit.
- Print implementation names, CUDA kernel names, shape, warmup, profile iterations, and device before capture.

If implementations require different dtypes or signatures, construct separate compatible workloads before the profiler range while keeping their requested shape equivalent.

## Provide the remote command

Document a command equivalent to:

```bash
cd kernel/<operator>

ncu \
  --profile-from-start off \
  --set full \
  --export ncu-<operator>-all-<shape> \
  --force-overwrite \
  python test_for_ncu.py \
    --implementation all \
    <shape arguments>
```

Do not add `--kernel-name` or `--launch-count` to the all-implementation command. The script's profiler start/stop range defines the captured launches.

Also document source/SASS inspection:

```bash
ncu --import <report>.ncu-rep \
  --page source \
  --print-source cuda,sass
```

Mention that the report can be opened in Nsight Compute UI and contains a separate kernel entry for each implementation.

## Document profiling semantics

Update the operator README with:

- supported implementation choices and shape arguments;
- the one-report all-implementation command;
- the source/SASS import command;
- the fact that `--set full` can replay each captured kernel;
- the fact that NCU duration is not a replacement for the normal benchmark latency;
- the default `--cache-control all` behavior: replay passes flush GPU caches, so script warmup does not guarantee an L2-hot profile;
- `--cache-control none` only as an explicit application-like cache experiment, with the warning that multi-pass metrics may become inconsistent.

## Protect measurement integrity

- Keep all implementations on the same requested shape and equivalent input conditions.
- Never place correctness kernels or allocation inside the capture range.
- Do not infer that `-lineinfo` changes kernel semantics; it supplies line correlation metadata.
- Do not claim a source instruction became a specific SASS instruction until the remote report confirms it.
- Do not write replayed NCU duration into benchmark performance tables.
- Keep generated `.ncu-rep` files out of the repository unless the user explicitly requests storing one.

## Local execution restriction

Do not run Python, CUDA, compilation, NCU, tests, benchmarks, syntax checks, linters, or formatters locally. Provide commands for the user's remote GPU machine and mark the new profiling entry as unverified until the user returns remote output.

## Finish

Report:

- the created or updated NCU test and README section;
- the exact implementation choices and shape interface;
- the remote one-report command and source/SASS inspection command;
- any binding, shape, dtype, alignment, or correctness assumptions retained as pending;
- that no local code, build, test, benchmark, or profiler was run.

Do not commit or push unless the user explicitly asks.
