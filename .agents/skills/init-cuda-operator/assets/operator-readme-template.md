# {{OPERATOR_TITLE}}

## 目标

{{OPERATOR_SUMMARY}}

本目录当前只完成算子类型初始化。实现细节、正确性结论和性能数据将在代码完成并由用户提供远端 GPU 结果后补充。

## 实现清单

{{IMPLEMENTATION_CHECKLIST}}

### 版本状态

| implementation | dtype | 用户指定的实现特点 | 实现状态 | 正确性 | 性能 |
| --- | --- | --- | --- | --- | --- |
{{IMPLEMENTATION_ROWS}}

### 绑定与集成

{{INTEGRATION_CHECKLIST}}

## 实现总结

代码完成后，在这里按版本记录：

- thread、warp、block 和 grid 的数据映射；
- load、compute、同步和 store 流程；
- global memory、register 和 shared memory 的使用；
- 与其他版本相比发生的具体变化；
- dtype、shape、布局、对齐和边界条件；
- 源码事实、合理推断和待验证问题。

{{PER_IMPLEMENTATION_SECTIONS}}

## 正确性验证

### 验证环境

| item | value |
| --- | --- |
| commit | 待提供 |
| GPU | 待提供 |
| CUDA | 待提供 |
| PyTorch | 待提供 |
| command | 待提供 |

### 验证结果

| shape | dtype | implementation | reference | max error | status |
| --- | --- | --- | --- | ---: | --- |
| 待提供 | 待提供 | 待提供 | 待提供 | 待提供 | 待验证 |

## 性能测试

### 测试方法

等待实现后记录：

- baseline；
- shape 与 dtype；
- warmup 和重复次数；
- 计时方法与统计量；
- 是否排除编译、首次加载和缓存影响；
- 正确性是否通过。

### 远端命令

以下命令仅供远端 GPU 机器使用，本地不执行：

```bash
cd kernel/{{OPERATOR_DIR}}
python test.py
python test.py --benchmark
```

测试文件尚未实现时，上述命令保持为预期接口，不代表当前可以运行。

### 性能结果

`speedup = baseline_latency / implementation_latency`

| shape | dtype | implementation | latency (ms) | baseline | baseline latency (ms) | speedup | status |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| 待提供 | 待提供 | 待提供 | 待提供 | 待提供 | 待提供 | 待提供 | 待测试 |

所有性能数字必须来自用户提供的远端输出，并保留测试环境和测量口径。正确性失败的数据不能作为有效性能结论。

## 技巧与原理

{{TECHNIQUE_SECTIONS}}

实现完成后，每项技巧应说明：它解决的问题、当前代码中的实现、正确性前提、资源代价、适用范围，以及远端数据是否支持预期效果。

## 待补充

- [ ] 完成用户选定的实现
- [ ] 完成 PyTorch 绑定或其他集成
- [ ] 用户在远端完成正确性验证
- [ ] 用户提供完整性能结果与环境信息
- [ ] 总结各实现的执行流程和差异
- [ ] 将通用技巧沉淀到 `docs/concepts/`
