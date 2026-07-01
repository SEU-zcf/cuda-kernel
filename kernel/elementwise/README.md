# Elementwise Add：从 CUDA kernel 到 Python

这个目录实现 `output = a + b`。计算本身简单，因此适合看清一个 PyTorch CUDA 扩展的完整边界，而不会被复杂数学逻辑干扰。

## 文件职责

- `elementwise.cu`：GPU 计算、C++ 启动函数、pybind11 注册。
- `binding.py`：使用 PyTorch JIT extension 编译并加载动态库，提供 Python API。
- `test.py`：用 `torch.add` 作基准，覆盖正确性、异常输入、stream 和性能。

## 调用链

```text
test.py
  └─ binding.add(a, b)
       └─ _load_extension() 编译/加载 .so（每个进程一次）
            └─ pybind11: module.add
                 └─ C++ elementwise_add(a, b)
                      ├─ 校验输入并分配 output
                      ├─ 取得当前 CUDA stream
                      └─ elementwise_add_kernel<<<grid, block, 0, stream>>>
                           └─ output[i] = a[i] + b[i]
```

## kernel 为什么这样写

输入 Tensor 虽然可以是多维，但连续 Tensor 在内存中是线性排列的，所以 kernel 只需要 `numel`，无需关心 shape。每个线程先算自己的线性下标，再通过 grid-stride loop 处理后续元素。

`__restrict__` 告诉编译器三个指针不别名，有利于优化；`const` 表明输入只读。所有索引和元素数使用 `int64_t`，以匹配 PyTorch 的大 Tensor 计数方式。

## launcher 为什么不可省略

CUDA kernel 的参数只是裸指针和元素数，不知道 Tensor 的 shape、dtype、device 或当前 stream。launcher 把框架语义翻译为 CUDA 启动参数，并负责错误检查。

输入约束集中在 launcher，而不是只在 Python 检查，是因为 C++ 扩展方法也可以被其他 Python 代码直接调用；真正的边界必须自我保护。

`AT_DISPATCH_FLOATING_TYPES_AND_HALF` 名称看似支持多种浮点类型，但在 dispatch 前已经显式限制为 FP32/FP16。这样接口文档、错误信息和实际实现一致。

## 编译和绑定发生了什么

第一次调用 `binding.add` 时：

1. Python 找到 `elementwise.cu` 的绝对路径；
2. PyTorch 生成 Ninja 构建文件；
3. `nvcc` 编译 CUDA 和宿主 C++ 代码；
4. 链接器生成 Python 可加载的共享库；
5. Python 导入该共享库；
6. pybind11 执行模块注册，暴露 `add`。

源码或编译参数变化后，PyTorch 会重新构建。若需要清理缓存，可删除对应的 `~/.cache/torch_extensions/py*/cuda_kernel_elementwise` 目录。

## 运行

```bash
python test.py
python test.py --benchmark
```

也可以从当前目录交互调用：

```python
import torch
from binding import add

a = torch.arange(8, device="cuda", dtype=torch.float32)
b = torch.ones_like(a)
print(add(a, b))
```

## 下一步练习

保留当前 `add` 作为正确性基线，然后新增一个 `add_fp32x4`：每个线程通过 `float4` 读写四个 FP32。实现时逐项回答：

- 地址是否满足 16-byte 对齐？
- `numel % 4 != 0` 时尾部由谁处理？
- grid 中的“工作项数”应该是 `numel` 还是向量数？
- 相对 `torch.add` 和标量版本，在多个 shape 上是否真的更快？

这四个问题能避免最常见的“只在整齐测试尺寸下正确”的向量化 bug。
