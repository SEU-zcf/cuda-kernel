# cuda-kernel

一个用于学习 CUDA 算子开发的最小项目。目录组织参考 `vitamin-cuda`：一个算子一个目录，源码、Python 绑定入口、测试和说明放在一起，便于逐个学习和独立运行。

## 目录结构

```text
cuda-kernel/
├── README.md                    # 项目入口与完整开发流程
├── requirements.txt            # Python 依赖
└── kernel/
    ├── common/                  # 后续算子共享的 CUDA 头文件
    │   └── README.md
    └── elementwise/             # 第一个算子：逐元素加法
        ├── elementwise.cu       # CUDA kernel、C++ launcher、pybind11 注册
        ├── binding.py           # Python 侧即时编译和模块加载
        ├── test.py              # 正确性、异常输入和简单性能测试
        └── README.md            # 逐行解释该算子的实现与调用链
```

建议始终保持“一个算子一个目录”。只有至少两个算子确实复用某段代码时，才把它放入 `kernel/common/`，避免过早抽象。

## 本地开发、GitHub 同步与 GPU 机器运行

推荐把本地电脑作为代码编辑和 Git 提交的来源，把 GPU 机器作为拉取、编译和测试环境。日常数据流是：

```text
本地编辑 -> 本地测试/静态检查 -> git commit -> git push
                                                   |
GPU 机器运行 <- 编译/测试 <- git pull <------------+
```

下面假定 GitHub 仓库地址是 `git@github.com:SEU-zcf/cuda-kernel.git`，默认分支是 `main`。如果使用 HTTPS，把地址替换为 `https://github.com/SEU-zcf/cuda-kernel.git`。

### 1. 本地电脑首次配置

只需执行一次 Git 身份配置：

```bash
git config --global user.name "你的 GitHub 用户名"
git config --global user.email "你的 GitHub 邮箱"
```

确认 GitHub SSH 认证可用：

```bash
ssh -T git@github.com
```

如果项目是从一个没有 Git 历史的目录开始，首次发布所需命令为：

```bash
cd /Users/zhangchufan/Code/cuda-kernel
git init -b main
git add README.md requirements.txt .gitignore kernel
git commit -m "Initial CUDA kernel learning project"
git remote add origin git@github.com:SEU-zcf/cuda-kernel.git
git push -u origin main
```

本仓库完成首次发布后，不需要重复执行这一组命令。

### 2. 本地日常开发和上传

每次开始修改前先确认分支和状态，并取得远端最新提交：

```bash
cd /Users/zhangchufan/Code/cuda-kernel
git status -sb
git pull --ff-only
```

完成代码修改后，先查看实际改动。不要不检查就提交：

```bash
git diff
git status -sb
```

在有 CUDA 的本地环境中运行测试；没有 CUDA 时至少检查 Python 语法：

```bash
# 有 NVIDIA CUDA 环境
cd kernel/elementwise
python test.py
python test.py --benchmark

# 回到仓库根目录
cd ../..

# 没有 CUDA 时可执行的最低限度检查
python -m py_compile kernel/elementwise/binding.py kernel/elementwise/test.py
```

明确选择本次要提交的文件，提交并推送：

```bash
git add README.md kernel/elementwise
git diff --cached
git commit -m "Describe this change clearly"
git push
```

新增其他算子时，把对应目录加入暂存区，例如：

```bash
git add kernel/relu README.md
git commit -m "Add CUDA ReLU kernel"
git push
```

### 3. GPU 机器首次拉取和配置

首次使用时克隆仓库：

```bash
cd ~/Code
git clone git@github.com:SEU-zcf/cuda-kernel.git
cd cuda-kernel
```

建议用独立 Python 环境。下面以 Conda 为例；PyTorch 安装命令应根据 GPU 驱动和目标 CUDA 版本从 PyTorch 官网选择：

```bash
conda create -n cuda-kernel python=3.11 -y
conda activate cuda-kernel

# 示例位置：用 PyTorch 官网给出的 CUDA 版本命令替换下一行
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install ninja
```

验证实际机器环境：

```bash
nvidia-smi
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### 4. GPU 机器日常拉取和运行

本地代码 push 成功后，在实际机器执行：

```bash
cd ~/Code/cuda-kernel
conda activate cuda-kernel
git status -sb
git pull --ff-only

cd kernel/elementwise
python test.py
python test.py --benchmark
```

`git pull --ff-only` 会在 GPU 机器存在未同步分叉时直接停止，避免自动生成意外的 merge commit。GPU 机器原则上只负责运行，不在上面修改源码。如果 `git status -sb` 显示本地改动，应先确认改动来源，不要用强制覆盖命令丢弃它们。

### 5. 查看版本和定位问题

本地和 GPU 机器可分别执行下面的命令，确认运行的是同一提交：

```bash
git rev-parse --short HEAD
git log --oneline -5
git status -sb
```

如果两台机器的 `HEAD` 不同，先检查本地是否已经 `git push`，再检查 GPU 机器是否已经 `git pull --ff-only`。

PyTorch 会缓存编译后的扩展。正常源码变化会触发重新编译；若怀疑缓存异常，可定位缓存后只删除本项目对应目录：

```bash
python -c "from torch.utils.cpp_extension import get_default_build_root; print(get_default_build_root())"
rm -rf ~/.cache/torch_extensions/py*/cuda_kernel_elementwise
python kernel/elementwise/test.py
```

`rm -rf` 仅用于删除明确命名的扩展编译缓存，不要把路径改成仓库目录或更宽泛的目录。

## 环境要求

- Linux（CUDA 扩展的常见开发环境）
- NVIDIA GPU、驱动和 CUDA Toolkit（需要 `nvcc`）
- Python 3.9+
- 安装了 CUDA 版本 PyTorch 的 Python 环境
- C++17 编译器；PyTorch 扩展通常还会使用 Ninja 加速构建

验证环境：

```bash
nvidia-smi
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

安装依赖时，应按显卡驱动和 CUDA 环境从 PyTorch 官网选择对应命令；`requirements.txt` 只表达项目依赖，不负责选择 CUDA wheel。

## 运行第一个算子

```bash
cd kernel/elementwise
python test.py
```

第一次运行会调用 `torch.utils.cpp_extension.load`，使用 `nvcc` 编译 `elementwise.cu`，因此明显慢于后续运行。产物默认缓存在 `~/.cache/torch_extensions/`。

## 一个算子的完整开发流程

### 1. 先定义接口和参考结果

明确输入、输出、形状、dtype、设备和连续性约束。本例接口是：

```python
output = binding.add(a, b)
```

要求 `a`、`b` 都是同 shape、同 dtype、连续的 CUDA Tensor，支持 `float32` 和 `float16`。参考实现是 `torch.add(a, b)`。

### 2. 写 CUDA kernel

`__global__` 函数在 GPU 上执行。线程的一维全局编号为：

```cpp
int64_t index = blockIdx.x * blockDim.x + threadIdx.x;
```

本例采用 grid-stride loop：每个线程处理一个元素后，以整个 grid 的线程总数为步长继续处理。这让 kernel 能处理任意长度，也避免 grid 维度过大。

### 3. 写 C++ launcher

Python 不能直接启动 `__global__` 函数，所以需要普通 C++ 函数完成：

1. 用 `TORCH_CHECK` 校验 Tensor；
2. 用 `torch::empty_like` 分配输出；
3. 用 `AT_DISPATCH_FLOATING_TYPES_AND_HALF` 将 PyTorch dtype 映射为 C++ 标量类型；
4. 取得 PyTorch 当前 CUDA stream；
5. 计算 grid/block，启动 kernel；
6. 检查 kernel launch 是否失败；
7. 返回输出 Tensor。

这里必须使用 PyTorch 当前 stream，而不是隐式使用默认 stream，否则在异步执行、非默认 stream 或框架调度中可能产生错误结果。

### 4. 注册 Python 绑定

`PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` 把 C++ launcher 注册为 Python 模块函数。本例注册名为 `add`。`TORCH_EXTENSION_NAME` 由 PyTorch 构建工具注入，不应手写模块名。

### 5. 从 Python 编译和加载

`binding.py` 调用 `torch.utils.cpp_extension.load`。它负责生成构建规则、调用 C++ 编译器和 `nvcc`、链接动态库，然后将动态库作为 Python 模块载入。

将加载逻辑独立出来有两个好处：测试代码只关心接口；后续 benchmark 或其他脚本可以复用同一个扩展模块。

### 6. 做正确性测试

至少覆盖：

- 两种受支持 dtype；
- 很小、非整 block、较大以及多维 shape；
- 与 PyTorch 参考结果对比；
- 非连续、CPU、shape/dtype 不匹配等非法输入；
- 当前 CUDA stream 的行为。

性能优化之前必须先保证正确性。FP16 比较应使用合理容差，不能机械地沿用 FP32 容差。

### 7. 做性能测量

GPU 执行是异步的，不能只用普通 CPU 计时。测试使用 CUDA Event，并在正式计时前 warmup。结果应同时报告 PyTorch baseline，且固定 shape、dtype、warmup 和迭代次数。

### 8. 再逐步优化

elementwise add 通常受显存带宽限制。可按以下顺序实验，每次只改一项并保留正确性测试：

1. `float4` / `half2` 向量化访问；
2. 每线程处理多个元素；
3. 调整 block 大小；
4. 检查对齐和尾部元素；
5. 使用 Nsight Compute 观察有效带宽、访存合并和 occupancy。

向量化前必须处理指针对齐和 `N` 不是向量宽度整数倍的尾部，不能因为常用测试 shape 恰好整除就省略边界逻辑。

## 添加下一个算子

复制 `kernel/elementwise/` 的组织方式，但不要直接复制算子逻辑：

```text
kernel/new_op/
├── new_op.cu
├── binding.py
├── test.py
└── README.md
```

开发顺序固定为：接口契约 → PyTorch reference → 标量正确版本 → 绑定和测试 → benchmark → 优化版本 → 文档记录。这样每个优化都有可回退的正确基线。
