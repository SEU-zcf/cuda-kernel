# cuda-kernel

个人 CUDA 算子学习库。每个算子放在 `kernel/<op_name>/` 下，包含实现、Python 绑定、测试和说明。

## 工作方式

```text
远端 GPU 机器：实现 -> 验证 -> 提交 -> 推送 GitHub
                                      ↓
本地机器：                    拉取 -> Codex 总结 -> 提交文档
```

仓库地址：<https://github.com/SEU-zcf/cuda-kernel>

## 一、远端 GPU 机器

### 首次使用

```bash
git clone https://github.com/SEU-zcf/cuda-kernel.git
cd cuda-kernel
```

### 每次开始前：拉取最新内容

```bash
cd ~/Code/cuda-kernel
git status -sb
git pull --ff-only origin main
```

只有 `git status -sb` 没有显示修改文件时才继续。若存在修改，先不要拉取或删除文件。

### 实现和验证

以 `elementwise` 为例：

```bash
cd kernel/elementwise
python test.py
python test.py --benchmark
```

将需要保留的性能结果写入算子 README 或实验文档。

### 提交并推送 GitHub

回到仓库根目录：

```bash
cd ~/Code/cuda-kernel
git status -sb
git diff
git add kernel/elementwise
git commit -m "update elementwise implementation and results"
git push origin main
```

如果修改的是其他算子，把 `kernel/elementwise` 换成实际目录，例如：

```bash
git add kernel/softmax
```

不要使用 `git add .`，避免把缓存或无关文件一起提交。

## 二、本地机器

### 拉取远端结果

```bash
cd /Users/zhangchufan/Code/cuda-kernel
git status -sb
git pull --ff-only origin main
git log -1 --oneline
```

如果 `git status -sb` 显示本地有修改，先不要执行 `git pull`，让 Codex检查这些修改应该保留、提交还是暂存。

### 让 Codex 总结

可以直接告诉 Codex：

```text
请阅读我刚拉取的 <算子名> 实现和性能结果：
1. 总结各实现的执行流程和差异；
2. 整理完整性能表；
3. 提炼其中的 CUDA 技巧与原理；
4. 更新算子 README 和对应原理文档；
5. 不修改算子实现，不在本机运行任何代码。
```

### 提交 Codex 整理的文档

先确认 Codex 修改了哪些文件：

```bash
git status -sb
git diff
```

只添加实际修改的文档，例如：

```bash
git add kernel/elementwise/README.md docs
git commit -m "document elementwise implementations and results"
git push origin main
```

如果没有 `docs/` 目录，就只添加存在的文件。下一次在远端工作前，再执行一次 `git pull --ff-only origin main`。

## 常用 Git 命令

| 命令 | 用途 |
| --- | --- |
| `git status -sb` | 查看当前分支和修改文件 |
| `git diff` | 查看尚未提交的具体修改 |
| `git add <文件或目录>` | 选择本次要提交的内容 |
| `git commit -m "说明"` | 在本机生成一次提交 |
| `git pull --ff-only origin main` | 从 GitHub 拉取最新提交 |
| `git push origin main` | 将本机提交推送到 GitHub |
| `git log -5 --oneline` | 查看最近五次提交 |

## 重要规则

1. 开始工作前先执行 `git status -sb` 和 `git pull --ff-only origin main`。
2. 提交前先执行 `git diff`，确认内容正确。
3. 使用明确的 `git add <路径>`，不要使用 `git add .`。
4. 远端和本地不要同时修改同一批文件。
5. 不使用 `git push --force`、`git reset --hard` 或随意删除未提交修改。
6. Git 出现冲突或拒绝推送时先停止，让 Codex根据当前状态给出处理方案。
