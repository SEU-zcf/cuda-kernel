# common

这里存放被多个算子复用的 CUDA/C++ 头文件，例如向量化 load/store 类型、warp reduce 或错误检查辅助函数。

学习阶段不要把单个算子的实现提前移到这里。共享代码增加模板和 include 关系，只有真实复用出现后再抽取。
