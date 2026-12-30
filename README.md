# DeepX

DeepX 用 KVLang 表达深度学习模型、训练与推理。读模型时，从 `forward.kv` 看到层之间的数据流，从 `loader.kv` 看到权重的类型和组织方式。普通函数（rwfunc）负责组合计算，读写码（rwkernel）实现面向处理器的具体运算。

## 从一个前向函数开始

[两层感知机](lib/model/mlp/forward.kv)把两个输入映射为四个隐藏单元，再产生一个输出。

```kv
deepx/linear(*input, (*weights)/hidden_weight, (*weights)/hidden_bias) -> hidden:[]float64
deepx/relu() -> hidden
deepx/linear(hidden, (*weights)/output_weight, (*weights)/output_bias) -> *output
```

`weights/` 是一组键。`*input` 和 `*output` 指向调用方提供的原键。调用只绑定参数位，张量在主存与显存间的传输由程序显式发起。

CPU 直接运行这份前向函数。[TileLang 工具](rwkernel/tool/tilelang_forward.py) 从 KVSpace 读取同一份已布局的函数，核对线性层、激活及可选输出的依赖，按权重形状生成 [CUDA 读写码](tutorial/README.md#04-cuda-前向)。省略激活时只写预测，绑定激活时在同一次发射中写出两者。当前规则只覆盖两输入、单输出的两层感知机。

## 职责边界

按从存储到模型的顺序划分三层。增加模型时，算法和权重格式留在 DeepX。

| 层次 | 组件 | 负责的规则 |
| --- | --- | --- |
| 1 | [KVSpace](https://github.com/array2d/kvspace) | 用带类型的路径统一寻址，管理分配和外部资源的生命周期。显存由对应的资源提供方分配与回收。 |
| 2 | [KVLang](https://github.com/array2d/kvlang) | 定义语法、读写权限、参数轴和执行栈。kvlanglayout 布局 KVLang 函数，rwkernellayout 登记读写码实现，v9 融合可证明等价的 CPU 计算，[`rwkernelcuda`](https://github.com/array2d/kvlang/blob/feat/676/tool/publish.c) 委托 nvcc 编译并发布 CUDA 读写码，runtimec3 解释普通函数并向目标架构发射读写码。 |
| 3 | DeepX | 定义张量的数学含义、共享层、模型、权重加载、会话、采样、梯度和优化算法。 |

同一个张量在 KVSpace 中由键标识。[kvlangxvalue](https://github.com/array2d/kvlangxvalue) 规定值的二进制布局。KVLang 用 `ndarray` 表达稠密数组，`langtype` 记录形状和元素类型。DeepX 决定这组数值在一次计算中充当权重、激活值还是梯度。

KVLang 保存虚拟线程的栈与指令位置。DeepX 保存会话历史、注意力缓存和采样进度。训练还需要将模型权重、优化器状态、随机状态和数据进度恢复到同一个训练步。导数规则由 DeepX 定义，反向程序和前向程序共用 KVLang 执行机制。

## 阅读源码

- [线性层与激活](lib/linear.kv)由[感知机](lib/model/mlp/)复用。
- [Llama](lib/model/llama/)、[Qwen2](lib/model/qwen2/) 和 [Qwen3](lib/model/qwen3/) 共用 [Transformer](lib/transformer.kv)、[注意力](lib/attention.kv)和[前馈层](lib/feedforward.kv)。[DFlash2](lib/model/dflash2/) 为 Qwen3-8B 提议候选词元。
- [会话](lib/infer/session.kv)、[生成](lib/infer/generate.kv)、[采样](lib/infer/sampling.kv)和[连续批处理](lib/infer/batch.kv)组织推理。预填充的中间分块给可选输出传 `_`，只在最后一块计算下一词元的分数。
- [GGUF](lib/gguf/_tensor.c) 和 [Safetensors](lib/safetensors/_tensor.c) 在宿主建立张量索引。[Q8_0](lib/quantization/_q8_0.c) 将每 32 个值编码为 34 字节。

## 运行教程

[从 CPU 前向到语言模型推理](tutorial/README.md)依次介绍以下五课。在相邻目录检出 KVLang 的 `feat/676` 分支和 KVSpace `v0.3.47`，按[准备说明](tutorial/README.md#准备)构建。前三课可以直接用 `kvlang run` 执行。

1. [前向](tutorial/01-forward.kv)对[公共样本](tutorial/mlp.kv)预测，结果为 `10.5`。
2. [反向传播](tutorial/02-backward.kv)用 [KVLang 写的求导函数](lib/train/differentiate.kv)分别为前向和损失生成反向函数。[手写反向](lib/model/mlp/backward.kv)用来独立核对 17 个参数梯度。
3. [训练](tutorial/03-train.kv)调用生成的两个反向函数，再执行[梯度下降](lib/train/optimizer.kv)。8 次原地更新后损失从 `40.5` 降至约 `0.22267`。
4. [CUDA 前向](tutorial/04-cuda.kv)使用同一组初始权重。TileLang 生成 CUDA 源码，KVLang 发布读写码，执行器在显存上完成三层计算。
5. [语言模型推理](tutorial/05-inference.md)用 Qwen3-0.6B 演示权重装载、生成、历史复用和释放。

在 DeepX 根目录运行 [CPU 验收](tutorial/test.py)，用数值差分逐个检查梯度和更新结果。

```bash
make -C ../kvlang runtimec3 KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
python3 -B tutorial/test.py
```

## 实现进度

感知机已用静态反向自动微分完成训练。求导时只读已登记的函数定义，无需样本或前向执行记录。支持范围见[第二课](tutorial/README.md#02-从前向函数生成反向函数)。前向可选 CPU 或 CUDA，反向和参数更新在 CPU 执行。语言模型目前验证到前向与推理，训练的一致性检查点仍待实现。

Python 用于测试、数值对照和 TileLang。现有实验工具还承担部分模型特化、CUDA 代码生成、权重组织与服务调度，仍依赖 KVLang 的教程工具。这些职责正逐步迁回对应的库和宿主。

[历史实现](oldhreo/README.md)
