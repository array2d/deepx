# DeepX

DeepX 用 KVLang 表达深度学习模型、训练与推理。读模型时，从 `forward.kv` 看到层之间的数据流，从 `loader.kv` 看到权重的类型和组织方式。普通函数（rwfunc）负责组合计算，读写码（rwkernel）实现面向处理器的具体运算。

## 从一个前向函数开始

[两层感知机](lib/model/mlp/forward.kv)把两个输入映射为四个隐藏单元，再产生一个输出。

```kv
deepx/linear2x4(*input, (*weights)/hidden_weight, (*weights)/hidden_bias) -> hidden:[4]float64
deepx/relu4(hidden) -> activated:[4]float64
deepx/linear4x1(activated, (*weights)/output_weight, (*weights)/output_bias) -> *output
```

`weights/` 是一组键。`*input` 和 `*output` 指向调用方提供的原键。调用只绑定参数位，张量在主存与显存间的传输由程序显式发起。

## 职责边界

按从存储到模型的顺序划分三层。增加模型时，算法和权重格式留在 DeepX。

| 层次 | 组件 | 负责的规则 |
| --- | --- | --- |
| 1 | [KVSpace](https://github.com/array2d/kvspace) | 用带类型的路径统一寻址，管理分配和外部资源的生命周期。显存由对应的资源提供方分配与回收。 |
| 2 | [KVLang](https://github.com/array2d/kvlang) | 定义语法、读写权限、参数轴和执行栈。layout 登记源码与签名，v9 融合可证明等价的 CPU 计算，runtimec3 解释普通函数并向目标架构发射读写码。 |
| 3 | DeepX | 定义张量的数学含义、共享层、模型、权重加载、会话、采样、梯度和优化算法。 |

同一个张量在 KVSpace 中由键标识。[kvlangxvalue](https://github.com/array2d/kvlangxvalue) 规定值的二进制布局。KVLang 用 `compactarray` 表达稠密数组，`langtype` 记录形状和元素类型。DeepX 决定这组数值在一次计算中充当权重、激活值还是梯度。

KVLang 保存虚拟线程的栈与指令位置。DeepX 保存会话历史、注意力缓存和采样进度。训练还需要将模型权重、优化器状态、随机状态和数据进度恢复到同一个训练步。导数规则由 DeepX 定义，反向程序和前向程序共用 KVLang 执行机制。

## 阅读源码

- [线性层与激活](lib/linear.kv)由[感知机](lib/model/mlp/)复用。
- [Llama](lib/model/llama/)、[Qwen2](lib/model/qwen2/) 和 [Qwen3](lib/model/qwen3/) 共用 [Transformer](lib/transformer.kv)、[注意力](lib/attention.kv)和[前馈层](lib/feedforward.kv)。[DFlash2](lib/model/dflash2/) 为 Qwen3-8B 提议候选词元。
- [会话](lib/infer/session.kv)、[生成](lib/infer/generate.kv)、[采样](lib/infer/sampling.kv)和[连续批处理](lib/infer/batch.kv)组织推理。预填充的中间分块给可选输出传 `_`，只在最后一块计算下一词元的分数。
- [GGUF](lib/gguf/_tensor.c) 和 [Safetensors](lib/safetensors/_tensor.c) 在宿主建立张量索引。[Q8_0](lib/quantization/_q8_0.c) 将每 32 个值编码为 34 字节。

## 从源码运行

并列检出 DeepX、KVLang 的 `feat/676` 分支和 KVSpace `v0.3.47`。按 KVLang 的 `deps.json` 准备依赖，使用支持 `_Float16` 的 C 编译器。在 DeepX 根目录执行以下命令，构建时注册本仓库的 C 读写码。

```sh
make -C ../kvlang runtimec3 KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
```

### 验证语言模型

在 CPU 上检查 Qwen3 的布局无需模型权重。第二条命令用 NumPy、gguf 和 safetensors 对照本地模型，其中 `weights` 指向含配置与权重的目录。

```sh
python3 -B rwkernel/tool/tilelang_forward.py --model qwen3 --layout-only
python3 -B rwkernel/tool/tilelang_forward.py --model "$weights" --check-weights
```

在 CUDA 主机上构建时加 `KVLANG_CUDA=ON`。安装 TileLang 和 PyTorch 后，不带参数运行[实验工具](rwkernel/tool/tilelang_forward.py)可验证感知机前向。`--help` 列出权重发布、显存持有、会话和服务命令。`--compile-cpu` 需要在构建命令中增加 `v9` 目标。

## 实现进度

现有模型已验证前向和推理。训练、自动微分和一致性检查点是后续目标。Python 用于测试、数值对照和 TileLang。现有实验工具还承担部分模型特化、CUDA 代码生成、权重组织与服务调度，仍依赖 KVLang 的教程工具。这些职责正逐步迁回对应的库和宿主。

[历史实现](oldhreo/README.md)
