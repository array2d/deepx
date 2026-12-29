# DeepX

DeepX 用 KVLang 表达模型。先看[两层感知机](lib/model/mlp/forward.kv)，再看 [Qwen3](lib/model/qwen3/forward.kv) 怎样复用 [Transformer](lib/transformer.kv)、[注意力](lib/attention.kv)和[前馈层](lib/feedforward.kv)。

- [共享层](lib/)包括[线性变换与激活](lib/linear.kv)。
- [模型](lib/model/)按目录组织，每个模型用 `loader.kv` 加载权重，用 `forward.kv` 描述计算。[DFlash2](lib/model/dflash2/forward.kv) 为 Qwen3-8B 提议候选词元。
- [推理](lib/infer/)管理会话、生成、采样和连续批处理。
- [GGUF](lib/gguf/_tensor.c) 和 [Safetensors](lib/safetensors/_tensor.c) 在宿主建立张量索引。[Q8_0](lib/quantization/_q8_0.c) 每 32 个值生成 34 字节，输入为 float32 或用 uint16 保存的 bfloat16 位模式。
- [实验工具](rwkernel/tool/tilelang_forward.py)按模型配置确定形状，发布读写码，运行推理并校验结果。感知机使用 TileLang，语言模型使用 CUDA。

## 从源码运行

将 [KVLang](https://github.com/array2d/kvlang) 和 [KVSpace](https://github.com/array2d/kvspace) 与 DeepX 并列检出。本次验证使用 KVLang `feat/676` 的 `a4082209` 和 KVSpace `v0.3.47`。工具复用 KVLang 的 `tutorial/cuda/test.py` 和 `tutorial/test.py`。

按 KVLang 的 `deps.json` 准备依赖，使用支持 `_Float16` 的 C 编译器。在 DeepX 根目录构建时通过 `KVLANG_RWKERNEL_DIRECTORIES` 注册本仓库的 C 读写码，再用 CPU 检查布局。

```sh
make -C ../kvlang runtimec3 KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
python3 -B rwkernel/tool/tilelang_forward.py --model qwen3 --layout-only
```

用 `python3 -B rwkernel/tool/tilelang_forward.py --model "$weights" --check-weights` 在 CPU 核对本地模型。`$weights` 指向含配置和权重的目录。核对需要 NumPy、gguf 和 safetensors。

在 CUDA 主机上构建时加 `KVLANG_CUDA=ON`。安装 TileLang 和 PyTorch 后，运行 `python3 -B rwkernel/tool/tilelang_forward.py` 可验证感知机前向。加 `--help` 查看权重发布、显存持有、会话和服务命令。其中 `--compile-cpu` 需要在上面的构建命令中增加 `v9` 目标。

[历史实现](oldhreo/README.md)
