# 05 用 Qwen3 生成词元并复用历史

本课使用 Qwen3-0.6B。先认识三个入口，再运行一次独立的发布与推理。

1. [加载器](../lib/model/qwen3/loader.kv)调用 [GGUF 读写码](../lib/gguf/_tensor.c)定位张量，并定义 `Weights/` 的组织方式。
2. [前向函数](../lib/model/qwen3/forward.kv)调用[共享变换层](../lib/transformer.kv)，复用[注意力](../lib/attention.kv)和[前馈层](../lib/feedforward.kv)。只有调用方绑定了 `scores`，才计算词表分数。
3. [生成函数](../lib/infer/generate.kv)推进位置、读写历史和注意力缓存，并调用[采样逻辑](../lib/infer/sampling.kv)。[会话](../lib/infer/session.kv)让下一次调用能使用这些状态。

## 先检查布局

在 DeepX 根目录操作。只检查声明、形状和调用关系时无需权重或 GPU。相邻仓库和构建依赖见[准备](README.md#准备)。

```bash
make -C ../kvlang rwkernelcuda KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
python3 -B rwkernel/tool/tilelang_forward.py --model qwen3 --layout-only
python3 -B tutorial/test.py --layouts
```

`qwen3` 在这里选择内置的示例形状。`--layouts` 会在前三课的验收后检查所有满足数组大小限制的配置，并回读 KVSpace 中 `generate` 的 `.src`。连续批处理用 `lane_count` 表示并行请求数。单路推理用 `verification_rows` 表示一次验证的词元数，默认 4，启用 DFlash2 时为 8。

按函数找读写码时，先把调用名的末段加上 `_`。例如 Qwen3 的词表打分在 `/lib/deepx/model/qwen3/_forward/_scores/`，各模型共享的注意力计算在 `/lib/deepx/_attend/_attention/`。重新连入已发布的程序时，工具从模型 `forward/.param/[0,1]` 读取缓存形状，恢复上下文长度和批大小。

要检查本地模型配置，改用实际的目录路径。本课使用的目录包含匹配的 `config.json`、`tokenizer.json`、生成配置和一个以 `Q8_0.gguf` 结尾的权重文件。

## 发布与持有显存

实际推理需要[第四课的 CUDA 运行环境](README.md#04-cuda-前向)、NumPy 和 tokenizers。下例还用 v9 编译可融合的 CPU 段，需要 LLVM 和 Clang 23 或更新版本的开发包。将 `weights` 改为本机模型目录。终端一和终端二均在 DeepX 根目录使用 Bash。

```bash
make -C ../kvlang rwkernelcuda v9 KVLANG_CUDA=ON KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
weights="$HOME/model/Qwen3-0.6B"
directory=$(mktemp -d)
python3 -B rwkernel/tool/tilelang_forward.py --model "$weights" --compile-cpu --publish "$directory/qwen"
../kvlang/bin/kvlang holder "shm://$directory/qwen/space"
```

`--publish` 在新目录发布程序和主存权重。此次示例把 310 个张量组织为 8 个权重键。等终端一出现 `holder ready`，把后面的完整地址复制到终端二的 `store` 变量。

## 加载、生成与释放

在终端二运行 `read -r store`，粘贴地址并回车。将 `weights` 设为与发布时相同的目录，再依次执行。

```bash
weights="$HOME/model/Qwen3-0.6B"
model=(python3 -B rwkernel/tool/tilelang_forward.py --model "$weights" --store "$store")
"${model[@]}" --load-weights
"${model[@]}" --session city --prompt 'The capital of France is' --new-tokens 12
"${model[@]}" --session city --prompt 'The capital of France is' --new-tokens 12 --verify-history
"${model[@]}" --session city --release-session
"${model[@]}" --unload-weights
```

比较两次返回的 `tokens`、`cached` 和 `decoding`。一次 RTX 2060 实测中，两次生成的 12 个词元逐项相同，第二次复用了 4 个输入词元。启用历史验证后，3 轮解码接受了 9 个历史候选。轮数与耗时是不同的指标。

当释放会话返回 `released`、卸载权重返回 `{"weights": 0}` 后，在终端一按 Ctrl+C 停止持有进程。再次启动持有进程需要重新装入显存权重。

当前[实验工具](../rwkernel/tool/tilelang_forward.py)仍负责匹配模型形状、组织权重、分词和发起会话请求。计算的执行栈在 KVSpace 中，GPU 读写码由 `rwkernelcuda` 发布，runtimec3 调用 `cudaLaunchKernel`。

## 对照共享前馈层

在支持 `nvprof` 的显卡上运行。测试需要本地权重、CPU 版模型对照所需的 PyTorch 和 Transformers，以及前文的编译环境。每次传入一个模型目录。

```bash
python3 -B tutorial/test.py --feedforward "$weights" --nvprof /usr/local/cuda-12.6/bin/nvprof --v9
```

测试用 `The capital of France is` 生成最多 8 个词元，关闭历史复用，逐项对照 CPU 的贪心选择。Qwen2.5-0.5B 的两份上投影矩阵共用一个键，Qwen3-0.6B 的 Q8_0 权重分键保存。两者执行同一份 [feed_forward](../lib/feedforward.kv)。

- `calls` 按前向次数和模型层数计算。`launches` 和设备耗时来自显卡活动记录，分别统计归一化、门控乘积和带残差的下投影。整次生成的启动数另列。
- 中间张量字节数按有效行的 `normalized` 和 `product` 各写一次、读一次计算。它衡量层间数据量，不含分块填充、权重和缓存流量。持有进程单列全模型的张量峰值与分配容量峰值。
- 编译发布、启动持有进程并装入权重分别计时。请求耗时从发起执行到返回，独立进程与常驻进程各预热一次，取随后三次的中位数，均关闭性能分析器。
