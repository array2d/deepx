# deepx

从 [两层感知机](lib/deepx/models/mlp.kv) 可以看出模型的写法。一个 `forward` 串起线性变换、激活和输出投影。调用者传入各个张量的原键，更换权重无需改写模型。

下方的 Qwen2、Qwen3、Llama 和 DFlash2 代码块是实验实际交给 KVLang 的模型源码。发布工具根据模型配置确定形状，layout 将源码、参数和指令写入 KVSpace。v9 只融合 CPU 代码。感知机用 TileLang 生成 CUDA 实现，下面的语言模型使用单独编写的 CUDA 读写码，均由 NVCC 编译。

推理时，KVLang 控制逐层前向、预填充和解码，runtimec3 按原键发射读写码。宿主负责分词、显存分配和请求收发。deepx-infer 用于独立对照。实验发布工具和服务程序目前在 KVLang 的本地工作区，尚未随本仓库发布。

## 用 KVLang 表达 Qwen2 的前向计算

下面的 `forward` 在 Qwen2.5-0.5B-Instruct 上一次处理 1 到 32 个词元。调用者提供权重、词元序列、起始位置、处理行数、当前会话的键值缓存和本次请求的中间张量组 `state/`。预填充时可把最后一个写参留空 `_`，跳过词表投影。需要预测下一个词元时才绑定 `scores`。

```kv
lib deepx/models/qwen2 {
    def Weights/ {
        embedding:[151936,896]uint16
        scales:[49,896]uint16
        projection:[24,1152,896]uint16
        bias:[24,1152]uint16
        attention:[24,896,896]uint16
        expansion:[24,2,4864,896]uint16
        contraction:[24,896,4864]uint16
    }

    def Activations/ {
        hidden:[32,896]float32
        normalized:[32,896]float32
        projected:[32,1152]float32
        query:[32,14,64]float32
        context:[32,896]float32
        residual:[32,896]float32
        product:[32,4864]float32
        output:[896]float32
    }

    def forward(
        *deepx/models/qwen2/Weights/ #weights,
        *[512]int64 #tokens, *int64 #position, *int64 #rows
    ) -> (
        inplace *[24,2,512,2,64]float32 #cache,
        inplace *deepx/models/qwen2/Activations/ #state, optional *[151936]float32 #scores
    ) {
        qwen2/_embedding((*weights)/embedding, *tokens, *position, *rows) -> (*state)/hidden
        layer:int64 = 0
        while (layer < 24) {
            qwen2/_attention_norm((*weights)/scales, layer, *rows, (*state)/hidden) -> (*state)/normalized
            qwen2/_project((*weights)/projection, (*weights)/bias, layer, *rows, (*state)/normalized) -> (*state)/projected
            qwen2/_rotary((*state)/projected, layer, *position, *rows) -> (*state)/query, *cache
            qwen2/_attention((*state)/query, *cache, layer, *position, *rows) -> (*state)/context
            qwen2/_attention_residual((*weights)/attention, layer, *rows, (*state)/context, (*state)/hidden) -> (*state)/residual
            qwen2/_feedforward_norm((*weights)/scales, layer, *rows, (*state)/residual) -> (*state)/normalized
            qwen2/_silu_product((*weights)/expansion, layer, *rows, (*state)/normalized) -> (*state)/product
            qwen2/_feedforward_residual((*weights)/contraction, layer, *rows, (*state)/product, (*state)/residual) -> (*state)/hidden
            layer = layer + 1
        }
        if (!isnullptr(scores)) {
            qwen2/_final_norm((*weights)/scales, *rows, (*state)/hidden) -> (*state)/output
            qwen2/_scores((*weights)/embedding, (*state)/output) -> *scores
        }
    }
}
```

所有权重通过一个 `Weights/` 读参绑定。每个字段指向一个 compactarray，`uint16` 保留 bfloat16 的原始位。Qwen2.5 的词嵌入和词表投影共用 `(*weights)/embedding`。DeepSeek-R1-Distill 另有 `classifier` 字段。下表按权重总字节数升序排列。

| 模型 | 层数 | 每个注意力头的宽度 | 权重键数 | 权重总字节数 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 24 | 64 | 7 | 988,065,536 |
| DeepSeek-R1-Distill-Qwen-1.5B | 28 | 128 | 8 | 3,554,176,000 |

上面的源码写出第一种模型的具体形状。第二种模型复用同一层结构，实验程序在交给 layout 之前按模型配置确定参数形状和循环层数。缓存的五个维度依次是层、键或值、位置、键值头和头内分量。`inplace` 让每一层更新同一个缓存键。

调用者在生成函数的栈上声明 `state/:deepx/models/qwen2/Activations/`，同一次请求的预填充与逐词解码共用这组中间张量。请求结束时释放 `state/`，会话保留缓存。提示词通过 `cuda/_h2d` 显式上传一次。权重、缓存和中间张量驻留显存，预测时只用 `cuda/_d2h` 回传选中的词元。

执行前需要发布相应的 `qwen2/_*` 读写码，并在 KVSpace 中绑定实参。模型只描述各层关系，CUDA 实现、分词和采样由模型外部提供。

### 首次预填充

模型仍然调用同一组读写码。一次处理多行时，一个 CUDA 线程束可用同一组激活值计算相邻的输出列。门投影和上投影共读激活值，每个输出分量保留原来的乘加顺序。单词元解码单独计算这两个投影。

下表按首词加速比降序排列。实验使用同一块 RTX 2060 上的两个常驻进程，权重已加载，各自预热一次。每次输入 1,024 个词元，关闭提示复用，交替运行三轮，取生成函数开始到首词产生的中位数。两组仅改变矩阵读写码，未计分词、权重加载和服务启动时间。

| 模型 | 每束一列 | 复用激活值 | 首词加速比 ↓ |
| --- | ---: | ---: | ---: |
| DeepSeek-R1-Distill-Qwen-1.5B | 2,037.541 ms | 1,155.738 ms | 1.76 倍 |
| Qwen2.5-0.5B-Instruct | 679.652 ms | 386.996 ms | 1.76 倍 |
| Qwen3-4B-Instruct-2507 | 5,957.206 ms | 3,454.803 ms | 1.72 倍 |
| Qwen3-0.6B | 997.198 ms | 663.429 ms | 1.50 倍 |

四个模型还分别比较了 1、7、8、16、32、63、257、512 个词元的输入。共 4,861,952 个首步分数和每次运行的全部键值缓存逐位相同。

### 不足 32 行的预填充

31 个词元原来按 16、8、4、2、1 行调用五次 `forward`，现在只调用一次。矩阵计算单独处理 1 行和 2 行，其他行数向上取到 4 的倍数。例如输入 17 个词元时，中间张量补零到 20 行，位置编码、键值缓存和输出仍只使用 17 行。

下表按请求加速比降序排列。两个进程在同一块 RTX 2060 上常驻权重，各预热一次。每次输入 31 个词元，关闭提示复用，生成 1 个词元。耗时从提交生成请求计到收到结果，取交替运行五轮的中位数。

| 模型 | 五次前向 | 一次前向 | 请求加速比 ↓ |
| --- | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 156.558 ms | 93.934 ms | 1.67 倍 |
| Qwen2.5-0.5B-Instruct | 26.685 ms | 16.724 ms | 1.60 倍 |
| Qwen3-0.6B | 29.186 ms | 20.164 ms | 1.45 倍 |

三个模型共对照 117 组输入，17,776,512 个首步分数和完整的键值缓存逐位相同。恰好 32 行时两种方法都只做一次前向。Qwen3-0.6B 的中位数从 20.280 ms 增至 21.276 ms，另外两个模型的变化均小于 1%。

### 上下文和连续批次

发布时确定上下文容量。示例取 512 个位置，可按两倍递增到 32,768。Qwen2.5-0.5B 每个位置占用 `24 × 2 × 2 × 64 × 4 = 24,576` 字节的键值缓存。单路 32,768 个位置需要 768 MiB。多路共用一个 compactarray，最外层增加请求槽维度。总字节数必须小于 4 GiB，还要为权重和中间张量留出显存。

注意力按 512 个位置分片。每片分别算出最大分数、权重之和和加权向量。合并时按新旧最大值之差同步缩放权重之和和加权向量，最后再相除。共享内存用量与整个提示长度无关。

单词元解码到位置 1,024 后，每个注意力头可让多个 CUDA 线程块并行计算各片，再按位置顺序合并。两种执行方式采用相同的分片和求和顺序。在 RTX 2060 上，两个模型各测 8 种提示长度，每次生成 9 个词元。共 144 个词元逐一相同，每个提示首步的全词表分数也逐位相同。

下表按加速比降序排列。提示长 8,184 个词元，缓存已命中前 8,183 个位置。用时包含重算最后一个输入位置和生成 9 个词元，取预热后交替执行五次的中位数。长提示首次预填充的时间另计。

| 模型 | 每头一个线程块 | 分片并行 | 加速比 ↓ |
| --- | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 255.410 ms | 63.358 ms | 4.03 倍 |
| Qwen3-0.6B | 336.235 ms | 100.853 ms | 3.33 倍 |

连续批次在同一组缓存上运行。`admit` 登记新请求，`advance` 在每轮预算内处理预填充和解码。长提示可以独占空闲行。短请求到来后，调度器给各路保留解码行，其余行轮流预填充。每次接纳只需回传各路还要预填的行数，每次解码回传选中的词元，均由 KVLang 显式调用 `cuda/_d2h`。

连续批次默认重新计算提示。启用前缀共享后，新请求从同一批次已经完成的提示中选择最长的相同前缀，按每页 128 个词元向下取整，并保留最后一个输入位置供预测。例如重复的 515 词元提示命中 512 个位置，第 130 个词元发生分歧时命中 128 个。中途取消的提示不参与复用。

调度器在显存中保存一张 `[请求槽数,每路页数]uint8` 页表。每个表项给出该页所在的物理槽。每次接纳都先读旧页表，保留所有仍被引用的页，再给要写入的页分配独占的物理槽。旋转位置编码和注意力读写码都按这张表寻址。共享省去重复预填充和缓存复制，预留的显存容量不变。

以两路共享 512 个位置为例，前四页指向同一物理槽。第五页开始，两路分别写入自己的位置。

| 逻辑请求槽 ↑ | 第 0 页 | 第 1 页 | 第 2 页 | 第 3 页 | 第 4 页 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1 | 1 | 1 | 0 |
| 1 | 1 | 1 | 1 | 1 | 1 |

复用原来的请求槽时，只要还有请求引用这四页，新的写入就要选其他物理槽。在 RTX 2060 上用两路、四路和八路测试换槽、分歧和覆盖，101 个请求的 606 个输出词元与关闭共享时、deepx-infer 和 CPU 上的 Transformers 逐一一致。

## 用 KVLang 表达 Qwen3 的量化前向计算

下面用 Qwen3-0.6B 的具体形状。GGUF 文件里的每个 Q8_0 块用 34 字节保存 32 个权重，开头 2 字节是缩放因子。读写码计算时按块读取。各层和各注意力头的归一化系数保留 `float32`。这里 16 个查询头的总宽度是 2048，和隐藏层宽度 1024 不同。

```kv
lib deepx/models/qwen3 {
    def Weights/ {
        embedding:[151936,32,34]uint8
        scales:[57,1024]float32
        projection:[28,4096,32,34]uint8
        headscales:[28,2,128]float32
        attention:[28,1024,64,34]uint8
        gate:[28,3072,32,34]uint8
        expansion:[28,3072,32,34]uint8
        contraction:[28,1024,96,34]uint8
    }

    def Activations/ {
        hidden:[32,1024]float32
        normalized:[32,1024]float32
        projected:[32,4096]float32
        query:[32,16,128]float32
        context:[32,2048]float32
        residual:[32,1024]float32
        product:[32,3072]float32
        output:[1024]float32
    }

    def forward(
        *deepx/models/qwen3/Weights/ #weights,
        *[512]int64 #tokens, *int64 #position, *int64 #rows
    ) -> (
        inplace *[28,2,512,8,128]float32 #cache,
        inplace *deepx/models/qwen3/Activations/ #state, optional *[151936]float32 #scores
    ) {
        qwen3/_embedding((*weights)/embedding, *tokens, *position, *rows) -> (*state)/hidden
        layer:int64 = 0
        while (layer < 28) {
            qwen3/_attention_norm((*weights)/scales, layer, *rows, (*state)/hidden) -> (*state)/normalized
            qwen3/_project((*weights)/projection, layer, *rows, (*state)/normalized) -> (*state)/projected
            qwen3/_rotary((*weights)/headscales, (*state)/projected, layer, *position, *rows) -> (*state)/query, *cache
            qwen3/_attention((*state)/query, *cache, layer, *position, *rows) -> (*state)/context
            qwen3/_attention_residual((*weights)/attention, layer, *rows, (*state)/context, (*state)/hidden) -> (*state)/residual
            qwen3/_feedforward_norm((*weights)/scales, layer, *rows, (*state)/residual) -> (*state)/normalized
            qwen3/_silu_product((*weights)/gate, (*weights)/expansion, layer, *rows, (*state)/normalized) -> (*state)/product
            qwen3/_feedforward_residual((*weights)/contraction, layer, *rows, (*state)/product, (*state)/residual) -> (*state)/hidden
            layer = layer + 1
        }
        if (!isnullptr(scores)) {
            qwen3/_final_norm((*weights)/scales, *rows, (*state)/hidden) -> (*state)/output
            qwen3/_scores((*weights)/embedding, (*state)/output) -> *scores
        }
    }
}
```

下表按权重总字节数升序排列。门投影和上投影各占一个键。两种 8B 模型的分类器都有独立权重，较小的两种模型的分类器和词嵌入共用一个键。

| 模型 | 层数 | 查询头数 | 权重键数 | 权重总字节数 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 28 | 16 | 8 | 633,495,552 |
| Qwen3-4B-Instruct-2507 | 36 | 32 | 8 | 4,274,448,384 |
| DeepSeek-R1-0528-Qwen3-8B | 36 | 32 | 9 | 8,703,561,728 |
| Qwen3-8B | 36 | 32 | 9 | 8,703,561,728 |

DeepSeek-R1-0528-Qwen3-8B 使用 YaRN。它与 Qwen3-8B 的张量形状一致，位置编码不同。发布读写码时，按模型配置给旋转频率分段插值，注意力缩放取 `attn_factor × (1 + 0.1 × ln(factor))`。本模型的 `factor` 为 4，缩放结果为 1。

### 生成结果与数值精度

对上面六个模型共比较了 940 个生成位置。用相同的权重和输入时，KVLang、deepx-infer 和 CPU 上的 Transformers 在每个位置选中了相同的词元。

即使选择相同，分数也有差异。以 Qwen2.5-0.5B 为例，九种输入共检查 1,367,424 个首词分数。与独立的 `float64` 参考相比，最大绝对误差为 0.0000789。用 Transformers 在显卡上一次处理完整提示时，131 和 512 个词元的两组 `float32` 结果分别有 83 和 13 项超过容差。改用同一模型逐词计算时全部通过。三项检查的容差均为 `0.0002 + 0.00003 × |参考值|`。

固定种子也可能产生不同文本。用 Qwen3-0.6B 生成六组“春、五位数字、秋”时，前九个词元相同。第十个位置既可以用一个词元表示“春”，也可以拆成两个词元。独立 CPU 对照中，首选项的概率在 `float32` 下是 85.12%，在 `float16/e5m10` 下是 84.58%。当 `top_p=0.85` 时，前者只保留首选项，后者还保留第二项。同一个随机数因此选中不同的词元。

用两套常驻服务复测，只改 `top_p`。设为 0.849 时两端一致，设为 0.852 时两端也一致，这两档生成了不同答案。设为 0.850 和 0.851 时，两端的文本不同，均符合约束。上面的概率来自 CPU 对照，两套服务只比较实际输出。

### 模型发布后如何定位一次调用

以 RTX 2060 上的 Qwen3-0.6B 单路会话 `interrupted` 为例。下表按 KVSpace 路径升序排列，列出运行时可查的部分键。

| 路径 | 内容 |
| --- | --- |
| `/lib/deepx/models/qwen3/forward/.param/[0,-1]` | 第一个读参，绑定调用者的 `Weights/` 组 |
| `/lib/deepx/models/qwen3/forward/.src` | 按本次发布的形状确定类型后，交给 layout 的函数原文 |
| `/lib/deepx/models/qwen3/forward/.text/[0,0]` | 解释执行的指令表头 |
| `/lib/qwen3/_embedding/.isa` | 当前目标 `gpu/nvidia/turing/sm_75` |
| `/lib/qwen3/_embedding/.src/cuda/embedding.cu` | 读写码的 CUDA 源码 |
| `/lib/qwen3/_embedding/gpu/sm_75` | 编译后的设备二进制 |
| `/sessions/interrupted/cache` | 该会话的显存键值缓存 |
| `/source/embedding` | KVSpace 主存中的词嵌入权重 |
| `/weights/embedding` | 上传后由 holder 持有的显存张量 |

`[0,-1]` 和 `[0,0]` 是 `[2]int32` 路径段的显示形式。严格文本路径分别写成 `@[2]int32:0,-1` 和 `@[2]int32:0,0`。CPU 与显存中的两份权重具有相同的 `langtype`，存储位置和生命周期各自独立。

执行进程可以在生成中途暂停并退出。在 KVLang 仓库中把 `store` 设为发布时得到的 KVSpace 地址，再检查权重和会话的显存分配。检查通过后，宿主可以用原 `vid` 接手会话。

```bash
bin/kvlang holder "$store" --check /weights/embedding /sessions/interrupted/cache
```

持有显存的 holder 必须保持运行。如果它已退出，新的 holder 无法恢复旧分配。此时要放弃旧线程、释放会话和权重，再从 `/source/` 重新上传。

## 常驻推理服务的端到端对照

在同一块 RTX 2060 上常驻 [deepx-infer 的 Rust 服务](https://github.com/array2d/deepx-infer/tree/6dfcbe5333f95f7354af9961ff5d55a5886c4eb2) 和 KVLang 实验服务，交替请求本机的 `/v1/completions`。两端收到相同的整数词元，采用贪心解码，关闭提示复用。单路输入从 1 到 43 的逗号分隔数字，共 162 个词元。四路的起始数字分别为 1、2、3、4，各输入 43 个数，每路生成 128 个词元。两端的返回文本、词元数及结束原因一致。

下表按总耗时比降序排列。每组先预热一轮，单路取五轮中位数，四路取三轮中位数。首段从发出请求计到收到第一段非空文本，四路先取各请求的中位数。总耗时从发出最早的请求计到全部流结束。单位为毫秒。

| 模型 | 并发请求 | Rust 首段 | KVLang 首段 | Rust 总耗时 | KVLang 总耗时 | Rust / KVLang ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 4 | 1,572.8 | 199.6 | 3,947.1 | 989.3 | 3.99 |
| Qwen2.5-0.5B-Instruct | 1 | 257.2 | 55.9 | 1,382.3 | 675.9 | 2.04 |
| Qwen3-0.6B | 1 | 45.7 | 79.6 | 488.2 | 622.5 | 0.78 |
| Qwen3-0.6B | 4 | 148.0 | 340.4 | 958.1 | 1,247.6 | 0.77 |

两端的模型实现也影响用时。KVLang 使用 `float32` 激活和缓存，一次最多预填充 32 行。Rust 对 Qwen2.5 使用 `float32` 和 8 行，对 Qwen3 使用 `float16/e5m10` 和 128 行。

将两端的预填充上限都设为 32 行后，再测 Qwen3 单路，取三轮中位数。输入 511 个词元、生成 1 个词元时，Rust 用 256.3 毫秒，KVLang 用 263.6 毫秒。重复表中生成 128 个词元的请求时，Rust 用 508.6 毫秒，KVLang 用 616.3 毫秒。

## 从分片权重生成 Qwen2 和 Llama 的读写码输入

两个蒸馏模型的原始权重都分成两个 safetensors 文件。发布时按索引读取 bfloat16 张量，矩阵转为 Q8_0，归一化系数与注意力偏置转为 `float32`。表中按显存中的权重总字节数升序排列，不含会话缓存和中间张量。

| 模型 | 源张量数 | 权重键数 | 词表大小 | 权重总字节数 |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-R1-Distill-Qwen-7B | 339 | 9 | 152064 | 8,092,571,648 |
| DeepSeek-R1-Distill-Llama-8B | 291 | 8 | 128256 | 8,532,934,656 |

Qwen-7B 沿用 Qwen2 的层结构，保留注意力偏置，门投影和上投影分别绑定。Llama 没有这项偏置，`_project` 也少一个读参。

在 RTX 2060 上，以 CPU 上独立执行相同量化的 Transformers 为参照，Qwen-7B 的 236 个生成位置、Llama-8B 的 237 个生成位置逐个相同。deepx-infer 的装载器目前不接受这两套分片。

量化会影响预测。另取八种提示，固定每一步的输入前缀，与未量化的原始权重比较，Qwen-7B 有 85/85 个位置选择相同，Llama-8B 有 82/85 个。两者首词分数排名前五的词元集合分别重合 39/40 和 38/40。

## 用 KVLang 表达 Llama 的前向计算

DeepSeek-R1-Distill-Llama-8B 使用 32 层、32 个查询头和 8 个键值头。词嵌入和词表投影各有一份权重。每个注意力头宽 128，旋转位置编码按 Llama 3 的规则调整不同频率。这里按 32 个权重一组表示矩阵，缩放因子和量化值一起占 34 字节。归一化向量保留 `float32`。

```kv
lib deepx/models/llama {
    def Weights/ {
        embedding:[128256,128,34]uint8
        classifier:[128256,128,34]uint8
        scales:[65,4096]float32
        projection:[32,6144,128,34]uint8
        attention:[32,4096,128,34]uint8
        gate:[32,14336,128,34]uint8
        expansion:[32,14336,128,34]uint8
        contraction:[32,4096,448,34]uint8
    }

    def Activations/ {
        hidden:[32,4096]float32
        normalized:[32,4096]float32
        projected:[32,6144]float32
        query:[32,32,128]float32
        context:[32,4096]float32
        residual:[32,4096]float32
        product:[32,14336]float32
        output:[4096]float32
    }

    def forward(
        *deepx/models/llama/Weights/ #weights,
        *[512]int64 #tokens, *int64 #position, *int64 #rows
    ) -> (
        inplace *[32,2,512,8,128]float32 #cache,
        inplace *deepx/models/llama/Activations/ #state, optional *[128256]float32 #scores
    ) {
        llama/_embedding((*weights)/embedding, *tokens, *position, *rows) -> (*state)/hidden
        layer:int64 = 0
        while (layer < 32) {
            llama/_attention_norm((*weights)/scales, layer, *rows, (*state)/hidden) -> (*state)/normalized
            llama/_project((*weights)/projection, layer, *rows, (*state)/normalized) -> (*state)/projected
            llama/_rotary((*state)/projected, layer, *position, *rows) -> (*state)/query, *cache
            llama/_attention((*state)/query, *cache, layer, *position, *rows) -> (*state)/context
            llama/_attention_residual((*weights)/attention, layer, *rows, (*state)/context, (*state)/hidden) -> (*state)/residual
            llama/_feedforward_norm((*weights)/scales, layer, *rows, (*state)/residual) -> (*state)/normalized
            llama/_silu_product((*weights)/gate, (*weights)/expansion, layer, *rows, (*state)/normalized) -> (*state)/product
            llama/_feedforward_residual((*weights)/contraction, layer, *rows, (*state)/product, (*state)/residual) -> (*state)/hidden
            layer = layer + 1
        }
        if (!isnullptr(scores)) {
            llama/_final_norm((*weights)/scales, *rows, (*state)/hidden) -> (*state)/output
            llama/_scores((*weights)/classifier, (*state)/output) -> *scores
        }
    }
}
```

## 用 DFlash2 给 Qwen3-8B 提供候选词元

`update` 取 Qwen3-8B 第 2、10、18、26、34 层的输入，按层拼接后写入草稿模型自己的注意力缓存。层号从 0 开始。下面用 512 个位置展示缓存的形状。

`propose` 从一个已确定的词元和七个遮蔽位置出发，经五层双向注意力与前馈计算，复用 Qwen3-8B 的词嵌入和词表投影。每个位置先保留 16 个候选，再按前一个词元选出下一个。目标模型逐位验证这七个预测，遇到第一个分歧就采用目标模型的结果，余下候选作废。

```kv
lib deepx/models/dflash2 {
    def Weights/ {
        fusion:[4096,20480]uint16
        scales:[12,4096]uint16
        projection:[5,6144,4096]uint16
        headscales:[5,2,128]uint16
        attention:[5,4096,4096]uint16
        expansion:[5,2,12288,4096]uint16
        contraction:[5,4096,12288]uint16
        coefficients:[5,2,1024,4096]uint16
        shifts:[5,2,2,2,4096]uint16
        selection:[256,4096]uint16
        transitions:[2,151936,256]uint16
    }

    def Buffers/ {
        cache:[5,2,512,8,128]float32
        hidden:[32,4096]float32
        normalized:[32,4096]float32
        projected:[32,6144]float32
        query:[32,32,128]float32
        coefficients:[8,2,2,256]float32
        mixed:[32,4096]float32
        context:[32,4096]float32
        product:[8,12288]float32
        update:[8,4096]float32
        output:[8,4096]float32
        scores:[8,151936]float32
        selection:[8,256]float32
        shortlist:[7,149,16]uint64
        finalists:[7,16]uint64
    }

    def update(
        *deepx/models/dflash2/Weights/ #weights,
        *[32,20480]float32 #features, *int64 #position, *int64 #rows
    ) -> (inplace *deepx/models/dflash2/Buffers/ #state) {
        dflash2/_fusion((*weights)/fusion, *rows, *features) -> (*state)/hidden
        dflash2/_normalize((*weights)/scales, 11, *rows, (*state)/hidden) -> (*state)/normalized
        layer:int64 = 0
        while (layer < 5) {
            dflash2/_history((*weights)/projection, layer, *rows, (*state)/normalized) -> (*state)/projected
            dflash2/_cache((*weights)/headscales, (*state)/projected, layer, *position, *rows) -> (*state)/cache
            layer = layer + 1
        }
    }

    def propose(
        *deepx/models/dflash2/Weights/ #weights,
        *[151936,128,34]uint8 #embedding, *[151936,128,34]uint8 #classifier,
        *int64 #anchor, *int64 #position, *int64 #begin
    ) -> (inplace *deepx/models/dflash2/Buffers/ #state, inplace *[512]int64 #sequence) {
        dflash2/_mask(*anchor) -> masked:[512]int64
        qwen3/_embedding(*embedding, masked, 0, 8) -> (*state)/hidden
        phase:int64 = 0
        while (phase < 10) {
            layer:int64 = phase ÷ 2
            dflash2/_normalize((*weights)/scales, phase, 8, (*state)/hidden) -> (*state)/normalized
            dflash2/_coefficients((*weights)/coefficients, phase, (*state)/normalized) -> (*state)/coefficients
            dflash2/_mix((*weights)/shifts, phase, (*state)/normalized, (*state)/coefficients) -> (*state)/mixed
            if (phase % 2 == 0) {
                dflash2/_project((*weights)/projection, layer, (*state)/mixed) -> (*state)/projected
                dflash2/_rotary((*weights)/headscales, (*state)/projected, layer, *position) -> (*state)/query, (*state)/cache
                dflash2/_attention((*state)/query, (*state)/cache, layer, *begin, *position) -> (*state)/context
                dflash2/_output((*weights)/attention, layer, (*state)/context) -> (*state)/update
            } else {
                dflash2/_silu_product((*weights)/expansion, layer, (*state)/mixed) -> (*state)/product
                dflash2/_down((*weights)/contraction, layer, (*state)/product) -> (*state)/update
            }
            dflash2/_residual((*weights)/shifts, phase, (*state)/update, (*state)/coefficients) -> (*state)/hidden
            phase = phase + 1
        }
        dflash2/_final_norm((*weights)/scales, (*state)/hidden) -> (*state)/output
        dflash2/_selection((*weights)/selection, (*state)/output) -> (*state)/selection
        qwen3/_verify_scores(*classifier, (*state)/output) -> (*state)/scores
        dflash2/_shortlist((*state)/scores) -> (*state)/shortlist
        dflash2/_merge((*state)/shortlist) -> (*state)/finalists
        dflash2/_choose((*weights)/transitions, (*state)/scores, (*state)/selection, (*state)/finalists, *position) -> *sequence
    }
}
```

### 会话如何校验候选

会话在显存中保留各层的键值缓存和每个位置的末层输出。以 Qwen3-8B 的 512 个位置为例，后者是一个 `[512,4096]float32` 的 compactarray，占 8 MiB。会话位置只推进到已确认的前缀。复制会话时，这两份数据在显存中一起复制，两个会话随后可以独立续写和释放。

再次提交相同前缀时，可以从末层输出重新计算归一化、词表投影和采样。温度、随机种子、重复惩罚和格式约束都按本次请求执行。随机数按输出位置取用。遇到第一个分歧就保留目标模型选出的词元，后面的旧位置失效，从分歧处继续做前向计算。

Qwen3-8B 在 RTX 2060 上回答“用中文简要解释为什么月亮有圆缺。”，关闭思考，使用 23 个输入词元和 64 个输出词元。权重已在显存中，执行进程常驻。下表按生成总耗时升序排列，数值是预热后三次运行的中位数，包含首词元。六种配置得到的 64 个词元逐一相同。

| 候选来源 | 实际运行的草稿模型轮数 | 首词元（毫秒） | 生成总耗时（毫秒） |
| --- | ---: | ---: | ---: |
| 完整历史，每次校验 4 个位置 | 0 | 8.9 | 84.5 |
| 完整历史，每次校验 8 个位置 | 0 | 15.8 | 97.6 |
| 已装载草稿模型，关闭预测 | 0 | 291.4 | 2346.5 |
| 只装载目标模型，普通解码 | 0 | 294.4 | 2373.1 |
| DFlash2，平均每轮至少提交 5 个词元才继续预测 | 1 | 304.7 | 2463.3 |
| DFlash2，每轮都尝试预测 | 37 | 304.0 | 5416.5 |

这次提问中，持续预测只命中了 259 个候选中的 20 个。设置每轮最低提交量后，第一轮只提交了 2 个词元，后续切回普通解码。完整命中历史的两行只衡量同一会话重放，首次请求需要单独测量。

## 一.deepx概述
deepx一种以统一存算面为底座的深度学习计算框架,模型函数可以通过简单的数学形式进行表达为计算图，计算图可以写入到统一存算面的存储空间，被统一存算面的调度执行器自动执行，你也可以按照统一存算面的协议，实现自己的执行器，例如dataloader的数据处理执行器是训练用户必须自己实现的。

## 二.前端与统一存算面

deepx可以划分为前端与统一存算面（中端与后端），分别是为

+ 前端
  * 模型表达api
  * 统一存算面sdk
+ 统一存算面
  中端：编译替换调度层。对数学表达式进行等价编译替换，以匹配最优的后端kernel。
  后端：执行器层：遵守严格的进程间与代码组件的隔离，以保证分工明确，架构长久稳定。

### 前端-模型表达侧
  面向算法工程师、用接近数学的表达方式，设计其数学计算过程。只表示为单线程的简洁数学表达过程。不容许涉及复杂的device类型、分布式概念等。
  tensor相关的函数表达式，和pytorch/numpy的api风格接近
  deepx前端会输出计算图的IR序列,传递给统一存算面

### 前端-统一存算面sdk
  面向算法和infra工程师，可以通过deepx存算协议标准，实现自己的调度器、执行器。
  dataloader程序负责向存算面注册新的input tensor序列，因此依赖deepx sdk

### 统一存算面：通过统一的kv寻址空间，组织分散的gpu算力与tensor。

统一存算面可以被看作一个原生的分布式tensor计算解释器。
统一存算面把分布式的gpu集群，抽象为统一的计算与存储平面，具体而言，就是存储了tensor元信息、计算图。但存算面本身，目前只利用了redis的kv功能。tensor的真正存储依然在gpu显存、内存、磁盘上，真正的计算，也是由执行器进程通过gpu/cpu去进行计算。但统一存算面的作用在于，抽象了tensor相关的计算图与存储表示，为tensor编程，开辟了新的上层表达语言，从而可以完全和复杂的底层工程代码隔离。


  + 统一寻址空间
    * 当前采用redis存储tensor元信息，配合heap进程，负责管理堆tensor的生命周期。
    
  + 调度层：编译替换与分布式调度层：注册了多轮不同类型的IR编译器，实现等价替换，可以以插件的形式增加自定义能力如定制kvcache，实现对计算图进行局部替换，获得新的能力。
    * 算子注册： 收集当前已就绪的执行器的算子列表,收集算子时耗和存储占用信息。计算图编译器优化器:fusion算子，计算图节点消除,自动生成tensor拆分并行的计算子图并替代原节点
    * 反向传播推导引擎：深度学习模型，如pytorch框架，通常只需要定义模型前向过程，反向的计算图是通过pytorch自动实现的。deepx同理。
    * 执行调度器：负责数据并行，流水线并行(前向反向并行)，模型并行

  + 执行器层：绑定具体的加速硬件，实现真正的tensor的储存、计算、网络通信，大规模并行化。
      * heap-cuda：实现了nv平台的tensor生命周期管理，是统一寻址空间中的tensor的具体实现。
      当我们在统一寻址空间删除一个key对应的tensor，实际的tensor会通过heap-cuda进程进行删除，创建同理。
      heap管理的tensor，通常是持久的权重，可能被很多个不同进程访问，。
      相对应的，随着函数执行完毕自动回收的中间变量tensor，可以被称之为stacktensor，这些tensor交给op进程自行管理。
      * op-cuda:实现了nv平台的常用基础算子。[cuda](docs/executor/op-mem-cuda/list.md)

## 三.deepx T程序与cpu程序

为了把gpu上的tensor计算过程，区别于传统cpu上的程序，我们为tensor的分布式计算，定义一个新概念————T程序

概念比较

|cpu程序| T程序 |
|---|---|
|数据区、代码区|kv存储管理|
|上层程序设:func和struct| deepxIR和tensor|
|cpu执行底层机器码/字节码| deepx执行器执行deepxIR|
|存储-堆 |kv存储tensor元信息，heap管理gpu、内存上的tensordata| 
|线程栈|计算进程自行管理|


 ### 官方文档
 
 [https://deepx.array2d.com](https://deepx.array2d.com)

商业支持：lipeng@mirrorsoft.cn

###  开源协议
本项目采用**Apache License 2.0**协议

- 允许商用和修改分发
- 需保留版权声明
- 修改文件需在头注释说明变更
- 不提供任何明示担保

完整协议见：[LICENSE](LICENSE)
