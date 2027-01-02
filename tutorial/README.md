# DeepX 教程

前四课用同一个 [2 → 4 → 1 感知机](../lib/model/mlp/)和[样本](mlp.kv)。先算一次预测，再求每个参数的梯度，更新参数，最后在 GPU 上重算初始预测。第五课换成真实语言模型。

| 课次 | 源码 | 核对结果 |
| --- | --- | --- |
| 01 | [CPU 前向](01-forward.kv) | 预测值 `10.5` |
| 02 | [生成反向函数](02-backward.kv) | 损失 `40.5`，对预测值的导数为 `9`，共 17 个参数梯度 |
| 03 | [训练](03-train.kv) | 8 步后预测约为 `2.16733` |
| 04 | [CUDA 前向](04-cuda.kv) | 初始预测仍为 `10.5` |
| 05 | [语言模型推理](05-inference.md) | 比较首次生成与复用历史后的词元 |

## 准备

在 DeepX 根目录使用 Bash 或 Zsh。相邻目录放 [KVLang](https://github.com/array2d/kvlang/tree/feat/676) 和 [KVSpace](https://github.com/array2d/kvspace/tree/v0.3.47)。按 [KVLang 构建说明](https://github.com/array2d/kvlang/blob/feat/676/README_CN.md) 准备依赖。构建时指定 DeepX 的 `lib/`，让宿主能找到模型格式读写码。其中的量化代码需要支持 `_Float16` 的 C 编译器。

```bash
make -C ../kvlang runtimec3 KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
```

前三课只用 CPU。先登记读写码和普通函数，再运行 `tutorial/differentiate` 生成反向函数。kvlanglayout 会检查调用目标，所以第三课要在生成成功后登记。三个数值示例各自从初始样本开始。

加载权重、前向和反向计算都用 `def _assert(R bool #condition) -> ()` 检查前置条件。遇到 `[assertion-failed]` 时，按报错的函数和指令位置核对张量的类型、维数和各轴长度。自动求导要求前向函数的主输出为 `W`，每条正常返回路径都要写入。

```bash
directory=$(mktemp -d)
space="shm://$directory/library"
tools=../kvlang/bin
kernels=../kvlang/rwkernel
"$tools/rwkernellayout" "$space" clang \
  "$kernels"/{_assert,_copy,cuda/_h2d,stdio/{_write,_writeerror},ndarray/{_at,_set,_fill,_copy,_numel,_shape,_reinterpret,_reshape},networld/fs/_read}.c \
  "$kernels"/{string/{_encode,_cmp,_len,_formatint,_find,_concat,_slice},struct/_new,map/_new,kvspace/{_listlen,_listat},kvlang/{_resolvekey,_function,_layout}}.c \
  lib/safetensors/_tensor.c
for source in ../kvlang/stdlib/stdio/print.kv ../kvlang/stdlib/print.kv lib/linear.kv lib/model/mlp/{loader,forward}.kv lib/train/{loss,optimizer,differentiate}.kv lib/model/mlp/backward.kv tutorial/{mlp,01-forward,02-backward}.kv
do
  "$tools/kvlanglayout" "$source" "$space" >/dev/null
done
"$tools/kvlang" run "$space" /lib/tutorial/differentiate
"$tools/kvlanglayout" tutorial/03-train.kv "$space" >/dev/null
"$tools/kvlang" run "$space" /lib/tutorial/forward
"$tools/kvlang" run "$space" /lib/tutorial/backward
"$tools/kvlang" run "$space" /lib/tutorial/train
```

也可以从 Safetensors 文件加载权重。[加载器](../lib/model/mlp/loader.kv)的 `locate` 在宿主读取文件头，把类型、形状、偏移与长度写入键组。`load` 按索引读取四个 `F64` 张量，分别为 `hidden_weight[4,2]`、`hidden_bias[4]`、`output_weight[1,4]`、`output_bias[1]`。矩阵的两个维度都要匹配。将结果键组传给前向函数即可。

## 01 前向

打开 [forward](../lib/model/mlp/forward.kv)。两个[线性层](../lib/linear.kv)之间有一次 ReLU，把负数置零。输入 `[1, -2]` 经第一层得到 `[1, -1, -3, 3]`，激活后为 `[1, 0, 0, 3]`。第二层算出 `1×1 + 0×(−1) + 0×2 + 3×3 + 0.5 = 10.5`。

```kv
prediction:[1]float64, _ = deepx/model/mlp/forward(sample/weights/, sample/input)
```

`sample/weights/` 是一组权重键。最后一个写参用 `_` 占位，表示这次没有绑定可选的激活值输出。

## 02 从前向函数生成反向函数

[第二课](02-backward.kv)把函数名传给[求导函数](../lib/train/differentiate.kv)。名字使用完整调用路径，省去 `/lib/`。

```kv
def differentiate() -> (/lib/) {
    deepx/train/differentiate("deepx/model/mlp/forward") -> (/lib/, model:[]char/utf32)
    deepx/train/differentiate("deepx/train/half_squared_error") -> (/lib/, objective:[]char/utf32)
    println(model)
    println(objective)
}
```

`kvlang/_function` 读取参数、带类型的指令和源码位置。DeepX 按写入顺序区分同名值，逆序累加每次使用产生的梯度，再用 `kvlang/_layout` 登记两个普通函数。`kvlang run` 绑定入口的 `/lib/`，每一层调用都显式传入同一个写参。此时还没有输入样本。成功时返回下列调用名，修改前向或损失定义后需要重新求导。

```text
derivative/deepx/model/mlp/forward
derivative/deepx/train/half_squared_error
```

反向函数沿用原读参，在末尾增加与主输出同类型的上游梯度。它按读参顺序写出各自的梯度，跳过整数索引。对感知机，写参分别是权重梯度组和两个输入的梯度。反向计算会重算需要的隐藏层激活值，求导过程无需运行前向。

一个权重只被线性层使用一次时，反向函数将该层的梯度直接写入最终键。多次使用同一权重时，先分别求梯度，再相加。ReLU 可以沿用只供它使用的临时数组。如果之前的计算还需要旧值，就为激活结果另开数组。

当前支持 `float64` 标量四则运算、取负、赋值、数组取元素、线性层和 ReLU。向量和矩阵可以在调用时确定形状。多次读取同一元素时，梯度在原位置相加。嵌套权重沿用原成员路径。可选的第二个输出按未绑定处理。依赖样本的分支、循环和缺少求导规则的调用会返回诊断，包含函数名和相关指令位置。

### 手算核对

`tutorial/backward` 将可选输出绑定到 `activation:[]float64`，供[手写反向函数](../lib/model/mlp/backward.kv)使用。训练只调用自动生成的反向函数。

令输入为 `x`，激活值为 `h`，输出层权重为 `v`，预测为 `ŷ`，目标为 `y`。[损失函数](../lib/train/loss.kv)计算 `L = (ŷ − y)² / 2`。本例 `δ = ŷ − y = 9`。

- 输出层第 i 个权重的梯度是 `δ × h[i]`，输出偏置的梯度是 `δ`。
- 当 `h[i] > 0` 时，令 `s = δ × v[i]`。否则 `s = 0`，包括 ReLU 正好在零点的情况。
- 隐藏层第 i 行第 j 个权重的梯度是 `s × x[j]`，该行偏置的梯度是 `s`。

第一行打印损失和 δ。中间四行按隐藏单元顺序打印两个输入权重的梯度、隐藏偏置的梯度和对应输出权重的梯度。末行打印输出偏置的梯度。

```text
40.5 9.0
9.0 -18.0 9.0 9.0
0.0 -0.0 0.0 0.0
0.0 -0.0 0.0 0.0
27.0 -54.0 27.0 27.0
9.0
```

## 03 更新权重

[第三课](03-train.kv)连续使用同一个样本。每步先用同一份权重完成前向和反向，再执行[梯度下降](../lib/train/optimizer.kv)。布局器从训练步骤推导原键的读写契约。调用时 `sample/weights/` 只占一个写参数位。

```kv
tutorial/step(sample/input, sample/target, 0.005) -> (sample/weights/, loss:float64)
```

步号从 0 开始。每行损失属于本次更新前的权重。步号 7 对应的损失约为 `0.400221`，第 8 次更新后的预测为 `2.1673321936169243`，据此算得损失约为 `0.222666`。这组数值用来核对梯度和更新顺序。

同一份权重也能先用第四课的 `tutorial/cuda_predict` 预测，再调用 `tutorial/update_from_prediction`。预测与反向之间保持输入和权重不变。GPU 只回传预测值，CPU 用原权重重算反向所需的激活值，最后更新权重。

## 04 CUDA 前向

需要带 NVIDIA GPU 的 Linux 主机、[KVLang CUDA 运行环境](https://github.com/array2d/kvlang/blob/feat/676/tutorial/README.md#cuda) 和 TileLang。先在终端一发布程序并显式启动显存持有进程。

```bash
make -C ../kvlang rwkernelcuda KVLANG_CUDA=ON KVSPACE_SRC="$PWD/../kvspace" KVLANG_RWKERNEL_DIRECTORIES="$PWD/lib"
directory=$(mktemp -d)
python3 -B rwkernel/tool/tilelang_forward.py --publish "$directory/mlp"
../kvlang/bin/kvlang holder "shm://$directory/mlp/space"
```

TileLang 按模型形状生成独立的 `.cu` 文件。`rwkernellayout` 读取首行 `// def` 声明并将源码登记到 KVSpace，随后生成器清除临时文件。`rwkernelcuda` 委托 `nvcc` 编译并发布。

`deepx/model/mlp/forward` 读入权重组和输入两个键。组合两层线性变换与一次激活的读写码需要五个数组键。`deepx/slots/forward` 把原键分别传给推理或训练算子。以宽度 4 的推理算子为例，在 `/lib/deepx/model/mlp/_forward/_linear_relu_linear2x4x1/` 下可查看独立的 `.param/`、`.src/<架构>/cuda/`、`.src/<架构>/tilelang/` 和发布后的 `.isa`。`_forward/` 负责分组，`_forward` 调用名留给与原函数签名等价的实现。

终端二也进入 DeepX 根目录，执行 `read -r store`，粘贴终端一 `holder ready` 后面的完整地址并回车。

```bash
../kvlang/bin/kvlang run "$store" /lib/tutorial/cuda_forward
```

[第四课](04-cuda.kv)把输入和[四个权重数组](../lib/model/mlp/loader.kv)传入显存，连续执行两次线性变换和中间的激活，最后用 `cuda/_d2h` 回传一个 `float64`。发布进程已经退出，可重复运行最后一条命令。完成后在终端一按 Ctrl+C 停止持有进程。

## 验收

[测试](test.py)覆盖 4 个隐藏单元的 16 种开关组合，逐个用中心差分检查 17 个参数，再核对原键更新。ReLU 在零点不可导，另用四个输入都为零的例子验证约定。此时只有输出偏置的梯度非零。

默认用 CPU 解释执行，训练本身只调用 KVLang。测试可叠加以下选项。

- `--cuda` 需要第四课的环境、NumPy 和 PyTorch。对同一批 260 组输入，检验逐层、局部融合和整段融合的结果，另检查跨进程恢复和更改实现后的失效行为。整段融合根据可选写参的绑定，选择只返回预测值或同时返回激活值的读写码。混合训练逐步与 CPU 对照 8 个损失、136 个参数值和最终预测，绝对与相对误差容限均为 `1e-12`。
- `--layouts` 需要构建 `rwkernelcuda`，检查[语言模型布局](05-inference.md#先检查布局)，无需显卡和权重。
- `--nvprof /usr/local/cuda-12.6/bin/nvprof` 用同一份权重核对四种执行计划。每次上传 5 个数组共 152 字节。设备时间仅统计读写码的运行，不含传输和宿主调度。`kvlang holder --statistics` 单独报告实际分配容量峰值。
- `--pytorch` 用 PyTorch 的 CPU 自动求导独立计算 65 组参考结果，逐项核对预测、损失、130 个输入梯度、1,105 个参数梯度及更新。参考梯度只用于比较。
- `--v9` 需要另行构建 `v9`，检查编译产物、复跑前三课并对比整条损失曲线。

按启动次数、有效张量峰值升序排列。仅在验证激活值时额外下载 32 字节。

| 执行计划 | 启动次数 | 有效张量峰值（字节） | 下载（字节） |
| --- | ---: | ---: | ---: |
| 整段融合，预测 | 1 | 160 | 8 |
| 整段融合，预测和激活 | 1 | 192 | 40 |
| 首层和激活融合 | 2 | 192 | 8 |
| 逐层执行 | 3 | 224 | 8 |

```bash
python3 -B tutorial/test.py
python3 -B tutorial/test.py --v9
python3 -B tutorial/test.py --v9 --pytorch
python3 -B tutorial/test.py --v9 --pytorch --cuda --layouts
```

下一课查看[语言模型的权重、会话和历史复用](05-inference.md)。
