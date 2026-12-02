# TileAxis — 基于 MLIR 的 GPU Tile 算子编译器

输入一段 Python 数值表达式，TileAxis 从 AST 推导带形状和 dtype 的 SSA，决定一个 CTA 和 lane 负责哪些元素，生成 GPU/Vector MLIR，经 LLVM、PTX 和 ptxas 得到 CUBIN，最后在 PyTorch 当前 CUDA stream 上执行。已经在 RTX 3090（SM86）验证 Vector Add、RMSNorm、稳定 Softmax、FP16 输入 / FP32 累加 GEMM，以及连接 NibbleLinear 的 INT4 权重投影。

```mermaid
flowchart LR
  DSL[Python 函数] --> SSA[Tile SSA]
  SSA --> GPU[GPU / Vector MLIR]
  GPU --> PASS[C++ 单 warp 归约 Pass]
  PASS --> LLVM[NVVM / LLVM]
  LLVM --> PTX[PTX → CUBIN]
  PTX --> RUN[CUDA Driver]
```

## 在 qwen38 构建和验证

主机 Python 3.12 提供 PyTorch 2.11.0+cu128、cuda-bindings 12.x 和 Triton 3.6.0；CUDA Toolkit 12.8 提供 ptxas 和 cuobjdump。MLIR 的命令行工具、Python bindings、C++ headers 和库来自同一个 LLVM 22.1.0 SDK。主机 Python 调用它时使用独立进程，可沿用机器上已工作的 Torch 环境。使用现有 checkout 时直接从 cmake 步骤开始。

```bash
# 首次获取
git clone https://github.com/trump253/TileAxis.git
cd TileAxis
export TILEAXIS_SDK="$HOME/.cache/tileaxis-tools/mlir22"
# 只在新机器上建立独立前缀
micromamba create -y -p "$TILEAXIS_SDK" -c conda-forge python=3.12 mlir=22.1.0 mlir-python-bindings=22.1.0 llvm-tools=22.1.0 llvmdev=22.1.0
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="$TILEAXIS_SDK"
cmake --build build
python -m examples.verify
python -m bench.benchmark --rows 4096 --cols 128 --matrix 256
```

最短的一次前向可以同时拿到产物目录。下例先检查数值，再打印 PTX 的来源。

```python
import torch
from examples.kernels import softmax

x = torch.randn(4096, 128, device="cuda")
exe = softmax.compile(x)
torch.testing.assert_close(exe(x), torch.softmax(x, -1), rtol=2e-5, atol=2e-6)
print(exe.directory)
```

打开该目录，按 `tile.ir → gpu.mlir → optimized.mlir → device.mlir → kernel.ll → kernel.ptx` 顺序读，最后用 `cuobjdump --dump-sass kernel.cubin` 看实际指令。`optimize=False` 生成基线，此时直接从 gpu.mlir 降级。磁盘缓存默认为 ~/.cache/tileaxis，可用 TILEAXIS_CACHE 指定新目录重做首次编译。

## 阶段与学习入口

|阶段／提交|跟读一条真实数据路径|可核对的验收结果|
|---|---|---|
|[B1 · 从 AST 到 CUDA Driver](docs/B1.md) · cf56865|跟踪长度 1031 的最后一个有效元素，区分 Tile SSA、MLIR 与真实地址|非整除输入逐位一致，比较同一加法的 Triton TTIR/TTGIR|
|[B2 · 两种行归约](docs/B2.md) · d3afe23|跟踪 127 列的最后一个 lane，检查 max 和 sum 如何处理尾部|RMSNorm 和 Softmax 在 1、127、1024 列通过参考|
|[B3 · C++ MLIR Pass](docs/B3.md) · 635028f|从 uniform all_reduce 追到 shuffle，亲手用 64 线程负例检查合法性|两次单 warp 归约消除 4 处静态 bar.sync|
|[B4 · 两种 GEMM schedule](docs/B4.md) · 1bf7fea|从 16×16 输出块追到 WMMA fragment，再看 CUBIN 反汇编|对齐输入出现 HMMA.16816.F32，非整除输入走 SIMT|
|[B5 · 四路性能验收](docs/B5.md) · 07fcc27|分别读取首次同步调用、九组稳态采样与误差|两轮空缓存，对照本项目基线、优化、Triton 和 Torch/cuBLAS|
|[P1 · 对齐向量访存](docs/P1.md) · 5f3138b|比较相同 shape、不同首地址对齐的连续 tensor|FP32 Vector Add 当次从 5.012 降至 4.556 µs|
|[P2 · INT4 解包与 dot](docs/P2.md) · 09335e8|从 Qwen 投影追到共享内存中的权重 tile|三次真实 FX 改写，SM86 CUBIN 与同权重参考通过|
|[P3 · RISC-V 向量后端实验](docs/P3.md) · 06ee84a|复用相同前端与向量计算体，跟踪最后三个元素的 mask|两种 VLEN 下 QEMU 仿真通过，保留 ELF 和汇编生成方法|

## 从性能数据开始阅读

RTX 3090，FP32[4096,128] Softmax 的单 warp 归约 Pass 将两轮稳态从 6.83/6.86 µs 降至 4.39/4.46 µs。Nsight Compute 对同一 grid 的独立测量显示每 CTA 执行的 warp 指令从 270 降到 131，静态共享内存从 256 B 降到 0。256 方阵 GEMM 从 SIMT 的约 19.1 µs 降至 WMMA 的约 4.1 µs，cuBLAS 对照约 3.7 µs。各项优化有独立的适用条件、误差和复现命令。[性能与优化记录](docs/performance.md) · [原始采样](bench/results/sm86.jsonl)

本项目参考 MiniTriton a4c5aa0 的设备模块提取与 lowering 顺序，自行实现前端、映射、C++ Pass 和 Driver 封装。P2 对接 NibbleLinear 的 MIT 量化格式，P3 阅读 spine-triton 的 RISC-V 编译流程。参考归属和差异记录在相应阶段文档。[MiniTriton 源码导读](docs/B1.md) · [NibbleLinear](https://github.com/trump253/NibbleLinear) · [本项目许可](LICENSE)
