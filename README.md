# TileAxis — 基于 MLIR 的 GPU Tile 算子编译器

用 Python 函数描述 tile 上的数值计算，查看 typed SSA、GPU/LLVM dialect、LLVM IR、PTX 及真实 GPU 输出。测试硬件为 RTX 3090 SM86。

```bash
# 使用独立前缀，主机 Python 提供 torch 及 cuda-bindings
export TILEAXIS_SDK="$HOME/.cache/tileaxis-tools/mlir22"
micromamba create -y -p "$TILEAXIS_SDK" -c conda-forge python=3.12 mlir=22.1.0 mlir-python-bindings=22.1.0 llvm-tools=22.1.0 llvmdev=22.1.0
cd ~/TileAxis
python -m examples.verify
```

[B1 前端、映射和运行时](docs/B1.md) · [Apache-2.0](LICENSE)
