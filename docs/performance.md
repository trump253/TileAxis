# SM86 性能分析与优化记录

主机为 qwen38，GPU0 RTX 3090，驱动 570.172.08，CUDA Toolkit 12.8，LLVM/MLIR 22.1.0。下列 B5/P1 延迟是同一 CUDA Graph 内的稳态对照。Qwen 端到端数据另外包含 host 提交，计时域不同。原始九组样本、首次同步调用和精度随仓库保存。[GPU 基准](../bench/results/sm86.jsonl) · [NibbleLinear 四路对照](https://github.com/trump253/NibbleLinear/blob/main/docs/A3.md)

## Softmax · 从 CTA 通用归约到单 warp

4096×128 的 FP32 Softmax 每 CTA 一行，恰好 32 个线程。优化前后输入 gpu.mlir 相同。现有上游 lowering 支持跨 warp 合并，生成的 PTX 保留了共享内存与 CTA 同步。B3 用已证明的 block size 和 uniform 条件将两次归约各降为五轮 XOR shuffle。除比较生成指令外，还用 Nsight Compute 2025.1.1 各抓取一次真实 launch。表中“每 CTA 指令”是设备执行的 warp 指令总数除以 4096，单位与 PTX 静态计数不同。[重放该 Pass](B3.md) · [计数器采样](../bench/results/softmax-ncu.csv)

|指标|默认 lowering|启用 B3|来源|
|---|---:|---:|---|
|shfl.sync / bar.sync|40 / 4|10 / 0|PTX 中静态出现次数|
|寄存器 / 线程|30|22|NCU 和 cuobjdump|
|静态共享内存 B / CTA|256|0|NCU 和 cuobjdump|
|实际执行的 warp 指令|1,105,920|536,576|smsp__inst_executed.sum|
|每 CTA 执行的 warp 指令|270|131|以上计数除以 grid.x|
|独立两轮中位数 µs|6.83 / 6.86|4.39 / 4.46|CUDA Graph，约 1.54–1.56×|

时延来自未挂 profiler 的 benchmark；指令数来自独立 profiler 运行。指令数约减半，而延迟约降低 35%，后者还包含其余算术、全局访存和启动开销。这些数据可以支持“在固定形状上减少动态指令及共享内存”的表述。原生 Torch Softmax 同形状为 3.56–3.59 µs。

```bash
cd /root/TileAxis
ncu --csv --page raw --kernel-name 'regex:^softmax$' --launch-count 2 \
  --metrics smsp__inst_executed.sum,launch__registers_per_thread,launch__shared_mem_per_block_static \
  python - <<'PYTHON'
import torch
from examples.kernels import softmax
x = torch.randn(4096,128,device='cuda')
for opt in (False, True):
    softmax.compile(x,optimize=opt)(x)
    torch.cuda.synchronize()
PYTHON
```

## GEMM · 两种不同粒度的累加

FP16 256³ GEMM、FP32 输出。SIMT 的 128 线程 CTA 计算 128 个输出，每个输出独立遍历 K。WMMA 用一个 32 线程 CTA 计算 16×16 个输出，CUBIN 中确认 HMMA.16816.F32。cuobjdump 报每线程寄存器 38 → 120，静态共享内存两边均为 0。寄存器用量增加后，这个形状仍从 19.12–19.14 降到 4.10–4.13 µs；相同数据上的 cuBLAS 为 3.70–3.73 µs。当前测量能说明 schedule 及硬件映射整体有效，无法仅凭寄存器用量判断占用率或剩余差距的来源。[从 dot 到实际硬件指令](B4.md)

## Vector Add 与端到端量化投影

P1 的 4096×128 FP32 Vector Add 从 5.012 降为 4.556 µs。每线程一次处理四项，块数也相应降为四分之一；PTX 中两个 ld.global.v4.b32 与一个 st.global.v4.b32 可直接复查。对齐和尾部约束决定是否可用该路径。[P1 反例与复现](P1.md)

P2 把 W4 解包写入 16×16 的共享内存 tile 并在同一生成 kernel 内计算 dot。Qwen MLP 中三处命中，生成后端 373.72 µs，手写 CUDA 242.70 µs。当前适配器把 FP32 输出另转为 FP16，使峰值多 192 KiB。这里的收益是相同 FX 图能替换可运行的生成后端，延迟对照支持继续以手写实现为默认。[P2 图到设备代码](P2.md)

对该 MLP 另做了外层 CUDA Graph 对照。在每个后端都成功改写三次的条件下，正序和逆序重放测得手写 239.97 / 241.95 µs、生成 142.36 / 142.32 µs。两次都翻转了常规调用的快慢次序。固定形状、固定地址的设备重放与逐次 Python 调用应分别报告。[完整复现命令](P2.md) · [重放样本](../bench/results/qwen-graph.jsonl)
