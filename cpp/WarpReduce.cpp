// SPDX-License-Identifier: Apache-2.0
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {
struct SingleWarpReduce : OpRewritePattern<gpu::AllReduceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(gpu::AllReduceOp op, PatternRewriter &rw) const override {
    auto kernel = op->getParentOfType<gpu::GPUFuncOp>();
    if (!kernel || !op.getUniform() || !op.getType().isF32() || !op.getBody().empty())
      return failure();
    auto block = kernel.getKnownBlockSize();
    if (!block || *block != ArrayRef<int32_t>({32, 1, 1}))
      return failure();
    auto kind = op.getOp();
    if (kind != gpu::AllReduceOperation::ADD && kind != gpu::AllReduceOperation::MAXIMUMF)
      return failure();

    Value value = op.getValue();
    for (int offset : {16, 8, 4, 2, 1}) {
      Value peer = gpu::ShuffleOp::create(rw, op.getLoc(), value, offset, 32,
                                          gpu::ShuffleMode::XOR).getResult(0);
      if (kind == gpu::AllReduceOperation::ADD)
        value = arith::AddFOp::create(rw, op.getLoc(), value, peer);
      else
        value = arith::MaximumFOp::create(rw, op.getLoc(), value, peer);
    }
    rw.replaceOp(op, value);
    return success();
  }
};

struct WarpReducePass : PassWrapper<WarpReducePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WarpReducePass)
  StringRef getArgument() const override { return "tileaxis-warp-reduce"; }
  StringRef getDescription() const override { return "Lower uniform single-warp FP32 reductions on NVIDIA"; }
  void runOnOperation() override {
    RewritePatternSet rules(&getContext());
    rules.add<SingleWarpReduce>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(rules))))
      signalPassFailure();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "TileAxisWarpReduce", LLVM_VERSION_STRING,
          [] { PassRegistration<WarpReducePass>(); }};
}
