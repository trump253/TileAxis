"""Small Triton reference schedules with the same inputs and output dtypes."""
import torch
import triton
import triton.language as tl


@triton.jit
def _add(X, Y, Z, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Z+i, tl.load(X+i, i<N, 0) + tl.load(Y+i, i<N, 0), i<N)


@triton.jit
def _row(X, W, Y, N: tl.constexpr, B: tl.constexpr, RMS: tl.constexpr):
    col = tl.arange(0, B)
    i = tl.program_id(0)*N + col
    if RMS:
        v = tl.load(X+i, col<N, 0)
        out = v * tl.rsqrt(tl.sum(v*v,0)/N + 1e-6) * tl.load(W+col,col<N,0)
    else:
        v = tl.load(X+i,col<N,-float('inf'))
        e = tl.exp(v-tl.max(v,0))
        out = e/tl.sum(e,0)
    tl.store(Y+i,out,col<N)


@triton.jit
def _gemm(A, B, C, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0)*BM + tl.arange(0,BM)
    j = tl.program_id(1)*BN + tl.arange(0,BN)
    k = tl.arange(0,BK)
    acc = tl.full((BM,BN), 0, tl.float32)
    for t in range(tl.cdiv(K,BK)):
        off = t*BK+k
        a = tl.load(A+i[:,None]*K+off[None,:], (i[:,None]<M)&(off[None,:]<K), 0)
        b = tl.load(B+off[:,None]*N+j[None,:], (off[:,None]<K)&(j[None,:]<N), 0)
        acc = tl.dot(a,b,acc)
    tl.store(C+i[:,None]*N+j[None,:],acc,(i[:,None]<M)&(j[None,:]<N))


def launch(op, x, *rest):
    m,n = x.shape
    if op == 'gemm':
        b, = rest
        out = torch.empty((m,b.shape[1]),device=x.device,dtype=torch.float32)
        _gemm[(triton.cdiv(m,32),triton.cdiv(b.shape[1],64))](x,b,out,m,n,b.shape[1],32,64,32)
    else:
        out = torch.empty_like(x)
        if op == 'vector_add':
            _add[(triton.cdiv(x.numel(),512),)](x,rest[0],out,x.numel(),512)
        else:
            _row[(m,)](x,rest[0] if rest else x,out,n,triton.next_power_of_2(n),op=='rmsnorm')
    return out
