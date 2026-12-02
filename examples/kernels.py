from tileaxis import kernel


@kernel
def vector_add(x, y):
    return x + y


from tileaxis.language import exp, max_row, rsqrt, sum_row, width


@kernel
def rmsnorm(x, weight):
    scale = rsqrt(sum_row(x * x) / width(x) + 1e-6)
    return x * scale * weight


@kernel
def softmax(x):
    numerator = exp(x - max_row(x))
    return numerator / sum_row(numerator)


from tileaxis.language import dot


@kernel
def gemm(a, b):
    return dot(a, b)
