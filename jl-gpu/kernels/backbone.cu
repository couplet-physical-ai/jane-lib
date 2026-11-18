// The backbone's kernels (fp32, channel-last activations: index (y * W + x) * C + c).
//
// Compiled once to PTX for the virtual architecture compute_70 by ops/gen-ptx.py (the PTX is embedded in jl-gpu); the
// driver JIT-compiles it for the GPU it finds, so the boxes need the driver only. No CUDA headers: plain C++ with the
// CUDA built-ins.

#define TILE_P 64   // output pixels per block
#define TILE_C 64   // output channels per block
#define TILE_K 16   // reduction slice per step

// out[p, co] = act(bias[co] + sum_{ky, kx, ci} in[iy, ix, ci] * w[(ky * k + kx) * cin + ci, co] (+ res[p, co]))
// An implicit-GEMM convolution: the im2col matrix is never built; each block gathers its 64 x 16 slice of it from the
// input on the fly. 256 threads, each computing a 4 x 4 patch of the block's 64 x 64 output tile.
//
// Split reduction (the late layers have few output tiles and long reductions): block z sums the taps
// [z * ksplit, (z + 1) * ksplit) only and, when `part` is set, writes its raw sum to part[z, p, co]; `splitk_sum`
// then adds the slices in a fixed order (so the result is the same on every run) and applies the epilogue. With one
// slice and no `part` the kernel writes the finished output itself.
extern "C" __global__ void conv_igemm(
    const float* __restrict__ in, int h, int w, int cin,
    const float* __restrict__ wt, const float* __restrict__ bias, int cout,
    int k, int stride, int pad, int oh, int ow,
    const float* __restrict__ res, int relu,
    float* __restrict__ out, int ksplit, float* __restrict__ part)
{
    __shared__ float as[TILE_K][TILE_P + 1];   // +1: the transposed store below hits distinct banks
    __shared__ float bs[TILE_K][TILE_C];
    const int tid = threadIdx.x;
    const int tx = tid % 16;          // output-channel group
    const int ty = tid / 16;          // pixel group
    const int p0 = blockIdx.x * TILE_P;
    const int c0 = blockIdx.y * TILE_C;
    const int npix = oh * ow;
    const int kk_all = k * k * cin;
    const int kbeg = blockIdx.z * ksplit;
    const int kk = min(kk_all, kbeg + ksplit);
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = kbeg; k0 < kk; k0 += TILE_K) {
        // A slice: 64 pixels x 16 taps, 4 values per thread; neighbouring threads read neighbouring channels
        for (int e = tid; e < TILE_P * TILE_K; e += 256) {
            const int kl = e % TILE_K;
            const int pl = e / TILE_K;
            const int p = p0 + pl;
            const int kg = k0 + kl;
            float v = 0.0f;
            if (p < npix && kg < kk) {
                const int ci = kg % cin;
                const int t = kg / cin;
                const int kx = t % k;
                const int ky = t / k;
                const int oy = p / ow;
                const int ox = p % ow;
                const int iy = oy * stride + ky - pad;
                const int ix = ox * stride + kx - pad;
                if (iy >= 0 && iy < h && ix >= 0 && ix < w)
                    v = in[(iy * w + ix) * cin + ci];
            }
            as[kl][pl] = v;
        }
        // B slice: 16 taps x 64 output channels
        for (int e = tid; e < TILE_K * TILE_C; e += 256) {
            const int cl = e % TILE_C;
            const int kl = e / TILE_C;
            const int kg = k0 + kl;
            const int co = c0 + cl;
            bs[kl][cl] = (kg < kk && co < cout) ? wt[kg * cout + co] : 0.0f;
        }
        __syncthreads();
        for (int q = 0; q < TILE_K; ++q) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = as[q][ty * 4 + i];
            for (int j = 0; j < 4; ++j) b[j] = bs[q][tx * 4 + j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

    if (part) {
        float* slice = part + (size_t)blockIdx.z * npix * cout;
        for (int i = 0; i < 4; ++i) {
            const int p = p0 + ty * 4 + i;
            if (p >= npix) continue;
            for (int j = 0; j < 4; ++j) {
                const int co = c0 + tx * 4 + j;
                if (co < cout) slice[p * cout + co] = acc[i][j];
            }
        }
        return;
    }
    for (int i = 0; i < 4; ++i) {
        const int p = p0 + ty * 4 + i;
        if (p >= npix) continue;
        for (int j = 0; j < 4; ++j) {
            const int co = c0 + tx * 4 + j;
            if (co >= cout) continue;
            float v = acc[i][j] + bias[co];
            if (res) v += res[p * cout + co];
            if (relu && v < 0.0f) v = 0.0f;
            out[p * cout + co] = v;
        }
    }
}

// The split reduction's epilogue: out[i] = act(sum_z part[z, i] (z in order) + bias[i % cout] (+ res[i])), n = npix * cout.
extern "C" __global__ void splitk_sum(const float* __restrict__ part, int splits, int n, int cout,
                                      const float* __restrict__ bias, const float* __restrict__ res, int relu,
                                      float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int z = 0; z < splits; ++z) s += part[(size_t)z * n + i];
    float v = s + bias[i % cout];
    if (res) v += res[i];
    if (relu && v < 0.0f) v = 0.0f;
    out[i] = v;
}

// 3x3 / 2 max pool with padding 1 (the input is post-ReLU, so padding never wins).
extern "C" __global__ void max_pool(const float* __restrict__ in, int h, int w, int c, int oh, int ow,
                                    float* __restrict__ out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= oh * ow * c) return;
    const int ch = i % c;
    const int p = i / c;
    const int oy = p / ow;
    const int ox = p % ow;
    float m = -3.402823466e38f;
    for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy * 2 + ky - 1;
        if (iy < 0 || iy >= h) continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = ox * 2 + kx - 1;
            if (ix < 0 || ix >= w) continue;
            m = fmaxf(m, in[(iy * w + ix) * c + ch]);
        }
    }
    out[i] = m;
}

// Global average pool: out[ch] = sum_p in[p, ch] / n (summed in pixel order, as the CPU path does).
extern "C" __global__ void avg_pool(const float* __restrict__ in, int n, int c, float* __restrict__ out)
{
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    float s = 0.0f;
    for (int p = 0; p < n; ++p) s += in[p * c + ch];
    out[ch] = s / (float)n;
}
