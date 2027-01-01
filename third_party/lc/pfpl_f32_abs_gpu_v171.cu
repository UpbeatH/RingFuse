/*
Official upstream PFPL (IPDPS '25) GPU Single-Precision ABS Guaranteed Pointwise Compressor:
  Encode: QABS_4 -> DIFFNB_4 -> BIT_4 -> RZE_1 (from src/f32_abs_comp_gpu.cu)
  Decode: iRZE_1 -> iBIT_4 -> iDIFFNB_4 -> iQABS_4 (from src/f32_abs_decomp_gpu.cu)
BSD 3-Clause License, Copyright (c) 2021-2025 Noushin Azami, Alex Fallin,
Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher.
Wrapped with stream-isolated chunk counter & pre-allocated multi-GiB staging workspace for v171.
*/

#define NDEBUG

#include "burtscher_lc_codecs_v178.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace pfpl_abs_v171_ns {

using byte = unsigned char;
static const int CS = 1024 * 16;
static const int TPB = 512;
#define WS 32

#include "third_party/pfpl/include/macros.h"
#include "third_party/pfpl/include/sum_reduction.h"
#include "third_party/pfpl/include/max_scan.h"
#include "third_party/pfpl/include/prefix_sum.h"
#include "third_party/pfpl/components/d_DIFFNB_4.h"
#include "third_party/pfpl/components/d_BIT_4.h"
#include "third_party/pfpl/components/d_RZE_1.h"

static inline __device__ void s2g(void* const destination, const void* const source, const int len) {
  const int tid = threadIdx.x;
  const byte* const input = (const byte*)source;
  byte* const output = (byte*)destination;
  if (len < 16) {
    if (tid < len) output[tid] = input[tid];
    return;
  }
  const unsigned int r = (unsigned int)((size_t)output & 3ULL);
  if (r == 0u) {
    const unsigned int* const in_w = (const unsigned int*)input;
    unsigned int* const out_w = (unsigned int*)output;
    const int n_words = len >> 2;
    for (int i = tid; i < n_words; i += TPB) out_w[i] = in_w[i];
    for (int t = (n_words << 2) + tid; t < len; t += TPB) output[t] = input[t];
  } else {
    const int bcnt = 4 - (int)r;
    const unsigned int shift = (unsigned int)(bcnt * 8);
    const int rlen = len - bcnt;
    const int n_words = rlen >> 2;
    const unsigned int* const in_w = (const unsigned int*)input;
    unsigned int* const out_w = (unsigned int*)(output + bcnt);
    if (tid < bcnt) output[tid] = input[tid];
    for (int i = tid; i < n_words; i += TPB) {
      out_w[i] = __funnelshift_r(in_w[i], in_w[i + 1], shift);
    }
    for (int t = bcnt + (n_words << 2) + tid; t < len; t += TPB) output[t] = input[t];
  }
}

static inline __device__ void g2s(void* const destination, const void* const source, const int len, void* const temp) {
  (void)temp;
  const int tid = threadIdx.x;
  const byte* const input = (const byte*)source;
  byte* const output = (byte*)destination;
  if (len < 16) {
    if (tid < len) output[tid] = input[tid];
    return;
  }
  const unsigned int r = (unsigned int)((size_t)input & 3ULL);
  unsigned int* const out_w = (unsigned int*)output;
  const int n_words = len >> 2;
  if (r == 0u) {
    const unsigned int* const in_w = (const unsigned int*)input;
    for (int i = tid; i < n_words; i += TPB) out_w[i] = in_w[i];
  } else {
    const unsigned int shift = r * 8u;
    const unsigned int* const base_w = (const unsigned int*)((size_t)input & ~3ULL);
    for (int i = tid; i < n_words; i += TPB) {
      out_w[i] = __funnelshift_r(base_w[i], base_w[i + 1], shift);
    }
  }
  for (int t = (n_words << 2) + tid; t < len; t += TPB) output[t] = input[t];
}

static __device__ int g_enc_chunk_counter;
static __global__ void d_reset_enc() { g_enc_chunk_counter = 0; }

static inline __device__ void propagate_carry(const int value, const int chunkID, volatile int* const __restrict__ fullcarry, int* const __restrict__ s_fullc) {
  if (threadIdx.x == TPB - 1) {
    fullcarry[chunkID] = (chunkID == 0) ? value : -value;
  }
  if (chunkID != 0) {
    if (threadIdx.x + WS >= TPB) {
      const int lane = threadIdx.x % WS;
      const int cidm1ml = chunkID - 1 - lane;
      int val = -1;
      __syncwarp();
      do {
        if (cidm1ml >= 0) val = fullcarry[cidm1ml];
      } while ((__any_sync(~0, val == 0)) || (__all_sync(~0, val <= 0)));
      const int mask = __ballot_sync(~0, val > 0);
      const int pos = __ffs(mask) - 1;
      int partc = (lane < pos) ? -val : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
      partc = __reduce_add_sync(~0, partc);
#else
      partc += __shfl_xor_sync(~0, partc, 1);
      partc += __shfl_xor_sync(~0, partc, 2);
      partc += __shfl_xor_sync(~0, partc, 4);
      partc += __shfl_xor_sync(~0, partc, 8);
      partc += __shfl_xor_sync(~0, partc, 16);
#endif
      if (lane == pos) {
        const int fullc = partc + val;
        fullcarry[chunkID] = fullc + value;
        *s_fullc = fullc;
      }
    }
  }
}

static __device__ inline void d_QABS_4(int& csize, byte in[CS], byte out[CS], const float errorbound, const float threshold) {
  using ftype = float;
  using itype = int;
  const int size = csize / sizeof(ftype);
  const int tid = threadIdx.x;
  const int mantissabits = 23;
  const itype maxbin = 1 << (mantissabits - 1);
  const ftype eb2 = 2 * errorbound;
  const ftype inv_eb2 = 0.5f / errorbound;
  const ftype* const data_f = (ftype*)in;
  itype* const data_i = (itype*)out;

  for (int i = tid; i < size; i += TPB) {
    const ftype orig_f = data_f[i];
    const ftype scaled = orig_f * inv_eb2;
    const itype bin = (itype)roundf(scaled);
    const ftype recon = bin * eb2;
    itype val;
    if ((bin >= maxbin) || (bin <= -maxbin) || (fabsf(orig_f) >= threshold) || (fabsf(orig_f - recon) > errorbound) || (orig_f != orig_f)) {
      val = *((itype*)&orig_f);
    } else {
      val = (bin << 1) ^ (bin >> 31);
    }
    data_i[i] = val;
  }
}

static __device__ inline void d_iQABS_4(int& csize, byte in[CS], byte out[CS], const float errorbound) {
  using ftype = float;
  using itype = int;
  const int size = csize / sizeof(ftype);
  const int tid = threadIdx.x;
  const int mantissabits = 23;
  const ftype eb2 = 2 * errorbound;
  const itype* const data_i = (itype*)in;
  ftype* const data_f = (ftype*)out;

  for (int i = tid; i < size; i += TPB) {
    itype bin = data_i[i];
    ftype val;
    if ((0 <= bin) && (bin < (1 << mantissabits))) {
      bin = (bin >> 1) ^ (((bin << 31) >> 31));
      val = bin * eb2;
    } else {
      val = *((ftype*)&bin);
    }
    data_f[i] = val;
  }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
static __global__ __launch_bounds__(TPB, 3)
#else
static __global__ __launch_bounds__(TPB, 2)
#endif
void d_encode(const byte* const __restrict__ input, const int insize, byte* const __restrict__ output, int* const __restrict__ outsize, int* const __restrict__ fullcarry, const float errorbound, const float threshold) {
  __shared__ long long chunk[3 * (CS / sizeof(long long))];
  byte* in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];

  const int tid = threadIdx.x;
  const int last = 3 * (CS / sizeof(long long)) - 2 - WS;
  const int chunks = (insize + CS - 1) / CS;
  long long* const head_out = (long long*)output;
  unsigned short* const size_out = (unsigned short*)&head_out[2];
  byte* const data_out = (byte*)&size_out[chunks];

  do {
    if (tid == 0) chunk[last] = atomicAdd(&g_enc_chunk_counter, 1);
    __syncthreads();
    const int chunkID = chunk[last];
    const int base = chunkID * CS;
    if (base >= insize) break;

    const int osize = min(CS, insize - base);
    long long* const input_l = (long long*)&input[base];
    long long* const out_l = (long long*)out;
    for (int i = tid; i < osize / 8; i += TPB) out_l[i] = input_l[i];
    const int extra = osize % 8;
    if (tid < extra) out[osize - extra + tid] = input[base + osize - extra + tid];

    __syncthreads();
    int csize = osize;
    bool good = true;
    if (good) {
      byte* tmp = in; in = out; out = tmp;
      d_QABS_4(csize, in, out, errorbound, threshold);
      __syncthreads();
    }
    if (good) {
      byte* tmp = in; in = out; out = tmp;
      d_DIFFNB_4(csize, in, out, temp);
      __syncthreads();
    }
    if (good) {
      byte* tmp = in; in = out; out = tmp;
      d_BIT_4(csize, in, out, temp);
      __syncthreads();
    }
    if (good) {
      byte* tmp = in; in = out; out = tmp;
      good = d_RZE_1(csize, in, out, temp);
      __syncthreads();
    }

    if (!good || (csize >= osize)) csize = osize;
    propagate_carry(csize, chunkID, fullcarry, (int*)temp);

    if (tid == 0) size_out[chunkID] = csize;
    if (csize == osize) {
      long long* const out_l2 = (long long*)out;
      for (int i = tid; i < osize / 8; i += TPB) out_l2[i] = input_l[i];
      const int extra2 = osize % 8;
      if (tid < extra2) out[osize - extra2 + tid] = input[base + osize - extra2 + tid];
    }
    __syncthreads();

    const int offs = (chunkID == 0) ? 0 : *((int*)temp);
    s2g(&data_out[offs], out, csize);
    __syncthreads();

    if ((tid == 0) && (base + CS >= insize)) {
      head_out[0] = (long long)insize;
      float* const head_out_f = (float*)&head_out[1];
      head_out_f[0] = errorbound;
      *outsize = (int)(&data_out[fullcarry[chunkID]] - output);
    }
  } while (true);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
static __global__ __launch_bounds__(TPB, 3)
#else
static __global__ __launch_bounds__(TPB, 2)
#endif
void d_decode_stream(const byte* const __restrict__ input,
                     byte* const __restrict__ output,
                     int* const __restrict__ d_dec_counter,
                     int* const __restrict__ g_outsize) {
  __shared__ long long chunk[3 * (CS / sizeof(long long))];
  const int last = 3 * (CS / sizeof(long long)) - 2 - WS;

  long long* const head_in = (long long*)input;
  float* const head_in_f = (float*)&head_in[1];
  const int outsize = (int)head_in[0];
  const float errorbound = head_in_f[0];

  const int chunks = (outsize + CS - 1) / CS;
  unsigned short* const size_in = (unsigned short*)&head_in[2];
  byte* const data_in = (byte*)&size_in[chunks];

  const int tid = threadIdx.x;
  int prevChunkID = 0;
  int prevOffset = 0;
  do {
    if (tid == 0) chunk[last] = atomicAdd(d_dec_counter, 1);
    __syncthreads();
    const int chunkID = chunk[last];
    const int base = chunkID * CS;
    if (base >= outsize) break;

    int sum = 0;
    for (int i = prevChunkID + tid; i < chunkID; i += TPB) sum += (int)size_in[i];
    int csize = (int)size_in[chunkID];
    const int offs = prevOffset + block_sum_reduction(sum, (int*)&chunk[last + 1]);
    prevChunkID = chunkID;
    prevOffset = offs;

    byte* in = (byte*)&chunk[0 * (CS / sizeof(long long))];
    byte* out = (byte*)&chunk[1 * (CS / sizeof(long long))];
    byte* temp = (byte*)&chunk[2 * (CS / sizeof(long long))];

    g2s(in, &data_in[offs], csize, out);
    byte* tmp = in; in = out; out = tmp;
    __syncthreads();

    const int osize = min(CS, outsize - base);
    if (csize < osize) {
      byte* t2;
      t2 = in; in = out; out = t2;
      d_iRZE_1(csize, in, out, temp);
      __syncthreads();
      t2 = in; in = out; out = t2;
      d_iBIT_4(csize, in, out, temp);
      __syncthreads();
      t2 = in; in = out; out = t2;
      d_iDIFFNB_4(csize, in, out, temp);
      __syncthreads();
      t2 = in; in = out; out = t2;
      d_iQABS_4(csize, in, out, errorbound);
      __syncthreads();
    }

    long long* const output_l = (long long*)&output[base];
    long long* const out_l = (long long*)out;
    for (int i = tid; i < osize / 8; i += TPB) output_l[i] = out_l[i];
    const int extra = osize % 8;
    if (tid < extra) output[base + osize - extra + tid] = out[osize - extra + tid];
    __syncthreads();
  } while (true);

  if ((blockIdx.x == 0) && (tid == 0)) *g_outsize = outsize;
}

#undef WS

}  // namespace pfpl_abs_v171_ns

namespace burtscher_lc {

void LcGpuStageEncoder::encode_pfpl_f32_abs(const float* h_in,
                                            std::size_t n_floats,
                                            float abs_eb,
                                            std::vector<std::uint8_t>& out) {
  if (n_floats == 0 || n_floats > max_floats) throw std::runtime_error("pfpl_abs invalid n_floats");
  const int insize = static_cast<int>(n_floats * sizeof(float));
  const int chunks = (insize + pfpl_abs_v171_ns::CS - 1) / pfpl_abs_v171_ns::CS;
  const int maxsize = static_cast<int>(4 * sizeof(long long) + chunks * sizeof(unsigned short) + chunks * pfpl_abs_v171_ns::CS + 64);
  const float threshold = std::numeric_limits<float>::infinity();

  cudaMemcpy(d_in, h_in, insize, cudaMemcpyHostToDevice);
  cudaMemset(d_carry, 0, chunks * sizeof(int));
  pfpl_abs_v171_ns::d_reset_enc<<<1, 1>>>();
  pfpl_abs_v171_ns::d_encode<<<grid_blocks, pfpl_abs_v171_ns::TPB>>>(d_in, insize, d_enc, d_encsize, d_carry, abs_eb, threshold);
  if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("pfpl_abs d_encode failed");

  int encsize = 0;
  cudaMemcpy(&encsize, d_encsize, sizeof(int), cudaMemcpyDeviceToHost);
  if (encsize <= 0 || encsize > maxsize) throw std::runtime_error("pfpl_abs invalid encsize");
  out.resize(static_cast<std::size_t>(encsize));
  cudaMemcpy(out.data(), d_enc, encsize, cudaMemcpyDeviceToHost);
}

void pfpl_f32_abs_decode_stream(const std::uint8_t* d_encoded,
                                float* d_decoded_f32,
                                int* d_dec_counter,
                                int* d_outsize_scratch,
                                int grid_blocks,
                                cudaStream_t stream) {
  cudaMemsetAsync(d_dec_counter, 0, sizeof(int), stream);
  pfpl_abs_v171_ns::d_decode_stream<<<grid_blocks, pfpl_abs_v171_ns::TPB, 0, stream>>>(
      d_encoded, reinterpret_cast<unsigned char*>(d_decoded_f32), d_dec_counter, d_outsize_scratch);
}

}  // namespace burtscher_lc
