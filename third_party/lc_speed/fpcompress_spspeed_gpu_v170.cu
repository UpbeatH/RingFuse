/*
Official upstream FPcompress (ASPLOS '25) GPU Single-Precision Speed Pipeline:
  Encode: DIFFMS_4 -> HCLOGa_4 (from single_src/speed-compressor-single.cu)
  Decode: iHCLOG_4 -> iDIFFMS_4 (from single_src/speed-decompressor-single.cu)
BSD 3-Clause License, Copyright (c) 2021-2024 Noushin Azami, Alex Fallin,
Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher.
Adapted only to wrap into callable C++ functions and enable Burtscher's sm_70 __shfl_xor_sync guard.
*/

#define NDEBUG

#include "burtscher_lc_codecs_v170.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace fpc_spspeed_ns {

using byte = unsigned char;
static const int CS = 1024 * 16;
static const int TPB = 512;
#define WS 32

#include "third_party/fpcompress/include/sum_reduction.h"
#include "third_party/fpcompress/include/max_scan.h"
#include "third_party/fpcompress/include/prefix_sum.h"
#include "third_party/fpcompress/components/d_DIFFMS_4.h"
#include "third_party/fpcompress/components/d_HCLOGa_4.h"

static inline __device__ void s2g(void* const __restrict__ destination, const void* const __restrict__ source, const int len) {
  const int tid = threadIdx.x;
  const byte* const __restrict__ input = (byte*)source;
  byte* const __restrict__ output = (byte*)destination;
  if (len < 128) {
    if (tid < len) output[tid] = input[tid];
  } else {
    const int nonaligned = (int)(size_t)output;
    const int wordaligned = (nonaligned + 3) & ~3;
    const int linealigned = (nonaligned + 127) & ~127;
    const int bcnt = wordaligned - nonaligned;
    const int wcnt = (linealigned - wordaligned) / 4;
    const int* const __restrict__ in_w = (int*)input;
    if (bcnt == 0) {
      int* const __restrict__ out_w = (int*)output;
      if (tid < wcnt) out_w[tid] = in_w[tid];
      for (int i = tid + wcnt; i < len / 4; i += TPB) out_w[i] = in_w[i];
      if (tid < (len & 3)) {
        const int i = len - 1 - tid;
        output[i] = input[i];
      }
    } else {
      const int shift = bcnt * 8;
      const int rlen = len - bcnt;
      int* const __restrict__ out_w = (int*)&output[bcnt];
      if (tid < bcnt) output[tid] = input[tid];
      if (tid < wcnt) out_w[tid] = __funnelshift_r(in_w[tid], in_w[tid + 1], shift);
      for (int i = tid + wcnt; i < rlen / 4; i += TPB) out_w[i] = __funnelshift_r(in_w[i], in_w[i + 1], shift);
      if (tid < (rlen & 3)) {
        const int i = len - 1 - tid;
        output[i] = input[i];
      }
    }
  }
}

static inline __device__ void g2s(void* const __restrict__ destination, const void* const __restrict__ source, const int len, void* const __restrict__ temp) {
  const int tid = threadIdx.x;
  const byte* const __restrict__ input = (byte*)source;
  if (len < 128) {
    byte* const __restrict__ output = (byte*)destination;
    if (tid < len) output[tid] = input[tid];
  } else {
    const int nonaligned = (int)(size_t)input;
    const int wordaligned = (nonaligned + 3) & ~3;
    const int linealigned = (nonaligned + 127) & ~127;
    const int bcnt = wordaligned - nonaligned;
    const int wcnt = (linealigned - wordaligned) / 4;
    int* const __restrict__ out_w = (int*)destination;
    if (bcnt == 0) {
      const int* const __restrict__ in_w = (int*)input;
      byte* const __restrict__ out = (byte*)destination;
      if (tid < wcnt) out_w[tid] = in_w[tid];
      for (int i = tid + wcnt; i < len / 4; i += TPB) out_w[i] = in_w[i];
      if (tid < (len & 3)) {
        const int i = len - 1 - tid;
        out[i] = input[i];
      }
    } else {
      const int offs = 4 - bcnt;
      const int shift = offs * 8;
      const int rlen = len - bcnt;
      const int* const __restrict__ in_w = (int*)&input[bcnt];
      byte* const __restrict__ buffer = (byte*)temp;
      byte* const __restrict__ buf = (byte*)&buffer[offs];
      int* __restrict__ buf_w = (int*)&buffer[4];
      if (tid < bcnt) buf[tid] = input[tid];
      if (tid < wcnt) buf_w[tid] = in_w[tid];
      for (int i = tid + wcnt; i < rlen / 4; i += TPB) buf_w[i] = in_w[i];
      if (tid < (rlen & 3)) {
        const int i = len - 1 - tid;
        buf[i] = input[i];
      }
      __syncthreads();
      buf_w = (int*)buffer;
      for (int i = tid; i < (len + 3) / 4; i += TPB) {
        out_w[i] = __funnelshift_r(buf_w[i], buf_w[i + 1], shift);
      }
    }
  }
}

static __device__ int g_enc_chunk_counter;
static __device__ int g_dec_chunk_counter;

static __global__ void d_reset_enc() { g_enc_chunk_counter = 0; }
static __global__ void d_reset_dec() { g_dec_chunk_counter = 0; }

static inline __device__ void propagate_carry(const int value, const int chunkID, volatile int* const __restrict__ fullcarry, int* const __restrict__ s_fullc) {
  if (chunkID == 0) {
    if (threadIdx.x == WS) fullcarry[0] = value;
  } else {
    if (threadIdx.x == WS) fullcarry[chunkID] = -value;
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __global__ __launch_bounds__(TPB, 4)
#else
static __global__ __launch_bounds__(TPB, 2)
#endif
void d_encode(const byte* const __restrict__ input, const int insize, byte* const __restrict__ output, int* const __restrict__ outsize, int* const __restrict__ fullcarry) {
  __shared__ long long chunk[2 * (CS / sizeof(long long)) + 4 + 17 + WS];
  const int last = 2 * (CS / sizeof(long long)) + WS;
  byte* const in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const out_l = (long long*)out;

  const int chunks = (insize + CS - 1) / CS;
  int* const head_out = (int*)output;
  unsigned short* const size_out = (unsigned short*)&head_out[1];
  byte* const data_out = (byte*)&size_out[chunks];

  const int tid = threadIdx.x;
  do {
    if (tid == WS) chunk[last] = atomicAdd(&g_enc_chunk_counter, 1);
    __syncthreads();
    const int chunkID = chunk[last];
    const int base = chunkID * CS;
    if (base >= insize) break;

    const int osize = min(CS, insize - base);
    long long* const input_l = (long long*)&input[base];
    for (int i = tid; i < osize / 8; i += TPB) out_l[i] = input_l[i];
    const int extra = osize % 8;
    if (tid < extra) out[osize - extra + tid] = input[base + osize - extra + tid];
    __syncthreads();

    int csize = osize;
    d_DIFFMS_4(csize, out, in, temp);
    __syncthreads();
    const bool good = d_HCLOG_4(csize, in, out, temp, fullcarry[chunkID], chunkID);

    if (!good || (csize > osize)) csize = osize;
    propagate_carry(csize, chunkID, fullcarry, (int*)temp);

    if (tid == 2 * WS) size_out[chunkID] = csize;
    if (csize == osize) {
      __syncthreads();
      for (int i = tid; i < osize / 8; i += TPB) out_l[i] = input_l[i];
      const int extra2 = osize % 8;
      if (tid < extra2) out[osize - extra2 + tid] = input[base + osize - extra2 + tid];
    }
    __syncthreads();

    const int offs = (chunkID == 0) ? 0 : *((int*)temp);
    s2g(&data_out[offs], out, csize);

    if ((tid == 0) && (base + CS >= insize)) {
      head_out[0] = insize;
      *outsize = (int)(&data_out[fullcarry[chunks - 1]] - output);
    }
  } while (true);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
static __global__ __launch_bounds__(TPB, 4)
#else
static __global__ __launch_bounds__(TPB, 2)
#endif
void d_decode(const byte* const __restrict__ input, byte* const __restrict__ output, int* const __restrict__ g_outsize) {
  __shared__ long long chunk[2 * (CS / sizeof(long long)) + 4 + 16];
  const int last = 2 * (CS / sizeof(long long));
  byte* const out = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const in = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const out_l = (long long*)out;

  int* const head_in = (int*)input;
  const int outsize = head_in[0];
  const int chunks = (outsize + CS - 1) / CS;
  unsigned short* const size_in = (unsigned short*)&head_in[1];
  byte* const data_in = (byte*)&size_in[chunks];

  const int tid = threadIdx.x;
  int prevChunkID = 0;
  int prevOffset = 0;
  do {
    if (tid == 0) chunk[last] = atomicAdd(&g_dec_chunk_counter, 1);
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

    g2s(out, &data_in[offs], csize, in);
    __syncthreads();

    const int osize = min(CS, outsize - base);
    if (csize < osize) {
      d_iHCLOG_4(csize, out, in, temp);
      __syncthreads();
      d_iDIFFMS_4(csize, in, out, temp);
      __syncthreads();
    }

    long long* const output_l = (long long*)&output[base];
    for (int i = tid; i < osize / 8; i += TPB) output_l[i] = out_l[i];
    const int extra = osize % 8;
    if (tid < extra) output[base + osize - extra + tid] = out[osize - extra + tid];
  } while (true);

  if ((tid == 0) && (blockIdx.x == 0)) *g_outsize = outsize;
}

#undef WS

}  // namespace fpc_spspeed_ns

namespace burtscher_lc {

std::vector<std::uint8_t> fpcompress_spspeed_encode_gpu(const float* h_in, std::size_t n_floats) {
  const int insize = static_cast<int>(n_floats * sizeof(float));
  const int chunks = (insize + fpc_spspeed_ns::CS - 1) / fpc_spspeed_ns::CS;
  const int maxsize = static_cast<int>(sizeof(int) + chunks * sizeof(unsigned short) + chunks * fpc_spspeed_ns::CS + 64);
  const int blocks = query_lc_optimal_blocks_512();

  unsigned char *d_in = nullptr, *d_enc = nullptr;
  int *d_encsize = nullptr, *d_carry = nullptr;
  if (cudaMalloc(&d_in, insize) != cudaSuccess) throw std::runtime_error("fpc_spspeed cudaMalloc d_in");
  if (cudaMalloc(&d_enc, maxsize) != cudaSuccess) throw std::runtime_error("fpc_spspeed cudaMalloc d_enc");
  if (cudaMalloc(&d_encsize, sizeof(int)) != cudaSuccess) throw std::runtime_error("fpc_spspeed cudaMalloc d_encsize");
  if (cudaMalloc(&d_carry, chunks * sizeof(int)) != cudaSuccess) throw std::runtime_error("fpc_spspeed cudaMalloc d_carry");

  cudaMemcpy(d_in, h_in, insize, cudaMemcpyHostToDevice);
  cudaMemset(d_carry, 0, chunks * sizeof(int));
  fpc_spspeed_ns::d_reset_enc<<<1, 1>>>();
  fpc_spspeed_ns::d_encode<<<blocks, fpc_spspeed_ns::TPB>>>(d_in, insize, d_enc, d_encsize, d_carry);
  if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("fpc_spspeed d_encode failed");

  int encsize = 0;
  cudaMemcpy(&encsize, d_encsize, sizeof(int), cudaMemcpyDeviceToHost);
  if (encsize <= 0 || encsize > maxsize) throw std::runtime_error("fpc_spspeed invalid encsize");
  std::vector<std::uint8_t> out(encsize);
  cudaMemcpy(out.data(), d_enc, encsize, cudaMemcpyDeviceToHost);

  cudaFree(d_carry);
  cudaFree(d_encsize);
  cudaFree(d_enc);
  cudaFree(d_in);
  return out;
}

int fpcompress_spspeed_decode_on_device(const std::uint8_t* d_encoded,
                                        float* d_decoded_f32,
                                        int expected_bytes,
                                        int* d_outsize_scratch,
                                        int grid_blocks) {
  fpc_spspeed_ns::d_reset_dec<<<1, 1>>>();
  fpc_spspeed_ns::d_decode<<<grid_blocks, fpc_spspeed_ns::TPB>>>(
      d_encoded, reinterpret_cast<unsigned char*>(d_decoded_f32), d_outsize_scratch);
  (void)expected_bytes;
  return 0;
}

}  // namespace burtscher_lc
