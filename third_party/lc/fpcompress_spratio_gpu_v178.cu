/*
Official upstream FPcompress (ASPLOS '25) GPU Single-Precision Ratio Pipeline (v178 Fairness-Hardened):
  Encode: DIFFMS_4 -> BIT_4 -> RZEa_1 (from single_src/ratio-compressor-single.cu)
  Decode: iRZE_1 -> iBIT_4 -> iDIFFMS_4 (from single_src/ratio-decompressor-single.cu)
BSD 3-Clause License, Copyright (c) 2021-2024 Noushin Azami, Alex Fallin,
Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher.

v178 Fairness Extensions:
  1. Preserves verbatim 4.00 MiB super-frame encode/decode (encode_fpcompress_spratio / fpcompress_spratio_decode_stream).
  2. Adds 128 KiB brick-granular batched GPU encode/decode (encode_fpcompress_spratio_batch_128k /
     fpcompress_spratio_decode_batch_128k_stream) launching dim3(n_bricks, 8) CTAs in a single zero-atomic kernel launch,
     producing byte-for-byte identical wire frames to official single-brick FPcompress!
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
#include <omp.h>
#include <stdexcept>
#include <string>

namespace fpc_spratio_v178_ns {

using byte = unsigned char;
static const int CS = 1024 * 16;
static const int TPB = 512;
#define WS 32

#include "third_party/fpcompress/include/sum_reduction.h"
#include "third_party/fpcompress/include/max_scan.h"
#include "third_party/fpcompress/include/prefix_sum.h"
#include "third_party/fpcompress/components/d_DIFFMS_4.h"
#include "third_party/fpcompress/components/d_BIT_4.h"
#include "third_party/fpcompress/components/d_RZEa_1.h"
#include "third_party/fpcompress/components/h_DIFFMS_4.h"
#include "third_party/fpcompress/components/h_BIT_4.h"
#include "third_party/fpcompress/components/h_RZE_1.h"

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
  __shared__ long long chunk[2 * (CS / sizeof(long long)) + ((WS + 1) * 4 + 2048 + 256 + 32 + 4 + 7) / 8];
  const int last = 2 * (CS / sizeof(long long)) + WS;
  byte* const in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const in_l = (long long*)in;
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
    for (int i = tid; i < osize / 8; i += TPB) in_l[i] = input_l[i];
    const int extra = osize % 8;
    if (tid < extra) in[osize - extra + tid] = input[base + osize - extra + tid];
    __syncthreads();

    int csize = osize;
    d_DIFFMS_4(csize, in, out, temp);
    __syncthreads();
    d_BIT_4(csize, out, in, temp);
    __syncthreads();
    const bool good = d_RZE_1(csize, in, out, temp);
    __syncthreads();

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
    __syncthreads();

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
void d_decode_stream(const byte* const __restrict__ input,
                     byte* const __restrict__ output,
                     int* const __restrict__ d_dec_counter,
                     int* const __restrict__ g_outsize) {
  __shared__ long long chunk[2 * (CS / sizeof(long long)) + (WS * 4 + 2048 + 256 + 32 + 4 + 7) / 8];
  const int last = 2 * (CS / sizeof(long long));
  byte* const in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const in_l = (long long*)in;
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

    g2s(in, &data_in[offs], csize, out);
    __syncthreads();

    const int osize = min(CS, outsize - base);
    if (csize < osize) {
      d_iRZE_1(csize, in, out, temp);
      __syncthreads();
      d_iBIT_4(csize, out, in, temp);
      __syncthreads();
      d_iDIFFMS_4(csize, in, out, temp);
      __syncthreads();
      long long* const output_l = (long long*)&output[base];
      for (int i = tid; i < osize / 8; i += TPB) output_l[i] = out_l[i];
      const int extra = osize % 8;
      if (tid < extra) output[base + osize - extra + tid] = out[osize - extra + tid];
    } else {
      long long* const output_l = (long long*)&output[base];
      for (int i = tid; i < osize / 8; i += TPB) output_l[i] = in_l[i];
      const int extra = osize % 8;
      if (tid < extra) output[base + osize - extra + tid] = in[osize - extra + tid];
    }
    __syncthreads();
  } while (true);

  if ((tid == 0) && (blockIdx.x == 0)) *g_outsize = outsize;
}

// =================================================================================================
// Fair N x 16 KiB (32K, 64K, 128K, 256K, 512K) Batched Official FPcompress-SPratio GPU Kernels
// =================================================================================================
static __global__ __launch_bounds__(TPB, 2)
void k_encode_batch_nx16k_chunks(const byte* const __restrict__ d_in_all,
                                 byte* const __restrict__ d_chunk_out_all,
                                 unsigned short* const __restrict__ d_csizes_all,
                                 const int n_blocks,
                                 const int n_chunks) {
  const int b = (int)blockIdx.x;
  const int c = (int)blockIdx.y;
  if (b >= n_blocks || c >= n_chunks) return;

  __shared__ long long chunk[2 * (CS / sizeof(long long)) + ((WS + 1) * 4 + 2048 + 256 + 32 + 4 + 7) / 8];
  byte* const in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const in_l = (long long*)in;

  const std::size_t idx = (std::size_t)b * (std::size_t)n_chunks + (std::size_t)c;
  const byte* const src = d_in_all + idx * CS;
  const long long* const src_l = (const long long*)src;
  const int tid = threadIdx.x;
  for (int i = tid; i < CS / 8; i += TPB) in_l[i] = src_l[i];
  __syncthreads();

  int csize = CS;
  d_DIFFMS_4(csize, in, out, temp);
  __syncthreads();
  d_BIT_4(csize, out, in, temp);
  __syncthreads();
  const bool good = d_RZE_1(csize, in, out, temp);
  __syncthreads();

  if (!good || (csize >= CS)) csize = CS;
  if (tid == 0) d_csizes_all[idx] = (unsigned short)csize;

  byte* const dst = d_chunk_out_all + idx * CS;
  if (csize == CS) {
    long long* const dst_l = (long long*)dst;
    for (int i = tid; i < CS / 8; i += TPB) dst_l[i] = src_l[i];
  } else {
    s2g(dst, out, csize);
  }
}

static __global__ __launch_bounds__(TPB, 2)
void k_decode_batch_nx16k_chunks(const byte* const __restrict__ d_coal_comp,
                                 const std::uint32_t* const __restrict__ d_item_offs,
                                 byte* const __restrict__ d_decoded_all,
                                 const int n_blocks,
                                 const int n_chunks) {
  const int b = (int)blockIdx.x;
  const int c = (int)blockIdx.y;
  if (b >= n_blocks || c >= n_chunks) return;

  __shared__ long long chunk[2 * (CS / sizeof(long long)) + (WS * 4 + 2048 + 256 + 32 + 4 + 7) / 8];
  byte* const in = (byte*)&chunk[0 * (CS / sizeof(long long))];
  byte* const out = (byte*)&chunk[1 * (CS / sizeof(long long))];
  byte* const temp = (byte*)&chunk[2 * (CS / sizeof(long long))];
  long long* const in_l = (long long*)in;
  long long* const out_l = (long long*)out;

  const byte* const frame = d_coal_comp + d_item_offs[b];
  const int* const head_in = (const int*)frame;
  const unsigned short* const size_in = (const unsigned short*)&head_in[1];
  const byte* const data_in = (const byte*)&size_in[n_chunks];

  int offs = 0;
  for (int k = 0; k < c; ++k) offs += (int)size_in[k];
  int csize = (int)size_in[c];

  g2s(in, &data_in[offs], csize, out);
  __syncthreads();

  const int tid = threadIdx.x;
  byte* const dst = d_decoded_all + ((std::size_t)b * (std::size_t)n_chunks + (std::size_t)c) * CS;
  long long* const dst_l = (long long*)dst;
  if (csize < CS) {
    d_iRZE_1(csize, in, out, temp);
    __syncthreads();
    d_iBIT_4(csize, out, in, temp);
    __syncthreads();
    d_iDIFFMS_4(csize, in, out, temp);
    __syncthreads();
    for (int i = tid; i < CS / 8; i += TPB) dst_l[i] = out_l[i];
  } else {
    for (int i = tid; i < CS / 8; i += TPB) dst_l[i] = in_l[i];
  }
}

#undef WS

}  // namespace fpc_spratio_v178_ns

namespace burtscher_lc {

int query_lc_optimal_blocks_512() {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 160;
  return prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / 512);
}

LcGpuStageEncoder::LcGpuStageEncoder(std::size_t cap_floats)
    : grid_blocks(query_lc_optimal_blocks_512()), max_floats(cap_floats) {
  const std::size_t max_frames = (max_floats + 32767ULL) / 32768ULL + 1ULL;
  max_batch_chunks = max_frames * 9ULL;
  const std::size_t in_bytes = std::max<std::size_t>(max_floats * sizeof(float), max_batch_chunks * kLcChunkBytes);
  const std::size_t max_chunks = (in_bytes + fpc_spratio_v178_ns::CS - 1) / fpc_spratio_v178_ns::CS;
  const std::size_t enc_cap = std::max<std::size_t>(
      kMaxSuperEncBytes,
      4 * sizeof(long long) + max_chunks * sizeof(unsigned short) + max_chunks * fpc_spratio_v178_ns::CS + 4096ULL);
  if (cudaMalloc(&d_in, in_bytes) != cudaSuccess) throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_in");
  if (cudaMalloc(&d_enc, enc_cap) != cudaSuccess) throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_enc");
  if (cudaMalloc(&d_encsize, sizeof(int)) != cudaSuccess) throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_encsize");
  if (cudaMalloc(&d_carry, max_chunks * sizeof(int)) != cudaSuccess) throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_carry");
  if (cudaMalloc(&d_batch_chunks, max_batch_chunks * kLcChunkBytes) != cudaSuccess)
    throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_batch_chunks");
  if (cudaMalloc(&d_batch_csizes, max_batch_chunks * sizeof(unsigned short)) != cudaSuccess)
    throw std::runtime_error("LcGpuStageEncoder cudaMalloc d_batch_csizes");
  total_device_alloc_bytes = in_bytes + enc_cap + sizeof(int) + max_chunks * sizeof(int) +
                             max_batch_chunks * (kLcChunkBytes + sizeof(unsigned short));
}

LcGpuStageEncoder::~LcGpuStageEncoder() {
  if (d_batch_csizes) cudaFree(d_batch_csizes);
  if (d_batch_chunks) cudaFree(d_batch_chunks);
  if (d_carry) cudaFree(d_carry);
  if (d_encsize) cudaFree(d_encsize);
  if (d_enc) cudaFree(d_enc);
  if (d_in) cudaFree(d_in);
}

void LcGpuStageEncoder::encode_fpcompress_spratio(const float* h_in,
                                                  std::size_t n_floats,
                                                  std::vector<std::uint8_t>& out) {
  if (n_floats == 0 || n_floats > max_floats) throw std::runtime_error("fpc_spratio invalid n_floats");
  const int insize = static_cast<int>(n_floats * sizeof(float));
  const int chunks = (insize + fpc_spratio_v178_ns::CS - 1) / fpc_spratio_v178_ns::CS;
  const int maxsize = static_cast<int>(sizeof(int) + chunks * sizeof(unsigned short) + chunks * fpc_spratio_v178_ns::CS + 64);

  cudaMemcpy(d_in, h_in, insize, cudaMemcpyHostToDevice);
  cudaMemset(d_carry, 0, chunks * sizeof(int));
  fpc_spratio_v178_ns::d_reset_enc<<<1, 1>>>();
  fpc_spratio_v178_ns::d_encode<<<grid_blocks, fpc_spratio_v178_ns::TPB>>>(d_in, insize, d_enc, d_encsize, d_carry);
  if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("fpc_spratio d_encode failed");

  int encsize = 0;
  cudaMemcpy(&encsize, d_encsize, sizeof(int), cudaMemcpyDeviceToHost);
  if (encsize <= 0 || encsize > maxsize) throw std::runtime_error("fpc_spratio invalid encsize");
  out.resize(static_cast<std::size_t>(encsize));
  cudaMemcpy(out.data(), d_enc, encsize, cudaMemcpyDeviceToHost);
}

void LcGpuStageEncoder::encode_fpcompress_spratio_batch_nx16k(const float* h_blocks,
                                                              int n_blocks,
                                                              int n_chunks_per_block,
                                                              std::vector<std::vector<std::uint8_t>>& out_frames) {
  if (n_blocks <= 0) { out_frames.clear(); return; }
  if (n_chunks_per_block < 1 || n_chunks_per_block > 32) throw std::runtime_error("fpc_spratio_batch_nx16k invalid n_chunks");
  const std::size_t total_chunks = static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(n_chunks_per_block);
  if (total_chunks > max_batch_chunks) throw std::runtime_error("fpc_spratio_batch_nx16k exceeds max_batch_chunks");
  const std::size_t total_bytes = total_chunks * kLcChunkBytes;

  if (cudaMemcpy(d_in, h_blocks, total_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    throw std::runtime_error("fpc_spratio_batch_nx16k H2D failed");

  dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(n_chunks_per_block), 1u);
  fpc_spratio_v178_ns::k_encode_batch_nx16k_chunks<<<grid, fpc_spratio_v178_ns::TPB>>>(
      d_in, d_batch_chunks, d_batch_csizes, n_blocks, n_chunks_per_block);
  if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("fpc_spratio_batch_nx16k kernel failed");

  std::vector<unsigned short> h_csizes(total_chunks);
  std::vector<std::uint8_t> h_chunks(total_bytes);
  cudaMemcpy(h_csizes.data(), d_batch_csizes, total_chunks * sizeof(unsigned short), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_chunks.data(), d_batch_chunks, total_bytes, cudaMemcpyDeviceToHost);

  const int raw_insize = n_chunks_per_block * static_cast<int>(kLcChunkBytes);
  const std::size_t hdr_bytes = sizeof(int) + static_cast<std::size_t>(n_chunks_per_block) * sizeof(unsigned short);
  out_frames.resize(static_cast<std::size_t>(n_blocks));
#pragma omp parallel for schedule(static)
  for (int b = 0; b < n_blocks; ++b) {
    const unsigned short* cs = h_csizes.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(n_chunks_per_block);
    std::size_t data_len = 0;
    for (int c = 0; c < n_chunks_per_block; ++c) data_len += cs[c];
    auto& frm = out_frames[b];
    frm.resize(hdr_bytes + data_len);
    std::memcpy(frm.data(), &raw_insize, sizeof(int));
    std::memcpy(frm.data() + sizeof(int), cs, static_cast<std::size_t>(n_chunks_per_block) * sizeof(unsigned short));
    std::size_t off = hdr_bytes;
    for (int c = 0; c < n_chunks_per_block; ++c) {
      std::memcpy(frm.data() + off,
                  h_chunks.data() + (static_cast<std::size_t>(b) * static_cast<std::size_t>(n_chunks_per_block) + static_cast<std::size_t>(c)) * kLcChunkBytes,
                  cs[c]);
      off += cs[c];
    }
  }
}

void LcGpuStageEncoder::encode_fpcompress_spratio_batch_128k(const float* h_bricks,
                                                             int n_bricks,
                                                             std::vector<std::vector<std::uint8_t>>& out_frames) {
  encode_fpcompress_spratio_batch_nx16k(h_bricks, n_bricks, 8, out_frames);
}

void fpcompress_spratio_decode_stream(const std::uint8_t* d_encoded,
                                      float* d_decoded_f32,
                                      int* d_dec_counter,
                                      int* d_outsize_scratch,
                                      int grid_blocks,
                                      cudaStream_t stream) {
  cudaMemsetAsync(d_dec_counter, 0, sizeof(int), stream);
  fpc_spratio_v178_ns::d_decode_stream<<<grid_blocks, fpc_spratio_v178_ns::TPB, 0, stream>>>(
      d_encoded, reinterpret_cast<unsigned char*>(d_decoded_f32), d_dec_counter, d_outsize_scratch);
}

void fpcompress_spratio_decode_batch_nx16k_stream(const std::uint8_t* d_coal_comp,
                                                  const std::uint32_t* d_item_offs,
                                                  float* d_decoded_f32,
                                                  int n_blocks,
                                                  int n_chunks_per_block,
                                                  cudaStream_t stream) {
  if (n_blocks <= 0) return;
  dim3 grid(static_cast<unsigned int>(n_blocks), static_cast<unsigned int>(n_chunks_per_block), 1u);
  fpc_spratio_v178_ns::k_decode_batch_nx16k_chunks<<<grid, fpc_spratio_v178_ns::TPB, 0, stream>>>(
      d_coal_comp, d_item_offs, reinterpret_cast<unsigned char*>(d_decoded_f32), n_blocks, n_chunks_per_block);
}

void fpcompress_spratio_decode_batch_128k_stream(const std::uint8_t* d_coal_comp,
                                                 const std::uint32_t* d_item_offs,
                                                 float* d_decoded_f32,
                                                 int n_bricks,
                                                 cudaStream_t stream) {
  fpcompress_spratio_decode_batch_nx16k_stream(d_coal_comp, d_item_offs, d_decoded_f32, n_bricks, 8, stream);
}

std::vector<std::uint8_t> fpcompress_spratio_compress_host_cpu(const float* h_in, int n_chunks) {
  if (n_chunks < 1 || n_chunks > 32) throw std::runtime_error("fpcompress_spratio_compress_host_cpu invalid n_chunks");
  alignas(64) unsigned char buf_a[kLcChunkBytes];
  alignas(64) unsigned char buf_b[kLcChunkBytes];
  std::vector<unsigned short> csizes(static_cast<std::size_t>(n_chunks), 0u);
  std::vector<std::uint8_t> payload;
  payload.reserve(static_cast<std::size_t>(n_chunks) * kLcChunkBytes);

  const auto* src_all = reinterpret_cast<const unsigned char*>(h_in);
  for (int c = 0; c < n_chunks; ++c) {
    const unsigned char* src = src_all + static_cast<std::size_t>(c) * kLcChunkBytes;
    std::memcpy(buf_a, src, kLcChunkBytes);
    int csize = static_cast<int>(kLcChunkBytes);
    fpc_spratio_v178_ns::h_DIFFMS_4(csize, buf_a, buf_b);
    fpc_spratio_v178_ns::h_BIT_4(csize, buf_b, buf_a);
    const bool good = fpc_spratio_v178_ns::h_RZE_1(csize, buf_a, buf_b);
    if (good && csize > 0 && static_cast<std::size_t>(csize) < kLcChunkBytes) {
      csizes[c] = static_cast<unsigned short>(csize);
      payload.insert(payload.end(), buf_b, buf_b + csize);
    } else {
      csizes[c] = static_cast<unsigned short>(kLcChunkBytes);
      payload.insert(payload.end(), src, src + kLcChunkBytes);
    }
  }
  const int raw_insize = n_chunks * static_cast<int>(kLcChunkBytes);
  const std::size_t hdr_bytes = sizeof(int) + static_cast<std::size_t>(n_chunks) * sizeof(unsigned short);
  std::vector<std::uint8_t> out(hdr_bytes + payload.size());
  std::memcpy(out.data(), &raw_insize, sizeof(int));
  std::memcpy(out.data() + sizeof(int), csizes.data(), static_cast<std::size_t>(n_chunks) * sizeof(unsigned short));
  std::memcpy(out.data() + hdr_bytes, payload.data(), payload.size());
  return out;
}

void fpcompress_spratio_decompress_host_cpu(const std::uint8_t* comp, std::size_t comp_len, int n_chunks, float* h_out) {
  const std::size_t hdr_bytes = sizeof(int) + static_cast<std::size_t>(n_chunks) * sizeof(unsigned short);
  if (comp_len < hdr_bytes) throw std::runtime_error("fpcompress_spratio_decompress_host_cpu truncated header");
  int raw_insize = 0;
  std::memcpy(&raw_insize, comp, sizeof(int));
  if (raw_insize != n_chunks * static_cast<int>(kLcChunkBytes)) {
    throw std::runtime_error("fpcompress_spratio_decompress_host_cpu raw_insize mismatch");
  }
  std::vector<unsigned short> csizes(static_cast<std::size_t>(n_chunks));
  std::memcpy(csizes.data(), comp + sizeof(int), static_cast<std::size_t>(n_chunks) * sizeof(unsigned short));

  alignas(64) unsigned char buf_a[kLcChunkBytes];
  alignas(64) unsigned char buf_b[kLcChunkBytes];
  auto* dst_all = reinterpret_cast<unsigned char*>(h_out);
  std::size_t off = hdr_bytes;
  for (int c = 0; c < n_chunks; ++c) {
    int csize = static_cast<int>(csizes[c]);
    if (off + static_cast<std::size_t>(csize) > comp_len) throw std::runtime_error("fpcompress_spratio_decompress_host_cpu truncated");
    unsigned char* dst = dst_all + static_cast<std::size_t>(c) * kLcChunkBytes;
    if (static_cast<std::size_t>(csize) < kLcChunkBytes) {
      std::memcpy(buf_a, comp + off, static_cast<std::size_t>(csize));
      fpc_spratio_v178_ns::h_iRZE_1(csize, buf_a, buf_b);
      fpc_spratio_v178_ns::h_iBIT_4(csize, buf_b, buf_a);
      fpc_spratio_v178_ns::h_iDIFFMS_4(csize, buf_a, dst);
    } else {
      std::memcpy(dst, comp + off, kLcChunkBytes);
    }
    off += static_cast<std::size_t>(csizes[c]);
  }
}

}  // namespace burtscher_lc
