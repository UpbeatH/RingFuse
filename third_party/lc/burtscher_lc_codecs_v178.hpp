#pragma once
// Official Upstream BSD-3 LC GPU Codecs (FPcompress / PFPL) by Martin Burtscher et al.
//   1. FPcompress (ASPLOS '25, Azami et al.):
//      - SPratio (fp32): DIFFMS_4 -> BIT_4 -> RZEa_1
//          * 4.00 MiB Super-Frame Mode (encode_fpcompress_spratio / fpcompress_spratio_decode_stream)
//          * 128 KiB Brick-Granular Batched GPU Mode (encode_fpcompress_spratio_batch_128k /
//            fpcompress_spratio_decode_batch_128k_stream)
//          * Generalized N x 16 KiB (32K, 64K, 128K, 256K, 512K) Matched-Granularity Batched GPU Mode
//            (encode_fpcompress_spratio_batch_nx16k / fpcompress_spratio_decode_batch_nx16k_stream:
//            dim3(n_blocks, n_chunks) zero-atomic batched decode, byte-for-byte official FPcompress wire format!)
//      - DPratio (fp64): DIFFMS_8 -> RARE_8 -> RAZE_8
//   2. PFPL (IPDPS '25, Fallin et al.):
//      - f32_abs (fp32): QABS_4 -> DIFFNB_4 -> BIT_4 -> RZE_1
//   3. V100S GPU Batched LexCert Frame Encoders (encode_lexcert_nx16k_batch_gpu / encode_lexcert_147k_f64_batch_gpu /
//      encode_lexcert_gran_batch_gpu for 1..32 chunks = 16 KiB..512 KiB).

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

namespace burtscher_lc {

constexpr std::size_t kLcChunkBytes = 16384ULL;
constexpr std::size_t kMaxSuperFloats = 32ULL * 32768ULL;                         // 4.00 MiB raw (32 x 128 KiB bricks)
constexpr std::size_t kMaxSuperDoubles = 32ULL * 16384ULL;                        // 4.00 MiB raw (32 x 128 KiB fp64 bricks)
constexpr std::size_t kMaxSuperChunks = (kMaxSuperFloats * 4ULL) / kLcChunkBytes; // 256 chunks
constexpr std::size_t kMaxSuperEncBytes = 4325376ULL;                             // 4.125 MiB (4K-aligned worst-case bound)
constexpr std::size_t kMaxBrick128KEncBytes = 135168ULL;                          // 132 KiB worst-case 4K-aligned 128 KiB brick

inline std::size_t max_gran_enc_bytes(int n_chunks) {
  return ((static_cast<std::size_t>(n_chunks) * kLcChunkBytes + 512ULL + 4095ULL) & ~4095ULL);
}

int query_lc_optimal_blocks_512();

struct LcGpuStageEncoder {
  unsigned char* d_in = nullptr;
  unsigned char* d_enc = nullptr;
  int* d_encsize = nullptr;
  int* d_carry = nullptr;
  unsigned char* d_batch_chunks = nullptr;
  unsigned short* d_batch_csizes = nullptr;
  int grid_blocks = 160;
  std::size_t max_floats = 0;
  std::size_t max_batch_chunks = 0;
  std::size_t total_device_alloc_bytes = 0;

  explicit LcGpuStageEncoder(std::size_t cap_floats = 512ULL * 32768ULL);
  ~LcGpuStageEncoder();
  LcGpuStageEncoder(const LcGpuStageEncoder&) = delete;
  LcGpuStageEncoder& operator=(const LcGpuStageEncoder&) = delete;

  // 4 MiB Super-Frame Official Encoders
  void encode_fpcompress_spratio(const float* h_in, std::size_t n_floats, std::vector<std::uint8_t>& out);
  void encode_fpcompress_dpratio(const double* h_in, std::size_t n_doubles, std::vector<std::uint8_t>& out);
  void encode_pfpl_f32_abs(const float* h_in, std::size_t n_floats, float abs_eb, std::vector<std::uint8_t>& out);

  // 128 KiB Brick-Granular Batched Official FPcompress GPU Encoders
  void encode_fpcompress_spratio_batch_128k(const float* h_bricks,
                                            int n_bricks,
                                            std::vector<std::vector<std::uint8_t>>& out_frames);
  void encode_fpcompress_dpratio_batch_128k(const double* h_bricks,
                                            int n_bricks,
                                            std::vector<std::vector<std::uint8_t>>& out_frames);

  // Generalized N x 16 KiB (n_chunks in 1..32, e.g. 32K/64K/128K/256K/512K) Batched Official FPcompress GPU Encoder
  void encode_fpcompress_spratio_batch_nx16k(const float* h_blocks,
                                             int n_blocks,
                                             int n_chunks_per_block,
                                             std::vector<std::vector<std::uint8_t>>& out_frames);

  // V100S GPU Batched LexCert Frame Encoders
  void encode_lexcert_nx16k_batch_gpu(const std::uint8_t* h_raw_packets,
                                      int n_frames,
                                      int n_chunks_per_frame,
                                      const std::uint64_t* h_mode_masks,
                                      std::uint32_t magic,
                                      std::vector<std::vector<std::uint8_t>>& out_frames);
  void encode_lexcert_147k_f64_batch_gpu(const std::uint8_t* h_raw_packets_147k,
                                         int n_frames,
                                         std::uint32_t magic,
                                         std::vector<std::vector<std::uint8_t>>& out_frames);
  void encode_lexcert_gran_batch_gpu(const std::uint8_t* h_raw_packets,
                                     int n_frames,
                                     int n_chunks_per_frame,
                                     const std::uint64_t* h_slab_masks4, // 4 x uint64_t per frame (up to 256 slabs)
                                     std::vector<std::vector<std::uint8_t>>& out_frames);
};

// 4 MiB Super-Frame Official Decoders
void fpcompress_spratio_decode_stream(const std::uint8_t* d_encoded,
                                      float* d_decoded_f32,
                                      int* d_dec_counter,
                                      int* d_outsize_scratch,
                                      int grid_blocks,
                                      cudaStream_t stream);

void fpcompress_dpratio_decode_stream(const std::uint8_t* d_encoded,
                                      double* d_decoded_f64,
                                      int* d_dec_counter,
                                      int* d_outsize_scratch,
                                      int grid_blocks,
                                      cudaStream_t stream);

void pfpl_f32_abs_decode_stream(const std::uint8_t* d_encoded,
                                float* d_decoded_f32,
                                int* d_dec_counter,
                                int* d_outsize_scratch,
                                int grid_blocks,
                                cudaStream_t stream);

// 128 KiB & Generalized N x 16 KiB Batched Official FPcompress GPU Decoders
void fpcompress_spratio_decode_batch_128k_stream(const std::uint8_t* d_coal_comp,
                                                 const std::uint32_t* d_item_offs,
                                                 float* d_decoded_f32,
                                                 int n_bricks,
                                                 cudaStream_t stream);

void fpcompress_spratio_decode_batch_nx16k_stream(const std::uint8_t* d_coal_comp,
                                                  const std::uint32_t* d_item_offs,
                                                  float* d_decoded_f32,
                                                  int n_blocks,
                                                  int n_chunks_per_block,
                                                  cudaStream_t stream);

void fpcompress_dpratio_decode_batch_128k_stream(const std::uint8_t* d_coal_comp,
                                                 const std::uint32_t* d_item_offs,
                                                 double* d_decoded_f64,
                                                 int n_bricks,
                                                 cudaStream_t stream);

// Pure CPU Host Official FPcompress-SPratio Wire-Compatible Helpers (0 CUDA calls — safe for --stage cpu_selftest!)
std::vector<std::uint8_t> fpcompress_spratio_compress_host_cpu(const float* h_in, int n_chunks);
void fpcompress_spratio_decompress_host_cpu(const std::uint8_t* comp, std::size_t comp_len, int n_chunks, float* h_out);

}  // namespace burtscher_lc
