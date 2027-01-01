# RingFuse Published Measurement Summaries & Trial Accounting

This directory contains the aggregated measurement tables consumed by `figures/render_rp3_fair3d_figures.py` and reported in the paper:

- `IOEQ_TABLES.json` — Equal-concurrency (`20` physical cores, `depth=20`, 3 independent physical archive builds `b1..b3`) cold NVMe evaluation summary across all `28` dataset/family/operator/selectivity/cap strata (`137` published method cells covering `1,005` unique call slots, plus `19` error-bound / `QPET` accuracy-audit slots = `1,024` completed slots).
- `CAPABILITY_MATRIX.tsv` — Method capability, storage layout, and exactness contract matrix.

## Exact Trial Accounting Across Phases

1. **Phase-8 Equal-Concurrency Ledger (`1,168` total logged invocations)**:
   - `1,005` completed equal-concurrency main-matrix runs across `137` method cells (`Tables 2, 3, 4-top, 5-top` and `Figures 1(c), 4, 5(a), 6(a), 7`), all verified against registered reference bitmask SHA-256 digests (`FP + FN = 0`) with initial `mincore() == 0`;
   - `19` completed Nyx error-bound sweep (`10^-2, 10^-3, 10^-4` across `QPET`, `HSZ`, `SZ3`: `9` runs) and `QPET` explicit `-3 512 512 18` slab-dimension runs (`10` runs) populating `Figure 1(a)`, `Table 5`, and `Figure 7`;
   - `84` raw NVMe / NFSv4.2 storage bandwidth calibration runs (`drive.cpp`);
   - `60` excluded `S4` (`HDF5 1.14.6` custom chunk reader) attempts (`48` completed + `12` Runko `64 MiB` cgroup OOMs at `1%` and `10%`). Post-run profiling revealed that our Phase-8 `S4` C++ driver called `H5Dget_chunk_info_by_coord` inside an unindexed per-chunk loop ($O(C^2)$ metadata traversal over $32{,}768$--$64{,}000$ chunks, spending `88%--94%` of wall time in metadata lookup rather than I/O or Zstd-3 decode). To avoid penalizing `HDF5` with a harness-level wrapper bug, all `8` `S4` cells (`60` trials) are omitted from `IOEQ_TABLES.json` and the paper's equal-I/O tables; native multi-threaded `HDF5-Zstd3` (`16T` chunk streaming without `H5Dget_chunk_info_by_coord`) is reported in `Tables 4` and `6(A)`.
2. **Phase-4 & Phase-5 Complementary Audits (`754` completed cold runs)**:
   - `5.86 GiB` 6-field Runko MHD streaming (`128 MiB` cap), cold-client `1 GbE NFSv4.2` crossover (`Table 4-bottom`, `Figure 6(b)`), archival `RF-TwoTier-CPU` (`Table 2`), compiled official upstream repository runs (`Table 5`, `Figure 7`), `160` coupled exact-mask + 3-integral runs (`4` selectivities $\times$ `2` datasets $\times$ `4` methods $\times$ `n=5`, with the `1%` slice plus `PFPL-Col`/`ZFP-Col` shown in `Table 6(A)` and `Figure 8(a)`), `18`-plane GPU ring vs. 9-derivative HBM2 `Mat3D` (`Table 6(B)`), and `1..32` thread EVEX scaling (`Figure 8(b)`).

Combining the `1,024` completed Phase-8 evaluation & accuracy runs with the `754` completed Phase-4/5 runs yields the **`1,778` completed cold query runs** (`1,838` total attempted query invocations including the `60` excluded `S4` trials, plus `84` drive calibration runs) documented in Section 4.1.
