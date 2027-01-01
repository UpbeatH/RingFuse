#!/bin/bash
source src/phase8/flags8.sh
set -x
case "$1" in
 raw) "${cpp[@]}" "$src/raw_ioeq.cpp" -o "$ts/raw";;
 tile)
  lib=$v/tiledb-b/tiledb
  "${cpp[@]}" -DUSE_TILE -I"$v/tiledb-b/dist-in-build/include" "$src/blocks_ioeq.cpp" -L"$lib" -Wl,-rpath,"$lib" -ltiledb -lzstd -o "$ts/tile";;
 blosc)
  lib=$v/blosc-b/blosc
  "${cpp[@]}" -DUSE_BLOSC -I"$v/blosc-src/include" "$src/blocks_ioeq.cpp" -L"$lib" -Wl,-rpath,"$lib" -lblosc2 -lzstd -o "$ts/blosc";;
 hdf|uhdf)
  opt=();if [[ $1 == uhdf ]];then opt+=(-DPROCEDURAL_ONLY);fi
  "${cpp[@]}" "${opt[@]}" "$src/hdf8.cpp" "${hdf[@]}" -o "$d/$1";;
 tshdf) "${cpp[@]}" "$src/hdf_ioeq.cpp" "${hdf[@]}" -o "$ts/hdf";;
 uzone) "${cpp[@]}" -DPROCEDURAL_ONLY "$src/zone8.cpp" "$src/host_only.cpp" -lzstd -o "$d/uzone";;
 check|drive) "${cpp[@]}" "$src/$1.cpp" -o "$d/$1";;
 *) exit 2;;
esac
