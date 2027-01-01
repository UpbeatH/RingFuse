set -euo pipefail
test "$TMPDIR" = "$PWD/tmp"
test "$PWD" = "$ROOT"
export D=$PWD/build/vendor
export HOME=$D/home XDG_CACHE_HOME=$D/home/cache CMAKE_BUILD_PARALLEL_LEVEL=3 CCACHE_DISABLE=1 OMP_NUM_THREADS=3
mkdir -p "$HOME" "$XDG_CACHE_HOME"
export EXT=${RINGFUSE_EXT_PREFIX:-$PWD/build/vendor/external}
export AD=$EXT/ADIOS2/adios2-install SZ=$EXT/SZ3/install MG=$EXT/MGARDx/install
export GP=$D/gmp/usr/lib/x86_64-linux-gnu
export GI=$D/gmp/usr/include/x86_64-linux-gnu
conf(){
 local name=$1; shift
 cmake -S "$D/$name-src" -B "$D/$name-b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$D/$name-prefix" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON "$@"
}
make_target(){ local name=$1;shift; cmake --build "$D/$name-b" --target "$@" --parallel 3; }
cc(){ /usr/bin/g++-9 -std=c++17 -fopenmp -ffp-contract=off -O3 -I"$SZ/include" -I"$MG/include" -I"$AD/include" -I/usr/include/x86_64-linux-gnu/mpich -L"$AD/lib" -L"$SZ/lib" -Wl,-rpath,"$AD/lib:$SZ/lib" "$@" -lzstd; }
do_build(){
case $1 in
hsz) conf hsz;make_target hsz curl_szp_3d derivative_szp_3d ;;
qoi) cc -I"$D/qoi-src/include" "$D/qoi-src/test/halfing_Vtot.cpp" -o "$D/qoi_vtot" ;;
prodm) cc -I"$D/prodm-src/include" -I"$EXT/SZ2/install/include" -I"$EXT/MGARD/install-serial/include" "$D/prodm-src/app/GE/sequential/halving_Vtot.cpp" -o "$D/prodm_vtot" ;;
stz) cc -I"$SZ/include/SZ3/api" "$D/stz-src/src/rd-box.cpp" -o "$D/stz_box" ;;
blosc) conf blosc -DBUILD_STATIC=OFF -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PLUGINS=OFF;make_target blosc blosc2 ;;
tiledb) conf tiledb -DTILEDB_SUPERBUILD=OFF -DTILEDB_WEBP=OFF -DTILEDB_TESTS=OFF -DTILEDB_WERROR=OFF;make_target tiledb tiledb ;;
zfp) conf zfp -DBUILD_TESTING=OFF -DBUILD_UTILITIES=OFF -DBUILD_EXAMPLES=OFF;make_target zfp zfp ;;
symengine) conf symengine -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DGMP_INCLUDE_DIR="$GI" -DGMP_LIBRARY=/usr/lib/x86_64-linux-gnu/libgmp.so.10 -DBUILD_TESTS=OFF -DBUILD_BENCHMARKS=OFF -DWITH_SYMENGINE_THREAD_SAFE=ON;make_target symengine symengine ;;
*) exit 3;;
esac
}
if [ "$1" = --worker ];then
 shift
 set -x
 do_build "$1"
 exit 0
fi
for n in "$@";do
 a=out/vendor/$n.$REV
 test ! -e "$a.start"
 date -Iseconds >"$a.start"
 if /usr/bin/time -v -o "$a.time" timeout 4900 bash "$0" --worker "$n" >"$a.log" 2>&1;then rc=0;else rc=$?;fi
 date -Iseconds >"$a.end"
 echo "$rc" >"$a.status"
 echo "$a $rc"
done
