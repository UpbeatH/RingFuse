set -euo pipefail
source <(sed '/^do_build()/,$d' src/phase1/build_official.sh)
do_build(){
 test "$1" = tiledb
 f=git/vendor/libmagic-dev.deb
 if [ ! -e "$f" ];then curl -fLsS --max-time 90 https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/f/file/libmagic-dev_5.38-4_amd64.deb -o "$f";fi
 echo "390a6c0916738f3e3897401c78e2795b83a45c224dc0c4388aeb5230ff6ebe84  $f" |sha256sum -c -
 dpkg-deb -x "$f" "$D/magic"
 mkdir -p "$D/cmake-adapters"
 cd "$D/cmake-adapters"
 for lib in lz4 zstd;do
   if [ "$lib" = lz4 ];then target=lz4::lz4;else target=zstd::libzstd_shared;fi
   test -f /usr/lib/x86_64-linux-gnu/lib$lib.so
   printf 'if(NOT TARGET %s)\nadd_library(%s SHARED IMPORTED GLOBAL)\nset_target_properties(%s PROPERTIES IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/lib%s.so" INTERFACE_INCLUDE_DIRECTORIES "/usr/include")\nendif()\n' "$target" "$target" "$target" "$lib" > "$lib-config.cmake"
 done
 cd "$ROOT"
 conf tiledb -DTILEDB_SUPERBUILD=OFF -DTILEDB_WEBP=OFF -DTILEDB_TESTS=OFF -DTILEDB_WERROR=OFF -Dlz4_DIR="$D/cmake-adapters" -Dzstd_DIR="$D/cmake-adapters" -Dlibmagic_INCLUDE_DIR="$D/magic/usr/include" -Dlibmagic_DICTIONARY=/usr/share/misc/magic.mgc -Dlibmagic_LIBRARIES=/usr/lib/x86_64-linux-gnu/libmagic.so.1 -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
 make_target tiledb tiledb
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
