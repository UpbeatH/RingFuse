source src/phase8/flags8.sh
set -x
"${cu[@]}" "$src/stream_verified.cu" "${device[@]}" -o "$d/stream_verified"
"${cu[@]}" -DLIB_ONLY8 -c "$src/stream_verified.cu" -o "$d/stream_verified.o"
"${cpp[@]}" -c "$src/zone_verified.cpp" -o "$d/zone_verified.o"
"${cu[@]}" "$d/zone_verified.o" "$d/stream_verified.o" "${device[@]}" -lzstd -o "$d/zone_verified"
