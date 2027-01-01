#!/bin/bash
source src/phase8/flags8.sh
set -x
case "$1" in
 cpu|ucpu)
  opt=();if [[ $1 == ucpu ]];then opt+=(-DPROCEDURAL_ONLY);fi
  "${cpp[@]}" "${opt[@]}" "$src/cpu8.cpp" -o "$d/$1";;
 stream) "${cu[@]}" "$src/stream8.cu" "${device[@]}" -o "$d/$1";;
 zone)
  "${cu[@]}" -DLIB_ONLY8 -c "$src/stream8.cu" -o "$d/stream.o"
  "${cpp[@]}" -c "$src/zone8.cpp" -o "$d/zone.o"
  "${cu[@]}" "$d/zone.o" "$d/stream.o" "${device[@]}" -lzstd -o "$d/$1";;
 tier) "${cu[@]}" "$src/tier8.cu" "${device[@]}" -o "$d/$1";;
 uzone) "${cpp[@]}" -DPROCEDURAL_ONLY "$src/zone8.cpp" "$src/host_only.cpp" -lzstd -o "$d/uzone";;
 drive) "${cpp[@]}" "$src/drive.cpp" -o "$d/drive";;
 *) exit 2;;
esac
