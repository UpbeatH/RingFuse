#!/bin/bash
set -euo pipefail
test "$PWD" = "$ROOT";test "$TMPDIR" = "$PWD/tmp"
export GIT_TERMINAL_PROMPT=0
mkdir -p git/vendor out/vendor build/vendor
retry(){
 local t
 for t in 0 5 15 30;do
  if ((t));then sleep "$t";fi
  "$@" && return 0
 done
 return 1
}
get(){
 local base=$1 rev=$2 name=$3
 local d=git/vendor/$name url=https://github.com/$base.git
 if [ ! -e "$d" ];then git init -q --bare "$d";git -C "$d" remote add origin "$url"; fi
 test "$(git -C "$d" remote get-url origin)" = "$url"
 if [ ! -f "out/vendor/$name.id" ];then
  retry git -C "$d" -c gc.auto=0 fetch --no-tags -q --depth=1 origin "$rev" || return 1
  h=$(git -C "$d" rev-parse FETCH_HEAD^{commit})
  if [[ $rev =~ ^[0-9a-f]{40}$ ]];then test "$h" = "$rev" || return 1;fi
  printf '%s %s %s\n' "$h" "$base" "$rev" > "out/vendor/$name.id"
 fi
 cat out/vendor/$name.id
 h=$(cut -d' ' -f1 "out/vendor/$name.id")
 git -C "$d" ls-tree -rl "$h" > "out/vendor/$name.list"
}
while read -r base rev name;do
 date -Is
 get "$base" "$rev" "$name" || echo "FAILED $name"
done <<'UPSTREAM'
xuanwu02/homoApplication 40c77284c339c820f9b5a105f205fb72e2701162 hsz
ningyan11/Eureka 1556b804996bb119afa4317e1c977d8fb8ffac78 eureka
JLiu-1/QPET-Artifact 5d17cb1647caf001bd7355c617856c72c4b6475e qpet
Linus-Li-1037/qoi-control b03856490dd2f123e17c404fc0a2f48a7392dd03 qoi
Linus-Li-1037/ProDM 680b744232fa40598a73c9aae6dffdf87e45d6b8 prodm
FabioGrosso/SC25-STZ refs/tags/v0.2.0 stz
Blosc/c-blosc2 refs/tags/v2.15.2 blosc
TileDB-Inc/TileDB refs/tags/2.24.2 tiledb
UPSTREAM
date -Is
