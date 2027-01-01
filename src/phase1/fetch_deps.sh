set -euo pipefail
source <(sed '/^while read -r base/,$d' src/phase1/fetch_official.sh)
get LLNL/zfp refs/tags/1.0.1 zfp
get symengine/symengine refs/tags/v0.12.0 symengine
g=libgmp-dev
url=https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/g/gmp/libgmp-dev_6.2.0+dfsg-4ubuntu0.1_amd64.deb
h=ef7bf3c61ed7b990bf7fc613e78fd995920159cba9dc36dcdfcf26b81904adc2
f=git/vendor/$g.deb
if [[ ! -e $f ]];then
 curl -fLsS --max-time 90 "$url" -o "$f"
fi
echo "$h  $f" | sha256sum -c -
dpkg-deb -x "$f" build/vendor/gmp
sha256sum build/vendor/gmp/usr/lib/x86_64-linux-gnu/libgmp.a /usr/lib/x86_64-linux-gnu/libgmp.so.10
