#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

mkdir -p target
out=$(mktemp -d target/kernel-unit.XXXXXXXX)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nv-rs-kernel-unit.XXXXXXXX")
pids=
trap 'rm -rf -- "$out" "$tmp"' EXIT
trap '[ -z "$pids" ] || kill $pids 2>/dev/null; exit 130' HUP INT TERM
export TMPDIR="$tmp"

cc=${CC:-cc}
. ./tools/host_rlib_env.sh
"$cc" -fPIC -std=c11 -Wall -Wextra -Werror -pthread -Itests/dma-mock \
    -c tests/dma-mock/ffi.c -o "$out/dma.o"
"$cc" -fPIC -std=c2x -Wall -Wextra -Werror -pthread -Itests/dma-mock \
    -c tests/kernel-unit/ffi.c -o "$out/kernel-unit.o"

"$RUSTC" --edition=2024 --test --crate-name nv_rs_kernel --cfg 'feature="host"' \
    src/nvidia/kernel/lib.rs --extern nv_rs_abi="$HOST_RLIB_DIR/libnv_rs_abi.rlib" \
    --extern nv_rs_core="$HOST_RLIB_DIR/libnv_rs_core.rlib" -L dependency="$HOST_RLIB_DIR" \
    -C link-arg="$out/dma.o" -C link-arg="$out/kernel-unit.o" -C link-arg=-lpthread -o "$out/kernel-tests"

if [ "$#" -gt 0 ]; then
    "$out/kernel-tests" "$@" --test-threads=1
    exit
fi

# The tests share process-wide fixtures, so a process runs them one at a time; separate processes share nothing.
shards=$(nproc 2>/dev/null || echo 1)
[ "$shards" -le 4 ] || shards=4
"$out/kernel-tests" --list --format terse >"$out/list" # not piped: a listing that dies halfway must stop the script
sed -n 's/: test$//p' "$out/list" >"$out/tests"
total=$(wc -l <"$out/tests")
[ "$total" -gt 0 ] || { echo "error: the kernel test binary lists no tests" >&2; exit 1; }
i=0
while [ "$i" -lt "$shards" ]; do
    mkdir "$tmp/$i"
    awk -v n="$shards" -v i="$i" 'NR % n == i' "$out/tests" >"$out/tests.$i"
    # shellcheck disable=SC2046 # test names are Rust paths: no spaces, no globs
    [ ! -s "$out/tests.$i" ] || TMPDIR="$tmp/$i" "$out/kernel-tests" --exact --test-threads=1 $(cat "$out/tests.$i") >"$out/log.$i" 2>&1 &
    pids="$pids $!"
    i=$((i + 1))
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
cat "$out"/log.*
# Every listed test must have run: a shard that selected fewer must not pass.
ran=$(sed -n 's/^test result: [A-Za-z]*\. \([0-9]*\) passed; \([0-9]*\) failed; \([0-9]*\) ignored;.*/\1 \2 \3/p' "$out"/log.* | awk '{ n += $1 + $2 + $3 } END { print n + 0 }')
echo "kernel unit tests: $ran of $total run in $shards processes"
[ "$ran" -eq "$total" ] || status=1
exit "$status"
