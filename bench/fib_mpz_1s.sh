#!/usr/bin/env bash
# Build and run the 1-second-largest-Fibonacci benchmark with GMP from nix-shell.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
SRC="$SCRIPT_DIR/fib_mpz_1s.c"
BIN="$ROOT_DIR/build/fib_mpz_1s"
STAMP="$ROOT_DIR/build/fib_mpz_1s.stamp"

build_only=0
args=()
for arg in "$@"; do
    if [ "$arg" = "--build-only" ]; then
        build_only=1
    else
        args+=("$arg")
    fi
done
if [ "${#args[@]}" -eq 0 ] && [ "$build_only" -eq 0 ]; then
    args=(--seconds 1 --samples 3)
fi

mkdir -p "$(dirname -- "$BIN")"

# GMP comes from nix-shell.  Explicit native tuning gives the small driver the
# best code on this host; NIX_ENFORCE_NO_NATIVE=0 keeps -march=native active.
CFLAGS=(
    -std=c11
    -O3
    -march=native
    -mtune=native
    -flto
    -fomit-frame-pointer
    -fno-plt
    -DNDEBUG
    -Wall
    -Wextra
)

source_fingerprint() {
    {
        sha256sum "$SRC"
        sha256sum "${BASH_SOURCE[0]}"
    } | sha256sum | awk '{print $1}'
}

current_fingerprint=$(source_fingerprint)
need_build=1
if [ -x "$BIN" ] && [ -f "$STAMP" ]; then
    recorded_fingerprint=$(cat "$STAMP" 2>/dev/null || true)
    if [ "$recorded_fingerprint" = "$current_fingerprint" ]; then
        need_build=0
    fi
fi

if [ "$need_build" -eq 1 ]; then
    printf 'CFLAGS=%s\n' "${CFLAGS[*]}" >&2
    rm -f "$STAMP"
    if ! NIX_ENFORCE_NO_NATIVE=0 nix-shell -p gmp --run \
        "gcc ${CFLAGS[*]} '$SRC' -lgmp -lm -o '$BIN'"; then
        rm -f "$STAMP"
        exit 1
    fi
    printf '%s\n' "$current_fingerprint" > "$STAMP"
fi

if [ "$build_only" -eq 1 ]; then
    exit 0
fi

exec "$BIN" "${args[@]}"
