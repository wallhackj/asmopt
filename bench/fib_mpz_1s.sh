#!/usr/bin/env bash
# Build and run the 1-second-largest-Fibonacci benchmark with GMP from nix-shell.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
SRC="$SCRIPT_DIR/fib_mpz_1s.c"
BIN="$ROOT_DIR/build/fib_mpz_1s"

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

printf 'CFLAGS=%s\n' "${CFLAGS[*]}" >&2
NIX_ENFORCE_NO_NATIVE=0 nix-shell -p gmp --run \
    "gcc ${CFLAGS[*]} '$SRC' -lgmp -lm -o '$BIN'"

exec "$BIN" --seconds 1 --samples 3
