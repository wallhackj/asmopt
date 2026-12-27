"""asmopt command line: analyze a binary and optionally serve `viz=1`.

Examples:
    python3 -m asmopt build/fib_mpz main
    python3 -m asmopt build/fib_mpz main viz=1
    python3 -m asmopt build/fib_mpz main --viz=1 --out build/fib_mpz.html
    python3 -m asmopt build/prog main --synthesize=1 --simd=avx2
    python3 -m asmopt build/prog main --synthesize=1 --rewrite=build/prog.opt

`viz=1` serves the asmopt control-flow page on http://localhost:8585/.
`--synthesize=1` runs the equivalenced-checked instruction superoptimizer
over the selected function; nothing about the default output changes.
"""
from __future__ import annotations

import argparse
import http.server
import json
import sys
import urllib.parse
from pathlib import Path

from asmopt.analyze import load_functions, summarize
from asmopt.parse import render

DEFAULT_PORT = 8585
_KNOWN_KEYS = {"viz", "port", "host", "out",
               "synthesize", "simd", "cpu", "features",
               "min-window", "max-window", "max-candidates",
               "rewrite", "synth-json",
               "cfg-layout", "branch-distance", "branch-relaxation",
               "max-layout-candidates", "max-layout-iterations",
               "max-block-moves", "max-function-size",
               "target-cpu", "objective", "layout-json"}


def parse_args(argv: list[str]):
    normalized: list[str] = []
    bool_flags = {"--cfg-layout", "--branch-distance", "--branch-relaxation"}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in bool_flags:
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if nxt in ("0", "1"):
                normalized.append(f"{token}={nxt}")
                i += 2
                continue
            normalized.append(f"{token}=1")
            i += 1
            continue
        if "=" in token:
            key, value = token.split("=", 1)
            if key.lstrip("-") in _KNOWN_KEYS:
                normalized.append(f"--{key.lstrip('-')}={value}")
                i += 1
                continue
        normalized.append(token)
        i += 1

    ap = argparse.ArgumentParser(
        prog="asmopt",
        description="Analyze a function with asmopt; viz=1 serves localhost:8585.",
    )
    ap.add_argument("path", help="binary or .dis/.s file")
    ap.add_argument("symbol", nargs="?", help="function symbol to analyze")
    ap.add_argument("--symbol", dest="symbol_flag",
                    help="function symbol (alternative to positional)")
    ap.add_argument("--viz", type=int, choices=(0, 1), default=0,
                    help="1 = serve the visualization on --port")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address for viz=1 (default: localhost only)")
    ap.add_argument("--out", help="also write the HTML page to this file")
    ap.add_argument("--list", action="store_true", help="list functions")
    ap.add_argument("--synthesize", type=int, choices=(0, 1), default=0,
                    help="1 = run equivalent-preserving instruction synthesis")
    ap.add_argument("--simd", default="SSE2",
                    help="SIMD level allowed during synthesis "
                         "(none|SSE2|SSE4.2|AVX|AVX2|AVX512)")
    ap.add_argument("--cpu", default="znver1",
                    help="microarchitecture cost model for synthesis")
    ap.add_argument("--features", default="",
                    help="comma-separated extra ISA features, e.g. FMA,VAES")
    ap.add_argument("--min-window", type=int, default=2,
                    help="minimum instruction window (>= 2)")
    ap.add_argument("--max-window", type=int, default=5,
                    help="maximum instruction window (2..5)")
    ap.add_argument("--max-candidates", type=int, default=1000,
                    help="candidate evaluation budget per function")
    ap.add_argument("--rewrite", metavar="OUT",
                    help="write a patched ELF copy to OUT (requires "
                         "--synthesize=1 or a layout flag)")
    ap.add_argument("--synth-json", metavar="PATH",
                    help="also write the full synthesis report as JSON")
    ap.add_argument("--cfg-layout", nargs="?", const=1, type=int,
                    choices=(0, 1), default=None,
                    help="enable CFG block layout optimization (CBLO)")
    ap.add_argument("--branch-distance", nargs="?", const=1, type=int,
                    choices=(0, 1), default=None,
                    help="enable branch distance/encoding optimization (BDEO)")
    ap.add_argument("--branch-relaxation", nargs="?", const=1, type=int,
                    choices=(0, 1), default=None,
                    help="enable iterative rel32/rel8 branch relaxation")
    ap.add_argument("--max-layout-candidates", type=int, default=64,
                    help="layout candidate evaluation budget per function")
    ap.add_argument("--max-layout-iterations", type=int, default=8,
                    help="layout local-search iteration budget")
    ap.add_argument("--max-block-moves", type=int, default=64,
                    help="layout local-search block move budget")
    ap.add_argument("--max-function-size", type=int, default=0,
                    help="maximum candidate function size in bytes (0=unlimited)")
    ap.add_argument("--target-cpu", default=None,
                    help="microarchitecture for the layout cost model "
                         "(overrides --cpu)")
    ap.add_argument("--objective", choices=("performance", "size"),
                    default="performance",
                    help="layout acceptance objective")
    ap.add_argument("--layout-json", metavar="PATH",
                    help="also write the full layout/branch report as JSON")
    return ap.parse_args(normalized)


def make_server(html_text: str, host: str = "127.0.0.1",
                port: int = DEFAULT_PORT) -> http.server.ThreadingHTTPServer:
    page = html_text.encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self._send(page)
            else:
                self._send(b"not found\n", 404)

        def do_HEAD(self) -> None:
            self.do_GET()

        def log_message(self, fmt, *args) -> None:
            pass

    class Server(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    return Server((host, port), Handler)


def serve_page(html_text: str, host: str, port: int) -> None:
    server = make_server(html_text, host, port)
    url = f"http://localhost:{server.server_address[1]}/"
    print(f"serving asmopt visualization at {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("asmopt: visualization server interrupted; shutting down",
              file=sys.stderr)
    finally:
        server.server_close()


def _choose_symbol(funcs: dict, requested: str | None) -> str:
    if requested:
        return requested
    if not funcs:
        raise ValueError("no functions available to choose a symbol from")
    if "main" in funcs:
        return "main"
    return next(iter(funcs))


def _synthesis_options(args):
    from asmopt.isa import ISAConfig
    from asmopt.synth import SynthesisOptions

    simd = None if args.simd in ("", "none") else args.simd
    features = tuple(f.strip() for f in args.features.split(",") if f.strip())
    isa = ISAConfig.resolve(simd=simd, features=features)
    return SynthesisOptions(cpu=args.cpu, isa=isa,
                            min_window=args.min_window,
                            max_window=args.max_window,
                            max_candidates=args.max_candidates)


def _print_synthesis(result) -> None:
    opts = result.options
    print(f"synth_cpu={opts.cpu}")
    print(f"synth_windows={opts.min_window}..{opts.max_window}")
    print(f"synth_candidates_generated="
          f"{result.stats.get('candidates_generated', 0)}")
    print(f"synth_candidates_evaluated="
          f"{result.stats.get('candidates_evaluated', 0)}")
    print(f"synth_accepted={len(result.accepted)}")
    print(f"synth_instructions="
          f"{result.original_instructions}->{result.rewritten_instructions}")
    print(f"synth_modeled_cycle_saving={result.modeled_cycle_saving:.3f}")
    for rewrite in result.accepted:
        before = " ; ".join(render(i) for i in rewrite.original)
        after = " ; ".join(render(i) for i in rewrite.candidate)
        print(f"accepted {rewrite.rule} @0x{rewrite.start_addr:x}: "
              f"{before} => {after}")
    if result.rejection_reasons:
        reasons = " ".join(f"{k}={v}"
                           for k, v in sorted(result.rejection_reasons.items()))
        print(f"synth_rejections={reasons}")


def _layout_requested(args) -> bool:
    return any(v is not None for v in (
        args.cfg_layout, args.branch_distance, args.branch_relaxation))


def _layout_modes(args) -> tuple[bool, bool, bool] | None:
    if not _layout_requested(args):
        return None
    if args.cfg_layout is not None:
        enable_layout = bool(args.cfg_layout)
    else:
        enable_layout = False
    if args.branch_distance is not None:
        enable_branch_distance = bool(args.branch_distance)
    elif args.cfg_layout is not None:
        enable_branch_distance = bool(args.cfg_layout)
    else:
        enable_branch_distance = bool(args.branch_relaxation)
    if args.branch_relaxation is not None:
        enable_branch_relaxation = bool(args.branch_relaxation)
    else:
        enable_branch_relaxation = enable_branch_distance
    return enable_layout, enable_branch_distance, enable_branch_relaxation


def _is_elf_path(path: str) -> bool:
    with open(path, "rb") as handle:
        return handle.read(4) == b"\x7fELF"


def _fmt_float(value: float) -> str:
    import math
    if not math.isfinite(value):
        return "unknown"
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _print_layout(result, rw_report=None) -> None:
    opts = result.options
    plan = result.plan
    print(f"layout_cpu={opts.cpu}")
    print(f"layout_objective={opts.objective}")
    print(f"layout_enabled={int(opts.enable_layout)}")
    print(f"layout_branch_distance={int(opts.enable_branch_distance)}")
    print(f"layout_branch_relaxation={int(opts.enable_branch_relaxation)}")
    print(f"layout_accepted={int(result.accepted)}")
    print(f"layout_reason={result.reason}")
    print(f"layout_size_only={int(result.size_only)}")
    print(f"layout_strategy={result.selected_strategy}")
    if plan is not None:
        print("layout_original_block_order=" +
              ",".join(f"0x{a:x}" for a in plan.original_order))
        print("layout_new_block_order=" +
              ",".join(f"0x{a:x}" for a in plan.new_order))
        print(f"layout_moves={plan.moved_blocks}")
        print(f"layout_removed_jumps={plan.removed_jumps}")
        print(f"layout_new_branches={plan.new_branches}")
        print(f"layout_conditional_inversions={plan.conditional_inversions}")
        print(f"layout_redundant_branches_removed="
              f"{plan.redundant_branches_removed}")
        print(f"layout_fallthroughs_before={plan.fallthroughs_before}")
        print(f"layout_fallthroughs_after={plan.fallthroughs_after}")
        print(f"layout_shortcuts={plan.shortcuts}")
        print(f"layout_merged_blocks={plan.merged_blocks}")
        print(f"layout_duplicated_blocks={plan.duplicated_blocks}")
        print(f"layout_synthetic_blocks={plan.synthetic_blocks}")
        bm = plan.branch_metrics
        print(f"layout_original_size={bm.original_size}")
        print(f"layout_candidate_size={bm.candidate_size}")
        print(f"layout_final_span_size={bm.final_span_size}")
        print(f"layout_final_size={bm.final_span_size}")
        print(f"layout_rel32_original={bm.original_rel32}")
        print(f"layout_rel8_original={bm.original_short}")
        print(f"layout_rel32_converted_to_rel8={bm.converted_to_rel8}")
        print(f"layout_rel32_remaining={bm.remaining_rel32}")
        print(f"layout_call_rel32_original={bm.call_rel32_original}")
        print(f"layout_call_rel32_remaining={bm.call_rel32_remaining}")
        print(f"layout_branch_bytes_original={bm.original_branch_bytes}")
        print(f"layout_branch_bytes_candidate={bm.candidate_branch_bytes}")
        print(f"layout_bytes_saved={bm.bytes_saved}")
        print(f"layout_bytes_added={bm.bytes_added}")
        print(f"layout_shortening_bytes_saved={bm.shortening_bytes_saved}")
        print(f"layout_removal_bytes_saved={bm.removal_bytes_saved}")
        print(f"layout_relax_iterations={bm.relax_iterations}")
        before = plan.cost_before
        after = plan.cost_after
        print(f"layout_cost_before={_fmt_float(before.cycles)}")
        print(f"layout_cost_after={_fmt_float(after.cycles)}")
        if before.known and after.known:
            print(f"layout_cost_delta={_fmt_float(after.cycles - before.cycles)}")
        print(f"layout_branch_cost_before="
              f"{_fmt_float(before.branch_cycles)}")
        print(f"layout_branch_cost_after={_fmt_float(after.branch_cycles)}")
        print(f"layout_branch_cost_delta="
              f"{_fmt_float(after.branch_cycles - before.branch_cycles)}")
        print(f"layout_front_end_before="
              f"{_fmt_float(before.front_end_cycles)}")
        print(f"layout_front_end_after="
              f"{_fmt_float(after.front_end_cycles)}")
        print(f"layout_front_end_delta="
              f"{_fmt_float(after.front_end_cycles - before.front_end_cycles)}")
        print(f"layout_decode_before={_fmt_float(before.decode_cycles)}")
        print(f"layout_decode_after={_fmt_float(after.decode_cycles)}")
        print(f"layout_fetch_before={_fmt_float(before.fetch_cycles)}")
        print(f"layout_fetch_after={_fmt_float(after.fetch_cycles)}")
        print(f"layout_model_confidence={before.confidence}")
        print(f"layout_verification={plan.verification.status}")
        print(f"layout_verification_reason={plan.verification.reason}")
        print(f"layout_isa_result={plan.isa_result}")
        print(f"layout_isa_features=" + ",".join(plan.isa_features))
        print("layout_transformations=" + ",".join(plan.transformations))
    reasons = " ".join(f"{k}={v}"
                       for k, v in sorted(result.rejection_reasons.items()))
    print(f"layout_rejections={reasons}")
    if rw_report is not None:
        print(f"layout_rewrite_accepted={int(rw_report.accepted)}")
        print(f"layout_rewrite_reason={rw_report.reason}")
        if rw_report.accepted:
            print(f"layout_rewrite_ok={rw_report.destination}")
            print(f"layout_rewrite_start=0x{rw_report.start_addr:x}")
            print(f"layout_rewrite_end=0x{rw_report.end_addr:x}")
            print(f"layout_rewrite_original_size={rw_report.original_size}")
            print(f"layout_rewrite_candidate_size={rw_report.candidate_size}")
            print(f"layout_rewrite_padding_bytes={rw_report.padding_bytes}")
            print("layout_rewrite_validation=" +
                  ",".join(rw_report.validation))


def _validate_modes(args) -> tuple[str | None, tuple[bool, bool, bool] | None]:
    layout_modes = _layout_modes(args)
    layout_active = bool(layout_modes is not None and any(layout_modes))
    if args.rewrite is not None:
        if not args.rewrite.strip():
            return "--rewrite requires a non-empty output path", layout_modes
        if not args.synthesize and not layout_active:
            return ("--rewrite requires --synthesize=1 or an enabled "
                    "layout/branch flag", layout_modes)
        if args.synthesize and layout_active:
            return ("--rewrite cannot be combined with --synthesize=1 and "
                    "an active layout/branch flag; choose one rewrite source",
                    layout_modes)
    if args.synth_json is not None:
        if not args.synth_json.strip():
            return "--synth-json requires a non-empty output path", layout_modes
        if not args.synthesize:
            return "--synth-json requires --synthesize=1", layout_modes
    if args.layout_json is not None:
        if not args.layout_json.strip():
            return "--layout-json requires a non-empty output path", layout_modes
        if not layout_active:
            return ("--layout-json requires an enabled layout/branch flag",
                    layout_modes)
    return None, layout_modes


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    mode_error, layout_modes = _validate_modes(args)
    if mode_error is not None:
        print(f"asmopt: {mode_error}", file=sys.stderr)
        return 2
    try:
        funcs = load_functions(args.path)
    except Exception as exc:
        print(f"asmopt: cannot read {args.path}: {exc}", file=sys.stderr)
        return 1

    if not funcs:
        print(f"asmopt: no functions found in {args.path}", file=sys.stderr)
        return 2

    if args.list:
        for name in sorted(funcs):
            print(name)
        return 0

    requested = args.symbol or args.symbol_flag
    if requested is None and not args.viz and not args.out:
        for name in sorted(funcs):
            print(name)
        return 0

    symbol = _choose_symbol(funcs, requested)
    if symbol not in funcs:
        print(f"asmopt: symbol {symbol!r} not found "
              f"({len(funcs)} functions); try --list", file=sys.stderr)
        return 2

    try:
        report = summarize(funcs[symbol])
    except Exception as exc:
        print(f"asmopt: analysis failed for {symbol}: {exc}", file=sys.stderr)
        return 1

    print(f"symbol={report.name}")
    print(f"blocks={report.blocks}")
    print(f"instructions={report.instructions}")
    print(f"copyprop_saved={report.saved}")
    print(f"after_copyprop={report.after_copyprop}")
    print(f"fusions={report.fusions}")
    print(f"tabulatable={report.tabulatable}")

    exit_code = 0
    layout_active = bool(layout_modes is not None and any(layout_modes))
    if args.synthesize:
        from asmopt.synth import synthesize_function

        try:
            synth_opts = _synthesis_options(args)
            synth_result = synthesize_function(funcs[symbol],
                                               options=synth_opts)
        except Exception as exc:
            print(f"asmopt: synthesis failed for {symbol}: {exc}",
                  file=sys.stderr)
            return 1
        _print_synthesis(synth_result)
        if args.synth_json:
            out = Path(args.synth_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(synth_result.report(), indent=2))
            print(f"synth_json={out}")
        if args.rewrite and not layout_active:
            from asmopt.rewrite import rewrite_function

            rw_report = rewrite_function(args.path, args.rewrite,
                                         funcs[symbol], synth_result)
            if rw_report.accepted:
                print(f"rewrite_ok={rw_report.destination}")
                print(f"rewrite_patches={len(rw_report.patches)}")
                for patch in rw_report.patches:
                    print(f"patch @0x{patch.start_addr:x}: "
                          f"{patch.original_bytes.hex()} => "
                          f"{patch.patched_bytes.hex()}")
                if rw_report.skipped:
                    print(f"rewrite_blocks_skipped="
                          f"{len(rw_report.skipped)}")
                    for block_addr, why in rw_report.skipped:
                        print(f"skip_block @0x{block_addr:x}: {why}")
            else:
                print("rewrite_patches=0")
                print(f"asmopt: rewrite rejected: {rw_report.reason}",
                      file=sys.stderr)
                exit_code = 1

    layout_result = None
    layout_rw_report = None
    if layout_modes is not None:
        from asmopt.isa import ISAConfig
        from asmopt.layout import LayoutOptions, optimize_layout

        (enable_layout, enable_branch_distance,
         enable_branch_relaxation) = layout_modes
        if layout_active:
            cpu = args.target_cpu or args.cpu
            simd = None if args.simd in ("", "none") else args.simd
            features = tuple(f.strip() for f in args.features.split(",")
                             if f.strip())
            isa = ISAConfig.resolve(simd=simd, features=features)
            sizes: dict[int, int] = {}
            raw_bytes: dict[int, bytes] = {}
            try:
                is_elf = _is_elf_path(args.path)
            except OSError as exc:
                print(f"asmopt: cannot inspect {args.path}: {exc}",
                      file=sys.stderr)
                return 1
            if is_elf:
                from asmopt.rewrite import binary_layout_context

                try:
                    sizes, raw_bytes = binary_layout_context(
                        args.path, funcs[symbol])
                except Exception as exc:
                    print(f"asmopt: cannot read layout context for "
                          f"{args.path}: {exc}", file=sys.stderr)
                    return 1
            try:
                layout_opts = LayoutOptions(
                    cpu=cpu, isa=isa, objective=args.objective,
                    enable_layout=enable_layout,
                    enable_branch_distance=enable_branch_distance,
                    enable_branch_relaxation=enable_branch_relaxation,
                    max_layout_candidates=args.max_layout_candidates,
                    max_layout_iterations=args.max_layout_iterations,
                    max_block_moves=args.max_block_moves,
                    max_function_size=args.max_function_size,
                    instruction_sizes=sizes, original_bytes=raw_bytes,
                )
                layout_result = optimize_layout(funcs[symbol], layout_opts)
            except Exception as exc:
                print(f"asmopt: layout failed for {symbol}: {exc}",
                      file=sys.stderr)
                return 1
            layout_rewrite_done = False
            if args.rewrite and not args.synthesize:
                from asmopt.rewrite import rewrite_layout_function

                layout_rw_report = rewrite_layout_function(
                    args.path, args.rewrite, layout_result)
                layout_rewrite_done = True
                if not layout_rw_report.accepted:
                    exit_code = 1
            elif args.rewrite and args.synthesize:
                # Layout rewrite takes precedence when layout was explicitly
                # requested for the same destination.
                from asmopt.rewrite import rewrite_layout_function

                layout_rw_report = rewrite_layout_function(
                    args.path, args.rewrite, layout_result)
                if not layout_rw_report.accepted:
                    exit_code = 1
            _print_layout(layout_result, layout_rw_report)
            if args.layout_json:
                out = Path(args.layout_json)
                out.parent.mkdir(parents=True, exist_ok=True)
                payload = layout_result.report()
                if layout_rw_report is not None:
                    payload["rewrite"] = layout_rw_report.report()
                out.write_text(json.dumps(payload, indent=2))
                print(f"layout_json={out}")
            if (layout_rw_report is not None and
                    not layout_rw_report.accepted):
                print(f"asmopt: layout rewrite rejected: "
                      f"{layout_rw_report.reason}", file=sys.stderr)
                exit_code = 1

    if args.viz or args.out:
        from tools.viz import build as build_page
        html = build_page(args.path, symbol)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(html)
            print(f"html={out}")
        if args.viz:
            serve_page(html, args.host, args.port)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
