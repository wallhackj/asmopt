#!/usr/bin/env python3
"""Render a function's control flow and instruction grouping as a static page.

Usage: tools/viz.py <binary|.dis> <symbol> -o out.html

Grouping follows asmopt.group (consecutive runs of one kind, order preserved);
colours follow asmopt.palette (validated adjacent-pair categorical set).
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asmopt.cfg import build_functions  # noqa: E402
from asmopt.classify import classify, memory_access  # noqa: E402
from asmopt.group import group_runs, kind_histogram  # noqa: E402
from asmopt.palette import KIND_COLOURS, NEUTRAL_KINDS, STACK_ORDER, colour  # noqa: E402
from asmopt.parse import parse_line, render  # noqa: E402

ADDR = re.compile(r"^\s+[0-9a-f]+:\t")
LBL = re.compile(r"^[0-9a-f]+\s+<")

KIND_BLURB = {
    "lea": "address arithmetic — touches no memory",
    "store": "writes memory",
    "load": "reads memory",
    "alu": "arithmetic and logic",
    "rmw": "reads and writes the same location",
    "cmp": "writes flags only",
    "branch": "conditional and unconditional jumps",
    "move": "register and immediate moves",
    "call": "calls — a schedulable region cannot contain one",
    "ret": "returns",
    "stack": "push and pop — implicit memory and rsp",
    "nop": "padding",
    "other": "none of the above",
}


def load_lines(path: str) -> list[str]:
    if path.endswith((".dis", ".s")):
        return Path(path).read_text(errors="replace").splitlines()
    return subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", path],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()


def css() -> str:
    light = "\n".join(f"      --k-{k}: {colour(k, 'light')};" for k in STACK_ORDER)
    dark = "\n".join(f"      --k-{k}: {colour(k, 'dark')};" for k in STACK_ORDER)
    return f"""
:root {{
  color-scheme: light;
  --surface: #fcfcfb;
  --raised: #f4f3f0;
  --rule: #dfded8;
  --ink: #16160f;
  --ink-2: #52514e;
  --ink-3: #85847c;
  --accent: #2a78d6;
  --edge: #9a99918f;
{light}
  --mono: ui-monospace, "SF Mono", SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
  --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{
    color-scheme: dark;
    --surface: #1a1a19;
    --raised: #232321;
    --rule: #37372f;
    --ink: #f7f7f2;
    --ink-2: #c3c2b7;
    --ink-3: #8d8c84;
    --accent: #3987e5;
    --edge: #7a79718f;
{dark}
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface: #1a1a19;
  --raised: #232321;
  --rule: #37372f;
  --ink: #f7f7f2;
  --ink-2: #c3c2b7;
  --ink-3: #8d8c84;
  --accent: #3987e5;
  --edge: #7a79718f;
{dark}
}}

* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--surface);
  color: var(--ink);
  font-family: var(--mono);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; padding: 48px 24px 96px; }}

.eyebrow {{
  font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--ink-3); margin: 0 0 10px;
}}
h1 {{ font-size: 30px; font-weight: 600; margin: 0; letter-spacing: -0.01em; text-wrap: balance; }}
h2 {{
  font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--ink-3); font-weight: 600; margin: 0 0 14px;
}}
.lede {{ font-family: var(--sans); color: var(--ink-2); max-width: 62ch; margin: 14px 0 0; }}

.stats {{ display: flex; flex-wrap: wrap; gap: 28px; margin: 28px 0 0;
  padding: 18px 0; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }}
.stat .n {{ font-size: 22px; font-variant-numeric: tabular-nums; }}
.stat .l {{ font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--ink-3); }}

section {{ margin-top: 52px; }}

.legend {{ display: flex; flex-wrap: wrap; gap: 6px 20px; }}
.legend .item {{ display: flex; align-items: center; gap: 8px; font-size: 12px; }}
.legend .sw {{ width: 11px; height: 11px; border-radius: 3px; flex: none;
  box-shadow: 0 0 0 1px color-mix(in srgb, var(--ink) 14%, transparent); }}
.legend .nm {{ color: var(--ink); }}
.legend .ds {{ color: var(--ink-3); font-family: var(--sans); }}

.flow {{ display: grid; grid-template-columns: 76px minmax(0, 1fr); gap: 0; position: relative; }}
#edges {{ overflow: visible; }}  /* positioned and sized by the script */
.gutter {{ position: relative; }}
.blocks {{ display: flex; flex-direction: column; gap: 22px; min-width: 0; }}

.block {{ border: 1px solid var(--rule); border-radius: 6px; background: var(--raised); overflow: hidden; }}
.block.unreached {{ border-style: dashed; opacity: 0.72; }}
.bhead {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 12px;
  padding: 11px 14px; border-bottom: 1px solid var(--rule); }}
.bhead .addr {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.bhead .term {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
  padding: 2px 7px; border-radius: 999px; border: 1px solid var(--rule); color: var(--ink-2); }}
.bhead .n {{ font-size: 12px; color: var(--ink-3); margin-left: auto;
  font-variant-numeric: tabular-nums; }}

.bar {{ display: flex; gap: 2px; padding: 12px 14px 0; }}
.bar i {{ height: 9px; border-radius: 2px; min-width: 3px; display: block; }}

.runs {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 12px 14px 14px; }}
.chip {{ display: inline-flex; align-items: center; gap: 7px; font-size: 12px;
  padding: 3px 9px 3px 7px; border-radius: 4px; border: 1px solid var(--rule);
  background: var(--surface); cursor: default; }}
.chip .sw {{ width: 9px; height: 9px; border-radius: 2px; flex: none; }}
.chip .ct {{ color: var(--ink-3); font-variant-numeric: tabular-nums; }}
.chip.mem {{ border-color: color-mix(in srgb, var(--ink) 34%, transparent); }}

details {{ border-top: 1px solid var(--rule); }}
summary {{ padding: 9px 14px; font-size: 12px; color: var(--ink-2); cursor: pointer;
  list-style: none; display: flex; align-items: center; gap: 8px; }}
summary::-webkit-details-marker {{ display: none; }}
summary::before {{ content: "▸"; color: var(--ink-3); transition: transform .12s; }}
details[open] summary::before {{ transform: rotate(90deg); }}
summary:focus-visible {{ outline: 2px solid var(--accent); outline-offset: -2px; }}
.listing {{ margin: 0; padding: 0 14px 14px; overflow-x: auto; }}
.listing table {{ border-collapse: collapse; font-size: 12.5px; width: 100%; }}
.listing td {{ padding: 2px 10px 2px 0; white-space: nowrap; vertical-align: top; }}
.listing .a {{ color: var(--ink-3); font-variant-numeric: tabular-nums; }}
.listing .m {{ font-weight: 600; }}
.listing .acc {{ font-size: 11px; color: var(--ink-3); font-family: var(--sans); }}
.listing tr td:first-child {{ border-left: 3px solid transparent; padding-left: 9px; }}

.tablewrap {{ overflow-x: auto; }}
table.matrix {{ border-collapse: collapse; font-size: 12.5px; }}
table.matrix th, table.matrix td {{ padding: 6px 12px; text-align: right;
  border-bottom: 1px solid var(--rule); font-variant-numeric: tabular-nums; }}
table.matrix th:first-child, table.matrix td:first-child {{ text-align: left; }}
table.matrix thead th {{ font-size: 11px; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--ink-3); font-weight: 600; }}
table.matrix tbody tr:hover {{ background: var(--raised); }}
table.matrix a {{ color: var(--accent); text-decoration: none; }}
table.matrix a:hover {{ text-decoration: underline; }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 2px; }}
table.matrix .z {{ color: var(--ink-3); opacity: 0.45; }}

footer {{ margin-top: 64px; padding-top: 18px; border-top: 1px solid var(--rule);
  font-family: var(--sans); font-size: 12.5px; color: var(--ink-3); max-width: 70ch; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
@media (max-width: 720px) {{
  .flow {{ grid-template-columns: 1fr; }}
  .gutter {{ display: none; }}
}}
"""


def swatch(kind: str) -> str:
    return f'<span class="sw" style="background:var(--k-{kind})"></span>'


#: Above this many instructions in a function, per-instruction listings are
#: omitted. ossl_aes_gcm_encrypt_avx512 has 2,369 blocks and produced a 12.7 MB
#: page with them -- near the artifact ceiling, and no one reads a 68,000-line
#: listing. The bars, groups and matrix stay useful at any size.
LISTING_BUDGET = 4000


def render_block(b, func, listings: bool = True) -> str:
    hist = kind_histogram(b.insns)
    total = len(b.insns)
    unreached = not func.preds(b.addr) and b.addr != func.addr

    bar = "".join(
        f'<i style="background:var(--k-{k});flex:{hist[k]}" '
        f'title="{hist[k]} {k}"></i>'
        for k in STACK_ORDER if hist.get(k)
    )

    chips = []
    for g in group_runs(b.insns):
        acc = memory_access(g.insns[0])
        mem = " mem" if (acc.reads or acc.writes) else ""
        chips.append(
            f'<span class="chip{mem}" title="{html.escape(KIND_BLURB.get(g.kind, g.kind))}">'
            f'{swatch(g.kind)}<span>{g.kind}</span>'
            f'<span class="ct">{len(g.insns)}</span></span>'
        )

    rows = []
    for i in (b.insns if listings else ()):
        k = classify(i)
        a = memory_access(i)
        tag = ("read+write" if a.reads and a.writes
               else "read" if a.reads else "write" if a.writes else "")
        text = render(i)
        mnem = text.split(" ", 1)
        rows.append(
            f'<tr><td class="a" style="border-left-color:var(--k-{k})">{i.addr:x}</td>'
            f'<td class="m">{html.escape(mnem[0])}</td>'
            f'<td>{html.escape(mnem[1]) if len(mnem) > 1 else ""}</td>'
            f'<td class="acc">{tag}</td></tr>'
        )

    succs = ",".join(f"{s:x}" for s in b.succs)
    exits = ", ".join(
        f"{t.symbol or format(t.addr, 'x')}" for t in b.exits
    )
    meta = [f"{total} insn" + ("s" if total != 1 else "")]
    if exits:
        meta.append(f"leaves to {html.escape(exits)}")
    if b.calls:
        meta.append(f"{len(b.calls)} call" + ("s" if len(b.calls) != 1 else ""))
    if unreached:
        meta.append("unreachable")

    return (
        f'<article class="block{" unreached" if unreached else ""}" '
        f'id="b{b.addr:x}" data-addr="{b.addr:x}" data-succs="{succs}">'
        f'<div class="bhead"><span class="addr">{b.addr:x}</span>'
        f'<span class="term">{b.kind}</span>'
        f'<span class="n">{" · ".join(meta)}</span></div>'
        f'<div class="bar">{bar}</div>'
        f'<div class="runs">{"".join(chips)}</div>'
        + (f'<details><summary>{total} instructions</summary>'
           f'<div class="listing"><table><tbody>{"".join(rows)}</tbody></table></div>'
           f'</details>' if listings else "")
        + '</article>'
    )


def build(path: str, symbol: str) -> str:
    lines = [l for l in load_lines(path) if ADDR.match(l) or LBL.match(l)]
    nodes = [n for n in (parse_line(l) for l in lines) if n is not None]
    funcs = build_functions(nodes)
    if symbol not in funcs:
        raise SystemExit(f"symbol {symbol!r} not found; have {len(funcs)} functions")
    f = funcs[symbol]

    insn_total = sum(len(b.insns) for b in f.blocks)
    back = f.back_edges()
    all_hist: dict[str, int] = {}
    for b in f.blocks:
        for k, v in kind_histogram(b.insns).items():
            all_hist[k] = all_hist.get(k, 0) + v
    mem_reads = sum(1 for b in f.blocks for i in b.insns if memory_access(i).reads)
    mem_writes = sum(1 for b in f.blocks for i in b.insns if memory_access(i).writes)

    legend = "".join(
        f'<span class="item">{swatch(k)}<span class="nm">{k}</span>'
        f'<span class="ds">{html.escape(KIND_BLURB[k])}</span></span>'
        for k in STACK_ORDER if all_hist.get(k)
    )

    present = [k for k in STACK_ORDER if all_hist.get(k)]
    head = "".join(f"<th>{k}</th>" for k in present)
    body = ""
    for b in f.blocks:
        h = kind_histogram(b.insns)
        cells = "".join(
            f'<td class="{"" if h.get(k) else "z"}">{h.get(k, 0)}</td>' for k in present
        )
        body += (f'<tr><td><a href="#b{b.addr:x}">{b.addr:x}</a></td>'
                 f"{cells}<td>{len(b.insns)}</td></tr>")
    totals = "".join(f"<td>{all_hist.get(k, 0)}</td>" for k in present)

    listings = insn_total <= LISTING_BUDGET
    blocks = "".join(render_block(b, f, listings) for b in f.blocks)
    omitted = ("" if listings else
               f" Per-instruction listings are omitted above {LISTING_BUDGET:,} "
               f"instructions; this function has {insn_total:,}.")

    return f"""<title>{html.escape(symbol)} — asmopt structure</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{css()}</style>
<div class="wrap">
<p class="eyebrow">asmopt · control flow and instruction grouping</p>
<h1>{html.escape(symbol)}</h1>
<p class="lede">Disassembly of <code>{html.escape(Path(path).name)}</code>, parsed and
grouped by what each instruction does. Colour runs from red for the slowest
classes (branches such as <code>jmp</code>) through warm memory/ALU colours to
blue for the fastest register moves. It is a secondary cue only — every group
carries its name, and the matrix at the bottom carries the same numbers as text.</p>

<div class="stats">
  <div class="stat"><div class="n">{len(f.blocks)}</div><div class="l">blocks</div></div>
  <div class="stat"><div class="n">{insn_total}</div><div class="l">instructions</div></div>
  <div class="stat"><div class="n">{len(back)}</div><div class="l">back edges</div></div>
  <div class="stat"><div class="n">{mem_reads}</div><div class="l">memory reads</div></div>
  <div class="stat"><div class="n">{mem_writes}</div><div class="l">memory writes</div></div>
</div>

<section>
  <h2>Kinds present</h2>
  <div class="legend">{legend}</div>
</section>

<section>
  <h2>Flow</h2>
  <div class="flow">
    <div class="gutter"><svg id="edges" aria-hidden="true"></svg></div>
    <div class="blocks">{blocks}</div>
  </div>
</section>

<section>
  <h2>Instructions per block by kind</h2>
  <div class="tablewrap"><table class="matrix">
    <thead><tr><th>block</th>{head}<th>total</th></tr></thead>
    <tbody>{body}</tbody>
    <tfoot><tr><th>total</th>{totals}<th>{insn_total}</th></tr></tfoot>
  </table></div>
</section>

<footer>Blocks are listed in address order, as objdump prints them. Within a block,
groups are runs of consecutive instructions of one kind — a store sitting between
two arithmetic runs stays between them, because that order is what a scheduler has
to respect. Solid edges run forward; dashed edges run backward and mark loops.{omitted}</footer>
</div>

<script>
const svg = document.getElementById("edges");
const NS = "http://www.w3.org/2000/svg";

function draw() {{
  const flow = document.querySelector(".flow");
  const r0 = flow.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${{r0.width}} ${{r0.height}}`);
  svg.setAttribute("width", r0.width);
  svg.setAttribute("height", r0.height);
  svg.style.position = "absolute";
  svg.style.left = "0";
  svg.style.top = "0";
  svg.style.pointerEvents = "none";
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const at = new Map();
  document.querySelectorAll(".block").forEach(el => {{
    const r = el.getBoundingClientRect();
    at.set(el.dataset.addr, {{
      top: r.top - r0.top, bottom: r.bottom - r0.top,
      left: r.left - r0.left, mid: r.top - r0.top + r.height / 2
    }});
  }});

  const lane = 62;
  document.querySelectorAll(".block").forEach(el => {{
    const from = at.get(el.dataset.addr);
    (el.dataset.succs ? el.dataset.succs.split(",") : []).forEach((s, i) => {{
      const to = at.get(s);
      if (!to || !from) return;
      const backward = to.top <= from.top;
      const x = lane - (i * 14) - (backward ? 0 : 8);
      const y1 = backward ? from.mid : from.bottom;
      const y2 = backward ? to.mid : to.top;
      const bow = backward ? -34 - i * 10 : -14;
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d",
        `M ${{from.left - 2}} ${{y1}} C ${{x + bow}} ${{y1}}, ${{x + bow}} ${{y2}}, ${{to.left - 2}} ${{y2}}`);
      p.setAttribute("fill", "none");
      p.setAttribute("stroke", "var(--edge)");
      p.setAttribute("stroke-width", "2");
      if (backward) p.setAttribute("stroke-dasharray", "5 4");
      svg.appendChild(p);

      const dot = document.createElementNS(NS, "circle");
      dot.setAttribute("cx", to.left - 2);
      dot.setAttribute("cy", y2);
      dot.setAttribute("r", "3");
      dot.setAttribute("fill", "var(--edge)");
      svg.appendChild(dot);
    }});
  }});
}}

draw();
addEventListener("resize", draw);
document.querySelectorAll("details").forEach(d => d.addEventListener("toggle", draw));
new MutationObserver(draw).observe(document.documentElement, {{
  attributes: true, attributeFilter: ["data-theme"]
}});
</script>
"""


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "-o"]
    path, symbol, out = args[0], args[1], args[2]
    Path(out).write_text(build(path, symbol))
    print(f"{out}: wrote {Path(out).stat().st_size} bytes for {symbol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
