"""In-place, same-length binary rewriting of synthesized basic blocks.

The rewriter deliberately keeps the existing ELF layout, instruction
addresses, branch displacements, relocations and metadata byte-for-byte
outside the rewritten instruction bytes.  It does this by replacing only an
address-aligned original instruction span with machine code that is no longer
than the span and padding any remainder with ``0x90`` nops.

Anything that could invalidate the surrounding address graph is rejected
before writing: a candidate that needs more bytes, a new branch, an
RIP-relative or symbol reference, an interior branch target, an indirect
control transfer inside the rewritten function, or a relocation overlapping
the patched span.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from asmopt.cfg import (CALLING, CONDITIONAL, UNCONDITIONAL, Block,
                        Function, build_function_list, build_functions)
from asmopt.isa import required_features
from asmopt.parse import (Decorated, Imm, Indirect, Insn, Label, Mem, ParseError,
                          Reg, Target, parse_line, render)
from asmopt.synth import SynthesisOptions, SynthesisResult, RewriteRegion


_NOPS = b"\x90"
_RAW_INSN = re.compile(r"^\s+[0-9a-f]+:\t")
_LABEL_LINE = re.compile(r"^[0-9a-f]+\s+<.+>:$")


@dataclass(frozen=True, slots=True)
class PatchPlan:
    start_addr: int
    end_addr: int
    file_offset: int
    original_bytes: bytes
    patched_bytes: bytes
    region: RewriteRegion

    @property
    def padding_bytes(self) -> int:
        return len(self.original_bytes) - len(self.patched_bytes)


@dataclass(frozen=True, slots=True)
class RewriteReport:
    source: Path
    destination: Path
    accepted: bool
    reason: str
    patches: tuple[PatchPlan, ...] = ()
    skipped: tuple[tuple[int, str], ...] = ()
    stats: dict[str, int] = field(default_factory=dict)

    def report(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "destination": str(self.destination),
            "accepted": self.accepted,
            "reason": self.reason,
            "patches": [
                {
                    "start_addr": f"0x{p.start_addr:x}",
                    "end_addr": f"0x{p.end_addr:x}",
                    "file_offset": f"0x{p.file_offset:x}",
                    "original_bytes": p.original_bytes.hex(),
                    "patched_bytes": p.patched_bytes.hex(),
                    "padding_bytes": p.padding_bytes,
                    "rules": list(p.region.rules),
                }
                for p in self.patches
            ],
            "skipped_blocks": [
                {"block_addr": f"0x{addr:x}", "reason": reason}
                for addr, reason in self.skipped
            ],
            "stats": dict(self.stats),
        }


class _RewriteError(Exception):
    pass


# --------------------------------------------------------------------------
# ELF and disassembly helpers.
# --------------------------------------------------------------------------

def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise _RewriteError(
            f"{' '.join(cmd[:3])} failed: "
            f"{proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def _objdump(path: Path, *, raw: bool) -> list[str]:
    cmd = ["objdump", "-d"]
    if not raw:
        cmd.append("--no-show-raw-insn")
    cmd.append(str(path))
    return _run(cmd).splitlines()


_INSN_HEAD = re.compile(r"^\s+([0-9a-f]+):\t(.*)$")


def _raw_bytes(text: str) -> bytes | None:
    """Decode an objdump byte column like ``'48 89 f8'``; None if not bytes."""
    tokens = text.split()
    if not tokens or any(len(t) != 2 for t in tokens):
        return None
    try:
        return bytes.fromhex("".join(tokens))
    except ValueError:
        return None


def _instruction_data(path: Path) -> tuple[dict[int, int], dict[int, bytes]]:
    """Map instruction VAs to exact encoded bytes and lengths.

    objdump wraps instruction bytes beyond the first byte column onto a
    continuation line carrying only the address and the remaining bytes, so
    the continuation bytes are folded into the preceding instruction; the
    first column alone would be truncated.
    """
    entries: list[list[object]] = []  # [addr, bytearray]
    for line in _objdump(path, raw=True):
        match = _INSN_HEAD.match(line)
        if not match:
            continue
        addr = int(match.group(1), 16)
        body = match.group(2)
        parts = body.split("\t", 1)
        raw = _raw_bytes(parts[0].strip())
        if raw is None:
            continue
        if len(parts) == 1:
            # Continuation line: the bytes belong to the previous instruction.
            if entries:
                assert isinstance(entries[-1][1], bytearray)
                entries[-1][1].extend(raw)
            continue
        entries.append([addr, bytearray(raw)])
    raw_map: dict[int, bytes] = {}
    size_map: dict[int, int] = {}
    for addr, blob in entries:
        assert isinstance(addr, int) and isinstance(blob, bytearray)
        if not blob:
            continue
        # objdump can list an address more than once only in malformed
        # overlap situations; keep the first and reject by length mismatch
        # later if the caller relies on bytes.
        raw_map.setdefault(addr, bytes(blob))
        size_map.setdefault(addr, len(blob))
    return size_map, raw_map


def _instruction_sizes(path: Path) -> dict[int, int]:
    return _instruction_data(path)[0]


def _all_function_list(path: Path) -> list[Function]:
    """Rebuild every function from raw disassembly, preserving duplicates."""
    nodes: list = []
    for line in _objdump(path, raw=True):
        try:
            parsed = _parse_objdump_node(line)
        except ParseError as exc:
            raise _RewriteError(
                f"unparsable instruction in disassembly: {line.strip()}") from exc
        if parsed is not None:
            nodes.append(parsed)
    return build_function_list(nodes)


def _all_instruction_nodes(path: Path) -> list[Insn]:
    """Every parsed instruction in the disassembly, including unlabeled code."""
    nodes: list = []
    insns: list[Insn] = []
    for line in _objdump(path, raw=True):
        try:
            parsed = _parse_objdump_node(line)
        except ParseError as exc:
            raise _RewriteError(
                f"unparsable instruction in disassembly: {line.strip()}") from exc
        if parsed is not None:
            nodes.append(parsed)
            if isinstance(parsed, Insn):
                insns.append(parsed)
    return insns


def _all_instructions(path: Path) -> tuple[Function, ...]:
    """Parse objdump text with a raw-byte-tolerant wrapper."""
    nodes: list = []
    for line in _objdump(path, raw=True):
        try:
            parsed = _parse_objdump_node(line)
        except ParseError as exc:
            raise _RewriteError(
                f"unparsable instruction in disassembly: {line.strip()}") from exc
        if parsed is not None:
            nodes.append(parsed)
    return tuple(build_functions(nodes).values())


def _parse_objdump_node(line: str):
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if not _RAW_INSN.match(line) and not _LABEL_LINE.match(stripped):
        return None
    if not line[:1].isspace():
        # A label line is still parseable by parse_line.
        return parse_line(line)
    colon = line.find(":")
    tab = line.find("\t", colon)
    if colon < 0 or tab < 0:
        return None
    try:
        addr = int(line[:colon].strip(), 16)
    except ValueError:
        return None
    body = line[tab + 1:].strip()
    parts = body.split("\t", 1)
    if len(parts) == 1 and _raw_bytes(parts[0]) is not None:
        # Wrapped raw-bytes continuation line, not an instruction.
        return None
    instruction = parts[1] if len(parts) > 1 else parts[0]
    return parse_line(f"  {addr:x}:\t{instruction}")


def _block_start_addresses(functions) -> set[int]:
    return {b.addr for f in functions for b in f.blocks}


def _function_addresses(functions) -> set[int]:
    return {f.addr for f in functions}


def _has_forbidden_indirect(insns) -> bool:
    """Return true for indirect transfers that cannot be fixed in place.

    A same-length rewrite leaves every instruction address and indirect
    callee unchanged.  PLT-less ``call *slot(%rip)`` instructions are the
    normal way dynamic binaries call libc/GMP; they do not create new basic
    block targets, and the callee is external to the rewritten span.  Keep
    indirect jumps and computed ``call *%reg`` transfers fatal.
    """
    def forbidden(insn: Insn) -> bool:
        for op in insn.operands:
            if not isinstance(op, Indirect):
                continue
            inner = op.inner
            got_call = (
                insn.mnemonic in ("call", "callq")
                and isinstance(inner, Mem)
                and inner.base == "rip"
            )
            if not got_call:
                return True
        return False

    return any(forbidden(insn) for insn in insns)


def _branch_targets(functions) -> set[int]:
    out: set[int] = set()
    for f in functions:
        for b in f.blocks:
            for insn in b.insns:
                for op in insn.operands:
                    if isinstance(op, Target):
                        out.add(op.addr)
                    elif isinstance(op, Indirect):
                        # Sentinel marker; see rewrite_function for how
                        # indirect transfers are gated.
                        out.add(-1)
    return out


@dataclass(frozen=True, slots=True)
class _ElfSegment:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_filesz: int
    p_memsz: int


@dataclass(frozen=True, slots=True)
class _ElfSection:
    index: int
    name: str
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_info: int
    sh_entsize: int


@dataclass(frozen=True, slots=True)
class _ElfSymbol:
    name: str
    st_info: int
    st_shndx: int
    st_value: int
    st_size: int

    @property
    def st_type(self) -> int:
        return self.st_info & 0x0f


@dataclass(frozen=True, slots=True)
class _ElfReloc:
    offset: int
    sym_index: int
    rel_type: int
    addend: int | None
    section_index: int


@dataclass(frozen=True, slots=True)
class _ElfFile:
    path: Path
    segments: tuple[_ElfSegment, ...]
    relocation_offsets: tuple[int, ...]
    entry: int = 0
    sections: tuple[_ElfSection, ...] = ()
    symbols: tuple[_ElfSymbol, ...] = ()
    relocs: tuple[_ElfReloc, ...] = ()

    @classmethod
    def read(cls, path: Path) -> "_ElfFile":
        data = path.read_bytes()
        if len(data) < 64 or data[:4] != b"\x7fELF":
            raise _RewriteError("not an ELF binary")
        if data[4] != 2 or data[5] != 1:
            raise _RewriteError("only little-endian ELF64 rewriting is supported")
        e_entry, e_phoff, e_shoff = struct.unpack_from("<QQQ", data, 24)
        (e_phentsize, e_phnum, e_shentsize, e_shnum) = struct.unpack_from(
            "<HHHH", data, 54)
        e_shstrndx = struct.unpack_from("<H", data, 62)[0]
        segments: list[_ElfSegment] = []
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 56 > len(data):
                raise _RewriteError("truncated ELF program header")
            vals = struct.unpack_from("<IIQQQQQQ", data, off)
            segments.append(_ElfSegment(vals[0], vals[1], vals[2], vals[3],
                                        vals[5], vals[6]))

        raw_sections: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            if off + 64 > len(data):
                raise _RewriteError("truncated ELF section header")
            (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
             sh_link, sh_info, _sh_addralign, sh_entsize) = struct.unpack_from(
                "<IIQQQQIIQQ", data, off)
            raw_sections.append((sh_name, sh_type, sh_flags, sh_addr,
                                 sh_offset, sh_size, sh_link, sh_info,
                                 sh_entsize))

        def cstr_at(blob_off: int, limit: int) -> str:
            if blob_off < 0 or blob_off >= limit:
                return ""
            end = data.find(b"\x00", blob_off, limit)
            if end < 0:
                end = limit
            return data[blob_off:end].decode("utf-8", errors="replace")

        shstr_off = shstr_size = 0
        if 0 <= e_shstrndx < len(raw_sections):
            shstr_off = raw_sections[e_shstrndx][4]
            shstr_size = raw_sections[e_shstrndx][5]
        sections: list[_ElfSection] = []
        for i, (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
                sh_link, sh_info, sh_entsize) in enumerate(raw_sections):
            name = cstr_at(shstr_off + sh_name, shstr_off + shstr_size)
            sections.append(_ElfSection(
                i, name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
                sh_link, sh_info, sh_entsize))

        symbols: list[_ElfSymbol] = []
        for sec in sections:
            if sec.sh_type not in (2, 11):
                continue
            if sec.sh_size == 0:
                continue
            if sec.sh_entsize < 24:
                raise _RewriteError(
                    f"malformed ELF symbol table {sec.name!r}: "
                    f"entry size {sec.sh_entsize} is smaller than 24")
            if sec.sh_size % sec.sh_entsize:
                raise _RewriteError(
                    f"malformed ELF symbol table {sec.name!r}: size "
                    f"{sec.sh_size} is not a multiple of entry size "
                    f"{sec.sh_entsize}")
            if sec.sh_offset + sec.sh_size > len(data):
                raise _RewriteError("truncated ELF symbol table")
            strtab = sections[sec.sh_link] if 0 <= sec.sh_link < len(sections) else None
            count = sec.sh_size // sec.sh_entsize
            for j in range(count):
                entry = sec.sh_offset + j * sec.sh_entsize
                if entry + 24 > len(data):
                    raise _RewriteError("truncated ELF symbol table")
                st_name, st_info, _other, st_shndx, st_value, st_size = \
                    struct.unpack_from("<IBBHQQ", data, entry)
                name = ""
                if strtab is not None:
                    name = cstr_at(strtab.sh_offset + st_name,
                                   strtab.sh_offset + strtab.sh_size)
                symbols.append(_ElfSymbol(name, st_info, st_shndx,
                                          st_value, st_size))

        relocs: list[_ElfReloc] = []
        for sec in sections:
            if sec.sh_type not in (4, 9):
                continue
            if sec.sh_size == 0:
                continue
            if sec.sh_entsize == 0:
                raise _RewriteError(
                    f"malformed ELF relocation table {sec.name!r}: "
                    "entry size is zero")
            addend_size = 24 if sec.sh_type == 4 else 16
            if sec.sh_entsize < addend_size:
                raise _RewriteError(
                    f"malformed ELF relocation table {sec.name!r}: "
                    f"entry size {sec.sh_entsize} is smaller than "
                    f"{addend_size}")
            if sec.sh_size % sec.sh_entsize:
                raise _RewriteError(
                    f"malformed ELF relocation table {sec.name!r}: size "
                    f"{sec.sh_size} is not a multiple of entry size "
                    f"{sec.sh_entsize}")
            if sec.sh_offset + sec.sh_size > len(data):
                raise _RewriteError("truncated ELF relocation table")
            count = sec.sh_size // sec.sh_entsize
            for j in range(count):
                entry = sec.sh_offset + j * sec.sh_entsize
                if entry + addend_size > len(data):
                    raise _RewriteError("truncated ELF relocation table")
                if sec.sh_type == 4:
                    r_offset, r_info, r_addend = struct.unpack_from(
                        "<QQq", data, entry)
                    addend: int | None = r_addend
                else:
                    r_offset, r_info = struct.unpack_from("<QQ", data, entry)
                    addend = None
                relocs.append(_ElfReloc(
                    offset=r_offset,
                    sym_index=r_info >> 32,
                    rel_type=r_info & 0xffffffff,
                    addend=addend,
                    section_index=sec.index,
                ))
        reloc_offsets = tuple(r.offset for r in relocs)
        return cls(path, tuple(segments), reloc_offsets, entry=e_entry,
                   sections=tuple(sections), symbols=tuple(symbols),
                   relocs=tuple(relocs))

    def virtual_to_offset(self, addr: int, length: int) -> int:
        for seg in self.segments:
            if seg.p_type != 1:          # PT_LOAD
                continue
            if seg.p_vaddr <= addr < seg.p_vaddr + seg.p_memsz:
                file_start = seg.p_offset + (addr - seg.p_vaddr)
                if file_start < seg.p_offset:
                    break
                if file_start + length > seg.p_offset + seg.p_filesz:
                    break
                if not seg.p_flags & 1:
                    raise _RewriteError("rewrite target is not in an executable segment")
                return file_start
        raise _RewriteError(f"address 0x{addr:x} is not patchable in an ELF segment")

    def has_relocation_overlap(self, start: int, end: int) -> bool:
        return any(start <= off < end for off in self.relocation_offsets)

    def section(self, name: str) -> _ElfSection | None:
        for sec in self.sections:
            if sec.name == name:
                return sec
        return None


# --------------------------------------------------------------------------
# Rewrite metadata and unwind inspection.
# --------------------------------------------------------------------------

def _uleb(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7f) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            break
    raise _RewriteError("malformed ULEB128 in unwind metadata")


def _sleb(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7f) << shift
        shift += 7
        if not byte & 0x80:
            if byte & 0x40:
                result -= 1 << shift
            return result, pos
        if shift > 70:
            break
    raise _RewriteError("malformed SLEB128 in unwind metadata")


def _eh_encoded_value(buf: bytes, pos: int, *, section_addr: int,
                      enc: int, apply_pcrel: bool) -> tuple[int, int]:
    fmt = enc & 0x0f
    app = enc & 0x70
    signed = False
    if enc & 0x80:
        # Indirect encodings are only used for personality/LSDA pointers, not
        # for FDE initial_location/range in ordinary ELF unwind tables.
        raise _RewriteError("indirect unwind pointer encoding is unsupported")
    if fmt == 0x00:
        if pos + 8 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
    elif fmt == 0x01:
        value, pos = _uleb(buf, pos)
    elif fmt == 0x02:
        if pos + 2 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<H", buf, pos)[0]
        pos += 2
    elif fmt == 0x03:
        if pos + 4 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
    elif fmt == 0x04:
        if pos + 8 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
    elif fmt == 0x09:
        value, pos = _sleb(buf, pos)
        signed = True
    elif fmt == 0x0a:
        if pos + 2 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<h", buf, pos)[0]
        pos += 2
        signed = True
    elif fmt == 0x0b:
        if pos + 4 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<i", buf, pos)[0]
        pos += 4
        signed = True
    elif fmt == 0x0c:
        if pos + 8 > len(buf):
            raise _RewriteError("truncated unwind pointer")
        value = struct.unpack_from("<q", buf, pos)[0]
        pos += 8
        signed = True
    else:
        raise _RewriteError(f"unsupported unwind pointer encoding 0x{enc:02x}")
    _ = (signed, app)
    return value, pos


def _eh_encoded_with_field(buf: bytes, pos: int, *, section_addr: int,
                           enc: int) -> tuple[int, int]:
    field_addr = section_addr + pos
    app = enc & 0x70
    value, new_pos = _eh_encoded_value(
        buf, pos, section_addr=section_addr, enc=enc & ~0x70,
        apply_pcrel=False)
    if app == 0x00:
        return value, new_pos
    if app == 0x10:
        return field_addr + value, new_pos
    raise _RewriteError(f"unsupported unwind application 0x{app:02x}")


def _eh_range_value(buf: bytes, pos: int, *, enc: int) -> tuple[int, int]:
    # Address ranges use the same data format but carry a length, not a
    # relocated pointer; ignore the application nibble.
    value, new_pos = _eh_encoded_value(
        buf, pos, section_addr=0, enc=enc & ~0xf0, apply_pcrel=False)
    if enc & 0x80:
        raise _RewriteError("indirect unwind range is unsupported")
    return value, new_pos


def _eh_frame_overlaps(elf: _ElfFile, data: bytes,
                       start: int, end: int) -> bool:
    sec = elf.section(".eh_frame")
    if sec is None or sec.sh_size == 0:
        return False
    buf = data[sec.sh_offset:sec.sh_offset + sec.sh_size]
    if len(buf) != sec.sh_size:
        raise _RewriteError("truncated .eh_frame section")
    cie_enc: dict[int, int] = {}
    pos = 0
    while pos + 4 <= len(buf):
        entry_start = pos
        length = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if length == 0:
            break
        if length == 0xffffffff:
            raise _RewriteError("64-bit .eh_frame entries are unsupported")
        entry_end = pos + length
        if entry_end > len(buf) or entry_end < pos + 4:
            raise _RewriteError("malformed .eh_frame entry length")
        cid_pos = pos
        cie_id = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if cie_id == 0:
            # Common Information Entry.
            if pos >= entry_end:
                raise _RewriteError("truncated CIE")
            version = buf[pos]
            pos += 1
            nul = buf.find(b"\x00", pos, entry_end)
            if nul < 0:
                raise _RewriteError("unterminated CIE augmentation")
            augmentation = buf[pos:nul].decode("ascii", errors="replace")
            pos = nul + 1
            _, pos = _uleb(buf, pos)          # code alignment
            _, pos = _sleb(buf, pos)          # data alignment
            if version >= 3:
                _, pos = _uleb(buf, pos)
            else:
                if pos >= entry_end:
                    raise _RewriteError("truncated CIE return register")
                pos += 1
            enc = 0x00
            if augmentation.startswith("z"):
                aug_len, pos = _uleb(buf, pos)
                aug_end = pos + aug_len
                if aug_end > entry_end:
                    raise _RewriteError("truncated CIE augmentation data")
                q = pos
                for ch in augmentation[1:]:
                    if ch == "L":
                        if q >= aug_end:
                            raise _RewriteError("truncated CIE LSDA encoding")
                        q += 1
                    elif ch == "R":
                        if q >= aug_end:
                            raise _RewriteError("truncated CIE FDE encoding")
                        enc = buf[q]
                        q += 1
                    elif ch == "P":
                        if q >= aug_end:
                            raise _RewriteError("truncated CIE personality")
                        penc = buf[q]
                        q += 1
                        _, q = _eh_encoded_with_field(
                            buf, q, section_addr=sec.sh_addr, enc=penc)
                    elif ch in ("S", "G"):
                        pass
                    else:
                        raise _RewriteError(
                            f"unsupported CIE augmentation {augmentation!r}")
                pos = aug_end
            elif augmentation:
                raise _RewriteError(
                    f"unsupported CIE augmentation {augmentation!r}")
            cie_enc[entry_start] = enc
        else:
            cie_pos = cid_pos - cie_id
            if cie_pos not in cie_enc:
                raise _RewriteError("FDE references unknown CIE")
            enc = cie_enc[cie_pos]
            if pos > entry_end:
                raise _RewriteError("truncated FDE")
            initial, pos = _eh_encoded_with_field(
                buf, pos, section_addr=sec.sh_addr, enc=enc)
            addr_range, pos = _eh_range_value(buf, pos, enc=enc)
            if addr_range < 0:
                raise _RewriteError("negative FDE range")
            if initial < end and initial + addr_range > start:
                return True
        pos = entry_end
    return False


def _check_metadata_safe(elf: _ElfFile, data: bytes, start: int, end: int,
                         original_function: Function) -> None:
    for sec in elf.sections:
        if sec.sh_size == 0:
            continue
        if sec.name in (".debug_info", ".debug_line", ".debug_frame",
                        ".debug_abbrev", ".debug_str", ".debug_loc",
                        ".debug_ranges", ".debug_aranges"):
            raise _RewriteError(
                f"debug/unwind metadata section {sec.name} is present")
        if sec.name in (".gcc_except_table", ".except_table"):
            raise _RewriteError(
                f"exception metadata section {sec.name} is present")
    if _eh_frame_overlaps(elf, data, start, end):
        raise _RewriteError("unwind FDE covers the rewritten function")
    # Defined symbols must never name an address inside the moved span, and
    # no symbol may straddle into the span from before it.
    for sym in elf.symbols:
        if sym.st_shndx in (0, 0xfff1, 0xfff2):
            continue
        if start < sym.st_value < end:
            raise _RewriteError(
                f"symbol {sym.name!r} references interior address "
                f"0x{sym.st_value:x}")
        if sym.st_value < start < sym.st_value + sym.st_size:
            raise _RewriteError(
                f"symbol {sym.name!r} overlaps the rewritten span")
    # Relocations overlapping the span, or relocations elsewhere whose
    # resolved value points into the interior, would be invalidated.
    for rel in elf.relocs:
        if start - 8 < rel.offset < end:
            raise _RewriteError("a relocation overlaps the rewritten span")
        if rel.addend is not None and start < rel.addend < end:
            raise _RewriteError(
                "a relocation addend references an interior address")
        sym_value = None
        if 0 <= rel.sym_index < len(elf.symbols):
            sym_value = elf.symbols[rel.sym_index].st_value
        if sym_value is not None and sym_value != 0:
            effective = sym_value + (rel.addend or 0)
            if start < effective < end:
                raise _RewriteError(
                    "a relocation references an interior address")
    # Conservative scan for absolute code pointers stored in any loadable
    # segment (including executable inline jump tables/pointer arrays).  Both
    # 8-byte and 4-byte concrete addresses are rejected because a fixed-span
    # layout moves interior block addresses.
    interior = {
        insn.addr for block in original_function.blocks
        for insn in block.insns if start < insn.addr < end
    }
    if interior:
        patterns8 = tuple(
            addr.to_bytes(8, "little", signed=False) for addr in interior)
        patterns4 = tuple(
            addr.to_bytes(4, "little", signed=False)
            for addr in interior if addr <= 0xffffffff)
        for seg in elf.segments:
            if seg.p_type != 1 or seg.p_filesz < 4:
                continue
            blob = data[seg.p_offset:seg.p_offset + seg.p_filesz]
            for pat in patterns8:
                if blob.find(pat) >= 0:
                    raise _RewriteError(
                        "data contains an absolute pointer into the "
                        "rewritten function interior")
            for pat in patterns4:
                if blob.find(pat) >= 0:
                    raise _RewriteError(
                        "data contains a 32-bit pointer into the "
                        "rewritten function interior")


def binary_layout_context(source: str | Path,
                          function: Function
                          ) -> tuple[dict[int, int], dict[int, bytes]]:
    """Return exact instruction sizes and bytes for a binary function."""
    src = Path(source)
    _ElfFile.read(src)
    sizes, raw = _instruction_data(src)
    out_sizes: dict[int, int] = {}
    out_raw: dict[int, bytes] = {}
    for block in function.blocks:
        for insn in block.insns:
            if insn.addr not in raw:
                raise _RewriteError(
                    f"no encoded bytes for instruction 0x{insn.addr:x}")
            blob = raw[insn.addr]
            if len(blob) != sizes[insn.addr]:
                raise _RewriteError("inconsistent instruction bytes")
            out_sizes[insn.addr] = len(blob)
            out_raw[insn.addr] = blob
    return out_sizes, out_raw


# --------------------------------------------------------------------------
# Candidate safety and assembly.
# --------------------------------------------------------------------------

def _has_rip_relative(insns) -> bool:
    def walk(op) -> bool:
        if isinstance(op, Decorated) or isinstance(op, Indirect):
            return walk(op.inner)
        if isinstance(op, Mem):
            return op.base == "rip"
        return False

    return any(walk(o) for insn in insns for o in insn.operands)


def _has_target_or_indirect(insns) -> bool:
    return any(isinstance(op, (Target, Indirect))
               for insn in insns for op in insn.operands)


def _has_non_rex_prefix(insns) -> bool:
    return any(not p.startswith("rex")
               for insn in insns for p in insn.prefixes)


def _candidate_features(insns) -> frozenset[str]:
    return frozenset().union(*(required_features(i) for i in insns)) if insns else frozenset()


def _assemble_candidate(candidate: tuple[Insn, ...]) -> bytes:
    if not candidate:
        # A full-span cancellation (arith_pair_cancel): pure NOP padding.
        return b""
    if shutil.which("as") is None:
        raise _RewriteError("assembler `as` is unavailable")
    if shutil.which("objcopy") is None:
        raise _RewriteError("`objcopy` is unavailable")
    text = "\n".join(render(i) for i in candidate)
    with tempfile.TemporaryDirectory(prefix="asmopt-rewrite-") as d:
        tmp = Path(d)
        asm = tmp / "candidate.s"
        obj = tmp / "candidate.o"
        out = tmp / "candidate.bin"
        asm.write_text(f".section .text\n.globl __asmopt_patch\n"
                       f"__asmopt_patch:\n{text}\n")
        proc = subprocess.run(["as", "--64", "-o", str(obj), str(asm)],
                              capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not obj.exists():
            raise _RewriteError(
                f"candidate assembly failed: {proc.stderr.strip() or proc.stdout.strip()}")
        proc = subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.text",
             str(obj), str(out)],
            capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out.exists():
            raise _RewriteError(
                f"candidate objcopy failed: {proc.stderr.strip()}")
        blob = out.read_bytes()
        if not blob:
            raise _RewriteError("assembled candidate is empty")
        return blob


def _region_span(region: RewriteRegion, sizes: dict[int, int]) -> tuple[int, int, bytes]:
    if not region.orig_addrs:
        raise _RewriteError("rewrite region has no original instructions")
    start = min(region.orig_addrs)
    end = max(region.orig_addrs) + sizes[max(region.orig_addrs)]
    cursor = start
    expected: list[int] = []
    for addr in sorted(region.orig_addrs):
        if addr != cursor:
            raise _RewriteError("rewrite region is not a contiguous instruction span")
        expected.append(addr)
        cursor += sizes[addr]
    if cursor != end:
        raise _RewriteError("rewrite region byte span does not match instructions")
    return start, end, expected


# --------------------------------------------------------------------------
# Public API.
# --------------------------------------------------------------------------

def _plan_region(region: RewriteRegion, elf: _ElfFile, sizes: dict[int, int],
                 possible_targets: set[int],
                 blocks_by_addr: dict[int, Block],
                 data: bytes) -> PatchPlan:
    """Validate one region and build its patch plan, or reject it."""
    region_block = blocks_by_addr.get(region.block_addr)
    if region_block is None:
        raise _RewriteError("rewrite region is outside the function")
    orig_addrs = [i.addr for i in region_block.insns]
    missing = [a for a in region.orig_addrs if a not in orig_addrs]
    if missing:
        raise _RewriteError("rewrite region addresses are not in one block")

    for addr in region.orig_addrs:
        if addr not in sizes:
            raise _RewriteError(f"no encoded length for 0x{addr:x}")
    start, end, _expected = _region_span(region, sizes)

    block_end = max(i.addr + sizes[i.addr] for i in region_block.insns)
    if start < region.block_addr or end > block_end:
        raise _RewriteError("rewrite region crosses a basic block")
    for target in possible_targets:
        if start < target < end:
            raise _RewriteError("branch target would land inside the rewrite")

    original = tuple(i for i in region_block.insns
                     if i.addr in set(region.orig_addrs))
    unsafe = (
        _has_target_or_indirect(original) or
        _has_target_or_indirect(region.candidate) or
        _has_rip_relative(original) or
        _has_rip_relative(region.candidate) or
        _has_non_rex_prefix(original) or
        _has_non_rex_prefix(region.candidate)
    )
    if unsafe:
        raise _RewriteError(
            "rewrite contains a target, indirect, RIP-relative, or locked/rep form")

    candidate_bytes = _assemble_candidate(region.candidate)
    original_len = end - start
    if len(candidate_bytes) > original_len:
        raise _RewriteError(
            f"candidate is {len(candidate_bytes)} bytes, "
            f"original span is {original_len} bytes")
    file_offset = elf.virtual_to_offset(start, original_len)
    if elf.has_relocation_overlap(start, end):
        raise _RewriteError("a relocation overlaps the rewrite span")

    original_bytes = data[file_offset:file_offset + original_len]
    patched = candidate_bytes + _NOPS * (original_len - len(candidate_bytes))
    if patched == original_bytes:
        raise _RewriteError("candidate produces no byte change")
    return PatchPlan(start, end, file_offset, original_bytes, patched, region)


def rewrite_function(source: str | Path, destination: str | Path,
                     function: Function, result: SynthesisResult,
                     *, options: SynthesisOptions | None = None) -> RewriteReport:
    """Rewrite a previously synthesized function into a copied ELF binary."""
    src = Path(source)
    dst = Path(destination)
    stats = {"regions": len(result.regions)}
    tmp: Path | None = None
    try:
        if src.resolve() == dst.resolve():
            raise _RewriteError("destination must differ from source")
        elf = _ElfFile.read(src)
        original_data = src.read_bytes()
        sizes = _instruction_sizes(src)
        all_funcs = _all_instructions(src)
        targets = _branch_targets(all_funcs)
        possible_targets = (
            (targets - {-1})
            | _function_addresses(all_funcs)
            | _block_start_addresses(all_funcs)
        )

        func_by_addr = {f.addr: f for f in all_funcs}
        original_function = func_by_addr.get(function.addr)
        if original_function is None:
            raise _RewriteError("function is not present in the raw disassembly")
        blocks_by_addr = {b.addr: b for b in original_function.blocks}
        function_insns = sorted(
            (i for b in original_function.blocks for i in b.insns),
            key=lambda i: i.addr)
        if not function_insns:
            raise _RewriteError("function has no instructions")
        for insn in function_insns:
            if insn.addr not in sizes:
                raise _RewriteError(
                    f"no encoded length for function instruction "
                    f"0x{insn.addr:x}")
        func_start = function_insns[0].addr
        func_end = max(i.addr + sizes[i.addr] for i in function_insns)
        _check_metadata_safe(elf, original_data, func_start, func_end,
                             original_function)
        # Indirect jumps/computed calls are fatal because they can target
        # interior addresses and cannot be re-validated by the static target
        # set.  PLT-less GOT calls are allowed: the call itself is not a
        # rewrite candidate and the patch preserves its address and bytes.
        if any(_has_forbidden_indirect(b.insns)
               for b in original_function.blocks):
            raise _RewriteError(
                "indirect control transfer inside the rewritten function")

        # Rewrite is block-tolerant: a block whose regions fail a safety
        # check is skipped with a recorded reason; other blocks are still
        # patched.  Binary-wide invariants below stay all-or-nothing.
        plans: list[PatchPlan] = []
        skipped: list[tuple[int, str]] = []
        by_block: dict[int, list[RewriteRegion]] = {}
        for region in result.regions:
            by_block.setdefault(region.block_addr, []).append(region)
        for block_addr, block_regions in sorted(by_block.items()):
            block_plans: list[PatchPlan] = []
            try:
                for region in block_regions:
                    block_plans.append(
                        _plan_region(region, elf, sizes, possible_targets,
                                     blocks_by_addr, original_data))
            except _RewriteError as exc:
                skipped.append((block_addr, str(exc)))
                continue
            plans.extend(block_plans)
        if result.regions and not plans:
            raise _RewriteError(
                "no rewrite block passed the safety checks: "
                + skipped[0][1])

        plans.sort(key=lambda p: p.start_addr)
        for previous, current in zip(plans, plans[1:]):
            if current.start_addr < previous.end_addr:
                raise _RewriteError("rewrite regions overlap")

        patched_data = bytearray(original_data)
        for plan in plans:
            if len(plan.patched_bytes) != len(plan.original_bytes):
                raise _RewriteError("patch length changed the ELF layout")
            patched_data[
                plan.file_offset:plan.file_offset + len(plan.patched_bytes)
            ] = plan.patched_bytes

        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".asmopt-rewrite-",
                                        dir=str(dst.parent))
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            tmp.write_bytes(bytes(patched_data))
            tmp.chmod(src.stat().st_mode & 0o7777)
            stats.update({
                "patches": len(plans),
                "patched_bytes": sum(len(p.patched_bytes) for p in plans),
                "padding_bytes": sum(p.padding_bytes for p in plans),
                "blocks_patched": len({p.region.block_addr for p in plans}),
                "blocks_skipped": len(skipped),
            })

            after_funcs = _all_instructions(tmp)
            if _function_addresses(after_funcs) != _function_addresses(all_funcs):
                raise _RewriteError("patched binary changed function entry addresses")
            if _block_start_addresses(after_funcs) != _block_start_addresses(all_funcs):
                raise _RewriteError("patched binary changed basic-block starts")
            if _branch_targets(after_funcs) != targets:
                raise _RewriteError("patched binary changed branch or call targets")
            after_possible = (
                (_branch_targets(after_funcs) - {-1})
                | _function_addresses(after_funcs)
                | _block_start_addresses(after_funcs)
            )
            if after_possible != possible_targets:
                raise _RewriteError("patched binary changed possible target addresses")
            if len(_ElfFile.read(tmp).segments) != len(elf.segments):
                raise _RewriteError("patched binary changed ELF program headers")

            for plan in plans:
                written = bytes(patched_data[
                    plan.file_offset:
                    plan.file_offset + len(plan.original_bytes)])
                if written != plan.patched_bytes:
                    raise _RewriteError("patched bytes could not be verified")
                if not written.endswith(_NOPS * plan.padding_bytes):
                    raise _RewriteError("patch padding is missing")

            if src.read_bytes() != original_data:
                raise _RewriteError("source binary changed during rewrite")
            os.replace(tmp, dst)
            tmp = None
        except BaseException as exc:
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError as cleanup_exc:
                    raise _RewriteError(
                        f"rewrite failed ({exc}); temporary file cleanup "
                        f"failed: {cleanup_exc}") from exc
            raise

        return RewriteReport(src, dst, True, "rewritten", tuple(plans),
                             tuple(skipped), stats)
    except _RewriteError as exc:
        return RewriteReport(src, dst, False, str(exc), (), stats)
    except OSError as exc:
        return RewriteReport(src, dst, False, f"I/O error: {exc}", (), stats)

def synthesize_and_rewrite(source: str | Path, destination: str | Path,
                           symbol: str | None = None,
                           options: SynthesisOptions | None = None) -> RewriteReport:
    from asmopt.analyze import load_functions

    src = Path(source)
    funcs = load_functions(src)
    if not funcs:
        return RewriteReport(src, Path(destination), False, "no functions found")
    if symbol is None:
        symbol = "main" if "main" in funcs else sorted(funcs)[0]
    if symbol not in funcs:
        available = ", ".join(sorted(funcs))
        return RewriteReport(src, Path(destination), False,
                             f"symbol {symbol!r} not found ({available})")
    func = funcs[symbol]
    result = synthesize_result_for_function(func, options)
    return rewrite_function(src, destination, func, result, options=options)


def synthesize_result_for_function(func: Function,
                                   options: SynthesisOptions | None = None) -> SynthesisResult:
    from asmopt.synth import synthesize_function

    return synthesize_function(func, options=options)


@dataclass(frozen=True, slots=True)
class LayoutRewriteReport:
    source: Path
    destination: Path
    accepted: bool
    reason: str
    start_addr: int = 0
    end_addr: int = 0
    file_offset: int = 0
    original_size: int = 0
    candidate_size: int = 0
    padding_bytes: int = 0
    original_bytes: bytes = b""
    patched_bytes: bytes = b""
    validation: tuple[str, ...] = ()
    stats: dict[str, int] = field(default_factory=dict)

    def report(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "destination": str(self.destination),
            "accepted": self.accepted,
            "reason": self.reason,
            "start_addr": f"0x{self.start_addr:x}",
            "end_addr": f"0x{self.end_addr:x}",
            "file_offset": f"0x{self.file_offset:x}",
            "original_size": self.original_size,
            "candidate_size": self.candidate_size,
            "padding_bytes": self.padding_bytes,
            "original_bytes": self.original_bytes.hex(),
            "patched_bytes": self.patched_bytes.hex(),
            "validation": list(self.validation),
            "stats": dict(self.stats),
        }


def _norm_operand(op: object):
    if isinstance(op, Target):
        return ("target", int(op.addr))
    if isinstance(op, Mem):
        return ("mem", op.seg, op.disp, op.base, op.index, op.scale)
    if isinstance(op, Decorated):
        return ("dec", _norm_operand(op.inner), op.mask, op.zeroing)
    if isinstance(op, Indirect):
        return ("ind", _norm_operand(op.inner))
    if isinstance(op, Reg):
        return ("reg", op.name)
    if isinstance(op, Imm):
        return ("imm", op.value, op.fmt)
    return op


def _norm_insn(insn: Insn):
    mnemonic = insn.mnemonic
    # Canonicalise branch spellings so that objdump's preferred alias (for
    # example ``je`` for an encoded 0x74 that the parser may call ``jz``)
    # compares equal to the plan template.  Only known direct-branch forms
    # are normalised; malformed direct branches propagate BranchError instead
    # of being silently treated as non-branches.
    short_only = {"loop", "loope", "loopne", "loopz", "loopnz", "jrcxz",
                  "jecxz"}
    if mnemonic in (CONDITIONAL - short_only) or mnemonic in UNCONDITIONAL \
            or mnemonic in CALLING:
        from asmopt.branch import branch_insn_info
        kind, cc, _target = branch_insn_info(insn)
        if kind in ("jmp", "jcc"):
            mnemonic = f"branch:{kind}:{cc}"
        elif kind == "call":
            mnemonic = "branch:call"
    return (tuple(insn.prefixes), mnemonic,
            tuple(_norm_operand(o) for o in insn.operands))


def _plan_stream(start: int, plan):
    """Validate the plan's physical encoding stream and return indexed data."""
    expected = start
    items: dict[int, object] = {}
    block_addrs: set[int] = set()
    for block in plan.blocks:
        if block.insns:
            if block.new_addr != expected:
                raise _RewriteError(
                    f"layout block 0x{block.new_addr:x} is not contiguous "
                    f"(expected 0x{expected:x})")
            block_addrs.add(block.new_addr)
        for item in block.insns:
            if item.addr != expected:
                raise _RewriteError(
                    f"layout instruction 0x{item.addr:x} is not contiguous "
                    f"(expected 0x{expected:x})")
            if item.raw is None or len(item.raw) != item.size:
                raise _RewriteError(
                    f"layout instruction 0x{item.addr:x} has no exact encoding")
            items[item.addr] = item
            expected += item.size
    if not items:
        raise _RewriteError("layout emits no instructions")
    return items, block_addrs, expected - start


def _validate_layout_output(tmp: Path, original_data: bytes, elf: _ElfFile,
                            start: int, end: int, file_offset: int,
                            plan, plan_items, plan_block_addrs: set[int],
                            encoded_len: int,
                            original_entries: set[int],
                            expected_external_targets: set[int]):
    new_data = tmp.read_bytes()
    if len(new_data) != len(original_data):
        raise _RewriteError("layout rewrite changed the ELF file size")
    span_len = end - start
    if (new_data[:file_offset] != original_data[:file_offset] or
            new_data[file_offset + span_len:] !=
            original_data[file_offset + span_len:]):
        raise _RewriteError("layout rewrite modified bytes outside its span")
    patched_region = new_data[file_offset:file_offset + span_len]
    if len(plan_items) == 0:
        raise _RewriteError("empty layout patch")
    elf2 = _ElfFile.read(tmp)
    if (elf2.segments != elf.segments or elf2.sections != elf.sections or
            elf2.symbols != elf.symbols or elf2.relocs != elf.relocs or
            elf2.entry != elf.entry):
        raise _RewriteError("layout rewrite changed ELF metadata")
    sizes2, raw2 = _instruction_data(tmp)
    for addr, item in plan_items.items():
        if raw2.get(addr) != item.raw:
            raise _RewriteError(
                f"encoded bytes at 0x{addr:x} do not read back as planned")
    if patched_region[encoded_len:] != b"\x90" * (span_len - encoded_len):
        raise _RewriteError("layout padding is not all NOPs")
    funcs2 = _all_function_list(tmp)
    entries2 = {f.addr for f in funcs2}
    if entries2 != original_entries:
        raise _RewriteError("layout rewrite changed function entry addresses")
    matches = [f for f in funcs2 if f.addr == start]
    if len(matches) != 1:
        raise _RewriteError("rewritten function entry is missing after writing")
    f2 = matches[0]
    f2_insns: dict[int, Insn] = {}
    f2_block_addrs = {b.addr for b in f2.blocks}
    for block in f2.blocks:
        for insn in block.insns:
            if start <= insn.addr < end:
                if insn.addr in f2_insns:
                    raise _RewriteError("duplicate instruction address")
                f2_insns[insn.addr] = insn
    encoded_end = start + encoded_len
    expected_addrs = sorted(plan_items)
    parsed_addrs = sorted(a for a in f2_insns if a < encoded_end)
    if expected_addrs != parsed_addrs:
        raise _RewriteError(
            "re-disassembly instruction boundaries differ from layout plan")
    for addr in expected_addrs:
        item = plan_items[addr]
        parsed = f2_insns[addr]
        if _norm_insn(parsed) != _norm_insn(item.insn):
            raise _RewriteError(
                f"re-disassembled instruction at 0x{addr:x} differs from plan")
    # Validate all destinations produced by the reparsed CFG.
    for block in f2.blocks:
        for insn in block.insns:
            if not (start <= insn.addr < end):
                continue
            for op in insn.operands:
                if not isinstance(op, Target):
                    continue
                target = op.addr
                if start <= target < end:
                    if target not in plan_block_addrs:
                        raise _RewriteError(
                            f"branch target 0x{target:x} is not a layout block")
                    if target not in f2_block_addrs:
                        raise _RewriteError(
                            f"branch target 0x{target:x} is not a reparsed "
                            "block boundary")
                elif target not in expected_external_targets:
                    raise _RewriteError(
                        f"unexpected external target 0x{target:x} after rewrite")
    # All reparsed block starts inside the encoded region must come from the
    # plan (adjacent fallthrough blocks may legitimately merge, so the set is
    # a subset; no middle-of-instruction or stale block may appear).
    for block in f2.blocks:
        if start <= block.addr < encoded_end:
            if block.addr not in plan_block_addrs:
                raise _RewriteError(
                    f"unexpected reparsed block start 0x{block.addr:x}")
        elif encoded_end <= block.addr < end:
            # Padding after the last emitted instruction may form its own NOP
            # block only (or have merged into a trailing fallthrough block).
            for insn in block.insns:
                blob = raw2.get(insn.addr)
                if blob is None or any(b != 0x90 for b in blob):
                    raise _RewriteError(
                        "unexpected non-NOP code in layout padding")
    return len(f2_insns), len(f2_block_addrs), len(f2.blocks)


def rewrite_layout_function(source: str | Path, destination: str | Path,
                            result) -> LayoutRewriteReport:
    """Write an accepted layout result into a separate ELF copy.

    The original file is never opened for writing.  The complete candidate
    span is emitted at its original virtual address, padded with ``0x90`` to
    the original function span length, and the copy is re-disassembled and its
    CFG rebuilt before the destination path is created.  Relocations,
    interior symbols, external branches into interior blocks, unwind/debug
    metadata, absolute data pointers into the span, and candidates larger than
    the original span are rejected.
    """
    src = Path(source)
    dst = Path(destination)
    stats: dict[str, int] = {}
    try:
        if not result.accepted or result.plan is None:
            raise _RewriteError(
                f"layout candidate is not accepted ({result.reason})")
        plan = result.plan
        if (not plan.verification.equivalent or
                plan.verification.status != "proved"):
            raise _RewriteError("layout verification is not proved")
        if plan.isa_result != "allowed":
            raise _RewriteError(f"layout ISA gate failed: {plan.isa_result}")
        if src.resolve() == dst.resolve():
            raise _RewriteError("destination must differ from source")
        if not src.exists():
            raise _RewriteError("source binary does not exist")
        original_data = src.read_bytes()
        elf = _ElfFile.read(src)
        sizes, raw_map = _instruction_data(src)
        funcs_orig = _all_function_list(src)
        original_entries = {f.addr for f in funcs_orig}
        func = result.original_function
        start = func.addr
        matches = [f for f in funcs_orig if f.addr == start]
        if len(matches) != 1:
            raise _RewriteError("function entry not uniquely found in binary")
        actual = matches[0]
        actual_insns = sorted(
            (i for b in actual.blocks for i in b.insns), key=lambda i: i.addr)
        result_insns = sorted(
            (i for b in func.blocks for i in b.insns), key=lambda i: i.addr)
        if len(actual_insns) != len(result_insns):
            raise _RewriteError(
                "layout result was built for a different function")
        for a, b in zip(actual_insns, result_insns):
            if a.addr != b.addr or _norm_insn(a) != _norm_insn(b):
                raise _RewriteError(
                    "layout result does not match the source disassembly")
        cursor = start
        original_blob = bytearray()
        for insn in actual_insns:
            if insn.addr != cursor:
                raise _RewriteError(
                    f"function instructions are not contiguous at 0x{cursor:x}")
            if insn.addr not in raw_map:
                raise _RewriteError(
                    f"missing encoded bytes for 0x{insn.addr:x}")
            blob = raw_map[insn.addr]
            original_blob.extend(blob)
            cursor += len(blob)
        end = cursor
        span_len = end - start
        if span_len <= 0:
            raise _RewriteError("empty function span")
        # External function/branch/reference overlap checks.  Scan every
        # disassembled instruction (including unlabeled code and code after a
        # function label) so external references into the interior are never
        # missed.
        for other in funcs_orig:
            if other is actual:
                continue
            for block in other.blocks:
                for insn in block.insns:
                    if start <= insn.addr < end:
                        raise _RewriteError(
                            "another function overlaps the rewritten span")
        actual_addrs = {i.addr for i in result_insns}

        def walk_external_ops(op):
            if isinstance(op, (Decorated, Indirect)):
                return walk_external_ops(op.inner)
            return (op,)

        for insn in _all_instruction_nodes(src):
            if insn.addr in actual_addrs or start <= insn.addr < end:
                continue
            for outer in insn.operands:
                for op in walk_external_ops(outer):
                    if isinstance(op, Target) and start < op.addr < end:
                        raise _RewriteError(
                            f"external branch target 0x{op.addr:x} lies "
                            "inside the rewritten function")
                    if isinstance(op, Mem) and op.base == "rip":
                        blob = raw_map.get(insn.addr)
                        if blob is None:
                            raise _RewriteError(
                                "external RIP-relative reference lacks "
                                "encoded bytes")
                        target = insn.addr + len(blob) + (op.disp or 0)
                        if start < target < end:
                            raise _RewriteError(
                                f"external RIP-relative reference to "
                                f"0x{target:x} lies inside the rewritten "
                                "function")
                    if (isinstance(op, Imm) and
                            isinstance(op.value, int) and
                            start < op.value < end):
                        raise _RewriteError(
                            f"external absolute immediate 0x{op.value:x} "
                            "references the rewritten function interior")
        _check_metadata_safe(elf, original_data, start, end, actual)
        file_offset = elf.virtual_to_offset(start, span_len)
        if bytes(original_data[file_offset:file_offset + span_len]) != \
                bytes(original_blob):
            raise _RewriteError(
                "source disassembly bytes do not match the ELF segment")
        plan_items, plan_block_addrs, encoded_len = _plan_stream(start, plan)
        if encoded_len > span_len:
            raise _RewriteError(
                f"layout candidate is {encoded_len} bytes, original span is "
                f"{span_len} bytes")
        expected_external_targets = {
            int(op.addr) for blk in actual.blocks for insn in blk.insns
            for op in insn.operands
            if isinstance(op, Target) and not (start <= op.addr < end)
        }
        for addr, item in plan_items.items():
            if item.role in ("jmp", "jcc", "call") and \
                    item.target_addr is not None:
                t = item.target_addr
                if start <= t < end:
                    if t not in plan_block_addrs:
                        raise _RewriteError(
                            f"layout branch target 0x{t:x} is not a block")
                elif t not in expected_external_targets:
                    raise _RewriteError(
                        f"layout introduced external target 0x{t:x}")
        encoded = plan.encoded_bytes()
        if len(encoded) != encoded_len:
            raise _RewriteError("layout byte stream length mismatch")
        patched_region = encoded + b"\x90" * (span_len - encoded_len)
        new_data = bytearray(original_data)
        new_data[file_offset:file_offset + span_len] = patched_region
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".asmopt-layout-",
                                        dir=str(dst.parent))
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            tmp.write_bytes(bytes(new_data))
            tmp.chmod(src.stat().st_mode & 0o7777)
            checked_insns, checked_blocks, checked_funcs = \
                _validate_layout_output(
                    tmp, original_data, elf, start, end, file_offset,
                    plan, plan_items, plan_block_addrs, encoded_len,
                    original_entries, expected_external_targets)
            if src.read_bytes() != original_data:
                raise _RewriteError("source binary changed during rewrite")
            os.replace(tmp, dst)
            tmp = None
        except BaseException as exc:
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError as cleanup_exc:
                    raise _RewriteError(
                        f"layout rewrite failed ({exc}); temporary file "
                        f"cleanup failed: {cleanup_exc}") from exc
            raise
        stats.update({
            "original_size": span_len,
            "candidate_size": encoded_len,
            "padding_bytes": span_len - encoded_len,
            "instructions": checked_insns,
            "blocks": checked_blocks,
            "functions": checked_funcs,
        })
        validation = (
            "elf_metadata_preserved",
            "outside_span_unchanged",
            "reparsed_instruction_boundaries_match",
            "reparsed_cfg_destinations_valid",
            "original_file_unmodified",
            "separate_destination_written",
        )
        return LayoutRewriteReport(
            src, dst, True, "layout_rewritten",
            start_addr=start, end_addr=end, file_offset=file_offset,
            original_size=span_len, candidate_size=encoded_len,
            padding_bytes=span_len - encoded_len,
            original_bytes=bytes(original_blob),
            patched_bytes=bytes(patched_region),
            validation=validation, stats=stats)
    except _RewriteError as exc:
        return LayoutRewriteReport(src, dst, False, str(exc), stats=stats)
    except OSError as exc:
        return LayoutRewriteReport(src, dst, False, f"I/O error: {exc}",
                                   stats=stats)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError,
            struct.error) as exc:  # malformed plans/context fail closed
        return LayoutRewriteReport(
            src, dst, False,
            f"layout rewrite rejected ({type(exc).__name__}: {exc})",
            stats=stats)


__all__ = [
    "PatchPlan", "RewriteReport", "LayoutRewriteReport", "rewrite_function",
    "rewrite_layout_function", "binary_layout_context",
    "synthesize_and_rewrite", "synthesize_result_for_function",
]
