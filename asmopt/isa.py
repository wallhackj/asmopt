"""Instruction-set availability for asmopt.

This module answers one question only: *may this instruction be emitted on the
configured target?*  How fast it runs is a separate concern (asmopt.cost).

The SIMD knobs follow a deliberately strict model:

* ``--simd=LEVEL`` grants every feature at or below that level in the
  architectural inclusion chain (SSE2 -> SSE3 -> ... -> AVX -> AVX2 ->
  AVX-512 core).  It never grants an independent extension (AES, FMA, GFNI,
  SHA, AVX-VNNI, ...).
* Explicit ``--features=...`` entries extend the set, but their prerequisites
  must already be present.  A missing prerequisite is an error, not something
  silently filled in.
* A feature requiring OS-enabled state (AVX/AVX-512) is rejected unless the
  corresponding XCR0 state is declared available.

The opcode classification below is permission data, not an execution model.
Anything it does not recognise is not claimed to be supported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from asmopt.parse import Decorated, Imm, Indirect, Insn, Mem, Reg, Target


class ISAConfigError(ValueError):
    """The requested ISA configuration is invalid or self-contradictory."""


_ALIASES = {
    "mmx": "mmx",
    "sse": "sse",
    "sse2": "sse2",
    "sse3": "sse3",
    "ssse3": "ssse3",
    "sse41": "sse4.1", "sse4_1": "sse4.1", "sse4.1": "sse4.1",
    "sse42": "sse4.2", "sse4_2": "sse4.2", "sse4.2": "sse4.2",
    "avx": "avx",
    "avx2": "avx2",
    "fma": "fma", "fma3": "fma",
    "avx512": "avx512",
    "avx512f": "avx512f",
    "avx512bw": "avx512bw", "avx512_bw": "avx512bw",
    "avx512cd": "avx512cd", "avx512_cd": "avx512cd",
    "avx512dq": "avx512dq", "avx512_dq": "avx512dq",
    "avx512vl": "avx512vl", "avx512_vl": "avx512vl",
    "avx512vbmi": "avx512vbmi", "avx512_vbmi": "avx512vbmi",
    "avx512vbmi2": "avx512vbmi2", "avx512_vbmi2": "avx512vbmi2",
    "avx512bitalg": "avx512bitalg", "avx512_bitalg": "avx512bitalg",
    "avx512vnni": "avx512vnni", "avx512_vnni": "avx512vnni",
    "aes": "aes", "aesni": "aes", "aes-ni": "aes",
    "vaes": "vaes",
    "pclmul": "pclmul", "pclmulqdq": "pclmul",
    "vpclmul": "vpclmul", "vpclmulqdq": "vpclmul",
    "gfni": "gfni",
    "sha": "sha", "shaext": "sha",
    "avxvnni": "avx_vnni", "avx_vnni": "avx_vnni", "avx-vnni": "avx_vnni",
    "bmi": "bmi1", "bmi1": "bmi1", "bmi2": "bmi2",
}

#: level -> features granted by ``--simd=level``.
LEVELS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "mmx": frozenset({"mmx"}),
    "sse": frozenset({"mmx", "sse"}),
    "sse2": frozenset({"mmx", "sse", "sse2"}),
    "sse3": frozenset({"mmx", "sse", "sse2", "sse3"}),
    "ssse3": frozenset({"mmx", "sse", "sse2", "sse3", "ssse3"}),
    "sse4.1": frozenset({"mmx", "sse", "sse2", "sse3", "ssse3", "sse4.1"}),
    "sse4.2": frozenset({"mmx", "sse", "sse2", "sse3", "ssse3",
                         "sse4.1", "sse4.2"}),
    "avx": frozenset({"mmx", "sse", "sse2", "sse3", "ssse3", "sse4.1",
                      "sse4.2", "avx"}),
    "avx2": frozenset({"mmx", "sse", "sse2", "sse3", "ssse3", "sse4.1",
                       "sse4.2", "avx", "avx2"}),
}

_AVX512_CORE = frozenset({"avx512f", "avx512bw", "avx512cd",
                          "avx512dq", "avx512vl"})
LEVELS["avx512f"] = LEVELS["avx2"] | frozenset({"avx512f"})
LEVELS["avx512"] = (LEVELS["avx2"] | _AVX512_CORE)

#: feature -> prerequisites that must already be enabled.
DEPENDENCIES: dict[str, frozenset[str]] = {
    "sse": frozenset({"mmx"}),
    "sse2": frozenset({"sse"}),
    "sse3": frozenset({"sse2"}),
    "ssse3": frozenset({"sse3"}),
    "sse4.1": frozenset({"ssse3"}),
    "sse4.2": frozenset({"sse4.1"}),
    "avx": frozenset({"sse4.2"}),
    "avx2": frozenset({"avx"}),
    "fma": frozenset({"avx"}),
    "avx512f": frozenset({"avx2"}),
    "avx512bw": frozenset({"avx512f"}),
    "avx512cd": frozenset({"avx512f"}),
    "avx512dq": frozenset({"avx512f"}),
    "avx512vl": frozenset({"avx512f"}),
    "avx512vbmi": frozenset({"avx512f", "avx512bw"}),
    "avx512vbmi2": frozenset({"avx512f", "avx512bw"}),
    "avx512bitalg": frozenset({"avx512f", "avx512bw"}),
    "avx512vnni": frozenset({"avx512f"}),
    "aes": frozenset({"sse2"}),
    "vaes": frozenset({"aes", "avx"}),
    "pclmul": frozenset({"sse2"}),
    "vpclmul": frozenset({"pclmul", "avx"}),
    "gfni": frozenset({"sse2"}),
    "sha": frozenset({"sse2"}),
    "avx_vnni": frozenset({"avx2"}),
    "bmi1": frozenset(),
    "bmi2": frozenset(),
}

ALL_FEATURES = frozenset(_ALIASES.values())


def canonical_feature(name: str) -> str:
    key = name.strip().lower().replace(" ", "")
    key = key.replace("_", "").replace("-", "").replace(".", "")
    if key in _ALIASES:
        return _ALIASES[key]
    for alias, canon in _ALIASES.items():
        if alias.replace("_", "").replace("-", "").replace(".", "") == key:
            return canon
    raise ISAConfigError(f"unknown ISA feature {name!r}")


def canonical_level(name: str) -> str:
    key = name.strip().lower().replace("_", "").replace("-", "").replace(".", "")
    for level in LEVELS:
        if level.replace(".", "") == key:
            return level
    raise ISAConfigError(f"unknown SIMD level {name!r}")


@dataclass(frozen=True, slots=True)
class ISAConfig:
    """A closed, dependency-checked set of enabled ISA features."""

    features: frozenset[str]
    os_avx: bool = True
    os_avx512: bool = True

    @classmethod
    def from_simd(cls, level: str, *, features=(), os_avx: bool = True,
                  os_avx512: bool = True) -> "ISAConfig":
        return cls.resolve(simd=level, features=features,
                           os_avx=os_avx, os_avx512=os_avx512)

    @classmethod
    def resolve(cls, *, simd: str | None = "SSE2", features=(),
                os_avx: bool = True, os_avx512: bool = True) -> "ISAConfig":
        base_level = "sse2" if simd is None else canonical_level(simd)
        enabled: set[str] = set(LEVELS[base_level])
        extra = {canonical_feature(f) for f in features}
        # `avx512` as a feature is shorthand for the core subsets.
        if "avx512" in extra:
            extra.remove("avx512")
            extra |= set(_AVX512_CORE)
        enabled |= extra
        # Validate prerequisites for explicitly requested features and for
        # anything already pulled in by a level.
        missing: dict[str, set[str]] = {}
        for f in sorted(enabled):
            need = DEPENDENCIES.get(f, frozenset()) - enabled
            if need:
                missing[f] = set(need)
        if missing:
            detail = ", ".join(f"{k} needs {sorted(v)}" for k, v in missing.items())
            raise ISAConfigError(f"ISA feature prerequisites missing: {detail}")
        if "avx" in enabled and not os_avx:
            raise ISAConfigError("AVX/AVX2 requires OS-enabled XMM/YMM state")
        if any(f.startswith("avx512") for f in enabled) and not os_avx512:
            raise ISAConfigError("AVX-512 requires OS-enabled ZMM/mask state")
        return cls(frozenset(enabled), os_avx, os_avx512)

    def supports_feature(self, feature: str) -> bool:
        return canonical_feature(feature) in self.features

    def supports_features(self, required) -> tuple[bool, frozenset[str]]:
        req = frozenset(required)
        missing = frozenset(f for f in req if f not in self.features)
        if missing:
            return False, missing
        if "avx" in req and not self.os_avx:
            return False, frozenset({"os_avx"})
        if any(f.startswith("avx512") for f in req) and not self.os_avx512:
            return False, frozenset({"os_avx512"})
        return True, frozenset()

    def supports_insn(self, insn: Insn) -> bool:
        req = required_features(insn)
        ok, _ = self.supports_features(req)
        return ok


# --------------------------------------------------------------------------
# Opcode permission classification.
# --------------------------------------------------------------------------

# Legacy SSE baseline families (SSE1).
_SSE1_PREFIXES = (
    "movaps", "movups", "movss", "movhlps", "movlhps", "movhps", "movlps",
    "movmskps", "addps", "subps", "mulps", "divps", "sqrtps", "rcpps",
    "rsqrtps", "maxps", "minps", "andps", "andnps", "orps", "xorps",
    "cmpps", "cmpeqps", "cmpltps", "cmpleps", "cmpunordps", "cmpneqps",
    "cmpnltps", "cmpnleps", "cmpordps", "shufps", "unpcklps", "unpckhps",
    "cvtpi2ps", "cvtps2pi", "cvttps2pi", "cvtsi2ss", "cvtss2si",
    "cvttss2si", "ldmxcsr", "stmxcsr", "maskmovq", "movntps", "movntq",
    "prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2", "sfence",
    "pshufw", "pinsrw", "pextrw", "pavgb", "pavgw", "pminub", "pmaxub",
    "pmulhuw", "pmulhw",
)
_SSE2_PREFIXES = (
    "movapd", "movupd", "movsd", "movhpd", "movlpd", "movmskpd",
    "addpd", "subpd", "mulpd", "divpd", "sqrtpd", "maxpd", "minpd",
    "andpd", "andnpd", "orpd", "xorpd", "cmppd", "cmpeqpd", "cmpltpd",
    "cmplepd", "cmpunordpd", "cmpneqpd", "cmpnltpd", "cmpnlepd", "cmpordpd",
    "shufpd", "unpcklpd", "unpckhpd", "cvtpd2ps", "cvtps2pd", "cvtdq2ps",
    "cvtps2dq", "cvttps2dq", "cvtsd2ss", "cvtss2sd", "cvtsd2si",
    "cvttsd2si", "cvtsi2sd", "cvtpd2dq", "cvttpd2dq", "movdq2q", "movq2dq",
    "movd", "movq", "movdqa", "movdqu", "movntdq", "movntpd", "movnti",
    "maskmovdqu", "clflush", "lfence", "mfence", "pause",
    "paddb", "paddw", "paddd", "paddq", "psubb", "psubw", "psubd", "psubq",
    "paddsb", "paddsw", "paddusb", "paddusw", "psubsb", "psubsw",
    "psubusb", "psubusw", "pand", "pandn", "por", "pxor", "pcmpeqb",
    "pcmpeqw", "pcmpeqd", "pcmpgtb", "pcmpgtw", "pcmpgtd", "pmullw",
    "pmuludq", "pmaddwd", "psllw", "pslld", "psllq", "psrlw", "psrld",
    "psrlq", "psraw", "psrad", "pslldq", "psrldq", "punpcklbw", "punpcklwd",
    "punpckldq", "punpcklqdq", "punpckhbw", "punpckhwd", "punpckhdq",
    "punpckhqdq", "packsswb", "packssdw", "packuswb", "pmovmskb",
    "pshufd", "pshuflw", "pshufhw", "pmulhuw", "psadbw", "pavgb", "pavgw",
    "pminub", "pmaxub", "movddup",
)
_SSE3_EXACT = frozenset({
    "addsubpd", "addsubps", "haddpd", "haddps", "hsubpd", "hsubps",
    "lddqu", "movddup", "movshdup", "movsldup", "fisttp", "monitor",
    "mwait",
})
_SSSE3_EXACT = frozenset({
    "pshufb", "phaddw", "phaddd", "phaddsw", "phsubw", "phsubd", "phsubsw",
    "pmaddubsw", "pmulhrsw", "psignb", "psignw", "psignd", "palignr",
    "pabsb", "pabsw", "pabsd",
})
_SSE41_EXACT = frozenset({
    "pmulld", "pmuldq", "pcmpeqq", "ptest", "pmovsxbw", "pmovsxbd",
    "pmovsxbq", "pmovsxwd", "pmovsxwq", "pmovsxdq", "pmovzxbw", "pmovzxbd",
    "pmovzxbq", "pmovzxwd", "pmovzxwq", "pmovzxdq", "pminsb", "pminsd",
    "pminuw", "pminud", "pmaxsb", "pmaxsd", "pmaxuw", "pmaxud", "pblendvb",
    "blendvps", "blendvpd", "blendps", "blendpd", "pblendw", "roundps",
    "roundpd", "roundss", "roundsd", "dpps", "dppd", "extractps", "insertps",
    "pinsrb", "pinsrd", "pinsdq", "pextrb", "pextrd", "pextrq", "packusdw",
    "phminposuw", "mpsadbw", "movntdqa",
})
_SSE42_EXACT = frozenset({
    "pcmpgtq", "crc32", "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm",
})

#: VEX integer operations whose *new* instruction semantics require AVX2 even
#: at 128 bits (they did not exist in AVX).
_AVX2_ONLY_INT = frozenset({
    "vpbroadcastb", "vpbroadcastw", "vpbroadcastd", "vpbroadcastq",
    "vbroadcasti128", "vinserti128", "vextracti128", "vperm2i128",
    "vpermd", "vpermps", "vpermq", "vpermpd", "vpblendd", "vpsllvd",
    "vpsllvq", "vpsrlvd", "vpsrlvq", "vpsravd", "vpmaskmovd", "vpmaskmovq",
    "vpgatherdd", "vpgatherdq", "vpgatherqd", "vpgatherqq",
    "vpmaddubsw", "vpmulhrsw", "vpalignr",
})

#: EVEX-only base mnemonics (most exist in AVX-512F, with BW/DQ/VBMI overrides).
_EVEX_ONLY = frozenset({
    "vpternlogd", "vpternlogq", "vcompressps", "vcompresspd",
    "vpcompressd", "vpcompressq",
    "vexpandps", "vexpandpd", "vpexpandd", "vpexpandq",
    "vscalefps", "vscalefpd", "vscalefss", "vscalefsd",
    "vgetexpps", "vgetexppd", "vgetexpss", "vgetexpsd",
    "vrndscaleps", "vrndscalepd", "vrndscaless", "vrndscalesd",
    "vrcp14ps", "vrcp14pd", "vrcp14ss", "vrcp14sd",
    "vrsqrt14ps", "vrsqrt14pd", "vrsqrt14ss", "vrsqrt14sd",
    "vfixupimmps", "vfixupimmpd", "vfixupimmss", "vfixupimmsd",
    "vgetmantps", "vgetmantpd", "vgetmantss", "vgetmantsd",
    "vreduceps", "vreducepd", "vreducess", "vreducesd",
    "vpermt2d", "vpermt2q", "vpermt2ps", "vpermt2pd", "vpermt2b",
    "vpermt2w", "vpermi2d", "vpermi2q", "vpermi2ps", "vpermi2pd",
    "vpermi2b", "vpermi2w", "vpermb", "vpermw", "vpmultishiftqb",
    "vpmovm2b", "vpmovm2w", "vpmovm2d", "vpmovm2q", "vpmovb2m",
    "vpmovw2m", "vpmovd2m", "vpmovq2m",
    "vpmovdb", "vpmovdw", "vpmovqb", "vpmovqd", "vpmovqw", "vpmovwb",
    "vpmovsdb", "vpmovsdw", "vpmovsqb", "vpmovsqd", "vpmovsqw", "vpmovswb",
    "vpmovusdb", "vpmovusdw", "vpmovusqb", "vpmovusqd", "vpmovusqw",
    "vpmovuswb", "vpcmpb", "vpcmpw", "vpcmpd", "vpcmpq", "vpcmpub",
    "vpcmpuw", "vpcmpud", "vpcmpuq", "vptestmb", "vptestmw", "vptestmd",
    "vptestmq", "vptestnmb", "vptestnmw", "vptestnmd", "vptestnmq",
    "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
    "vmovdqa32", "vmovdqa64",
    "vscatterdps", "vscatterdpd", "vscatterqps", "vscatterqpd",
    "vgatherdps", "vgatherdpd", "vgatherqps", "vgatherqpd",
    "vpcompressb", "vpcompressw", "vpexpandb", "vpexpandw",
    "vpshldw", "vpshldd", "vpshldq", "vpshldvw", "vpshldvd", "vpshldvq",
    "vpshrdw", "vpshrdd", "vpshrdq", "vpshrdvw", "vpshrdvd", "vpshrdvq",
    "vpopcntb", "vpopcntw",
    "kmovb", "kmovw", "kmovd", "kmovq", "kandb", "kandw", "kandd", "kandq",
    "kandnb", "kandnw", "kandnd", "kandnq", "korb", "korw", "kord", "korq",
    "kxorb", "kxorw", "kxord", "kxorq", "knotb", "knotw", "knotd", "knotq",
    "kortestb", "kortestw", "kortestd", "kortestq", "ktestb", "ktestw",
    "ktestd", "ktestq", "kshiftlb", "kshiftlw", "kshiftld", "kshiftlq",
    "kshiftrb", "kshiftrw", "kshiftrd", "kshiftrq", "kunpckbw", "kunpckwd",
    "kunpckdq",
})
_EVEX_FLOAT = _EVEX_ONLY
_AVX512_DQ = frozenset({
    "vpmullq", "vcvtqq2pd", "vcvtqq2ps", "vcvtps2qq", "vcvtpd2qq",
    "vcvttps2qq", "vcvttpd2qq", "vpmovm2d", "vpmovm2q", "vpmovd2m",
    "vpmovq2m", "vpcmpq", "vptestmq",
})
_AVX512_BW = frozenset({
    "vpaddb", "vpaddw", "vpsubb", "vpsubw", "vpcmpb", "vpcmpw",
    "vpermw", "vpmovwb", "vpmovswb", "vpmovuswb", "vpmovdb", "vpmovsdb",
    "vpmovusdb", "vpmovdw", "vpmovsdw", "vpmovusdw", "vpshufb",
    "vpmaddubsw", "vpmulhrsw", "vpsllw", "vpsrlw", "vpsraw", "vpaddsw",
    "vpaddusb", "vpaddusw", "vpsubsw", "vpsubusb", "vpsubusw",
    "vmovdqu8", "vmovdqu16", "vpmovm2b", "vpmovm2w", "vpmovb2m",
    "vpmovw2m", "vpmovqb", "vpmovsqb", "vpmovusqb", "vpmovqw", "vpmovsqw",
    "vpmovusqw", "vptestmb", "vptestmw", "vptestnmb", "vptestnmw",
    "vpermt2w", "vpermi2w", "kandb", "kandw", "kandnb", "kandnw", "korb",
    "korw", "kxorb", "kxorw", "knotb", "knotw", "kortestb", "kortestw",
    "ktestb", "ktestw", "kshiftlb", "kshiftlw", "kshiftrb", "kshiftrw",
    "kunpckbw",
})
_AVX512_VBMI = frozenset({
    "vpermb", "vpermt2b", "vpermi2b", "vpmultishiftqb",
})
_AVX512_VBMI2 = frozenset({
    "vpcompressb", "vpcompressw", "vpexpandb", "vpexpandw",
    "vpshldw", "vpshldd", "vpshldq", "vpshldvw", "vpshldvd", "vpshldvq",
    "vpshrdw", "vpshrdd", "vpshrdq", "vpshrdvw", "vpshrdvd", "vpshrdvq",
})
_AVX512_BITALG = frozenset({"vpopcntb", "vpopcntw"})
_AVX512_CD = frozenset({
    "vplzcntd", "vplzcntq", "vpconflictd", "vpconflictq",
})
_K_MNEMONICS = _EVEX_ONLY


def _unwrap(op):
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _reg_names(insn: Insn) -> set[str]:
    out: set[str] = set()

    def walk(op):
        if isinstance(op, Reg):
            out.add(op.name)
        elif isinstance(op, Mem):
            for p in (op.base, op.index):
                if p:
                    out.add(p)
        elif isinstance(op, (Decorated, Indirect)):
            walk(op.inner)

    for o in insn.operands:
        walk(o)
    return out


def _vector_width(insn: Insn) -> int:
    names = _reg_names(insn)
    if any(n.startswith("zmm") for n in names):
        return 512
    if any(n.startswith("ymm") for n in names):
        return 256
    if any(n.startswith("xmm") for n in names):
        return 128
    if any(n.startswith("mm") for n in names):
        return 64
    return 0


def _has_mask(insn: Insn) -> bool:
    def walk(op) -> bool:
        if isinstance(op, Decorated):
            return bool(op.mask or op.zeroing) or walk(op.inner)
        if isinstance(op, Indirect):
            return walk(op.inner)
        return False

    return any(walk(o) for o in insn.operands)


def _has_vector_reg(insn: Insn) -> bool:
    return any(n.startswith(("xmm", "ymm", "zmm", "mm")) for n in _reg_names(insn))


def _has_k_reg(insn: Insn) -> bool:
    return any(n.startswith("k") and n[1:].isdigit() for n in _reg_names(insn))


def encoding_kind(insn: Insn) -> str:
    """Return 'legacy', 'vex', or 'evex' for an instruction."""
    if (_has_mask(insn) or _vector_width(insn) == 512
            or insn.mnemonic in _EVEX_ONLY or _has_k_reg(insn)):
        return "evex"
    if insn.mnemonic.startswith("v"):
        return "vex"
    return "legacy"


def _base_stem(mnemonic: str) -> str:
    """Strip an AT&T size suffix from a scalar-style legacy mnemonic."""
    for suffix in ("b", "w", "l", "q"):
        if mnemonic.endswith(suffix) and mnemonic[:-1] in _SSE2_PREFIXES:
            return mnemonic[:-1]
    return mnemonic


#: Known scalar (non-vector) mnemonics.  Anything not listed here and not a
#: known conditional/predicated form is *unknown*, never silently permitted.
_SCALAR_BASES = frozenset({
    # moves and address arithmetic
    "mov", "movabs", "lea", "movbe", "movnti", "cmov", "set",
    "movzx", "movsx", "movsxd", "movzb", "movzw", "movsb", "movsw",
    "movzbl", "movzwl", "movzbq", "movzwq", "movsbl", "movswl", "movsbq",
    "movswq", "movsl", "movslq", "movb", "movw", "movl", "movq",
    # integer ALU
    "add", "adc", "sub", "sbb", "and", "or", "xor", "not", "neg", "inc",
    "dec", "cmp", "test", "mul", "imul", "div", "idiv", "shl", "sal",
    "shr", "sar", "rol", "ror", "rcl", "rcr", "shld", "shrd", "bt", "bts",
    "btr", "btc", "bsf", "bsr", "popcnt", "lzcnt", "tzcnt", "bswap", "xchg",
    "xadd", "cmpxchg", "cmpxchg8b", "cmpxchg16b", "adcx", "adox",
    # BMI / bit manipulation
    "andn", "bextr", "blsi", "blsmsk", "blsr", "bzhi", "pdep", "pext",
    "mulx", "rorx", "sarx", "shlx", "shrx",
    # stack and control
    "push", "pushq", "pushw", "pushf", "pushfq", "pusha", "pushad",
    "pop", "popq", "popw", "popf", "popfq", "popa", "popad", "leave",
    "ret", "retq", "retf", "iret", "iretq", "call", "callq", "jmp", "jmpq",
    "loop", "loope", "loopne", "loopz", "loopnz", "jrcxz", "jecxz",
    "nop", "nopw", "nopl", "nopq", "endbr64", "endbr32", "ud0", "ud1",
    "ud2", "hlt", "syscall", "sysret", "int", "int3", "into", "sysenter",
    "sysexit", "pause", "lfence", "mfence", "sfence", "clflush", "clflushopt",
    "prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2", "prefetchw",
    "ldmxcsr", "stmxcsr", "fxsave", "fxrstor", "xgetbv", "xsetbv", "cpuid",
    "rdtsc", "rdtscp", "rdmsr", "wrmsr", "in", "out", "cld", "std", "clc",
    "stc", "cmc", "lahf", "sahf", "cqto", "cltq", "cltd", "cwtl", "cbtw",
    "cwde", "cdqe", "cwtd", "cdq", "cbw",
    # conditional branches
    "jo", "jno", "jb", "jnae", "jc", "jae", "jnb", "jnc", "je", "jz",
    "jne", "jnz", "jbe", "jna", "ja", "jnbe", "js", "jns", "jp", "jpe",
    "jnp", "jpo", "jl", "jnge", "jge", "jnl", "jle", "jng", "jg", "jnle",
    # string ops
    "movsb", "movsw", "movsl", "movsq", "stosb", "stosw", "stosl", "stosq",
    "lodsb", "lodsw", "lodsl", "lodsq", "scasb", "scasw", "scasl", "scasq",
    "cmpsb", "cmpsw", "cmpsl", "cmpsq", "insb", "insw", "insl", "outsb",
    "outsw", "outsl", "rep",
    # scalar FP / conversions
    "movss", "movsd", "addss", "addsd", "subss", "subsd", "mulss", "mulsd",
    "divss", "divsd", "sqrtss", "sqrtsd", "maxss", "maxsd", "minss", "minsd",
    "ucomiss", "ucomisd", "comiss", "comisd", "cvtsi2ss", "cvtsi2sd",
    "cvtss2si", "cvtsd2si", "cvttss2si", "cvttsd2si", "cvtss2sd", "cvtsd2ss",
    "roundss", "roundsd", "rcpss", "rsqrtss", "cvtpi2ps", "cvtps2pi",
    "cvttps2pi", "movd", "movq",
})

_COND_SUFFIXES = frozenset({
    "o", "no", "b", "c", "nae", "ae", "nb", "nc", "e", "z", "ne", "nz",
    "be", "na", "a", "nbe", "s", "ns", "p", "pe", "np", "po", "l", "nge",
    "ge", "nl", "le", "ng", "g", "nle",
})


def _known_scalar(mnemonic: str) -> bool:
    m = mnemonic
    if m in _SCALAR_BASES:
        return True
    if m.startswith(("cmov", "set", "j")) and m[1 if m.startswith("j") else
                                                    (4 if m.startswith("cmov") else 3):] in _COND_SUFFIXES:
        return True
    for suffix in ("b", "w", "l", "q"):
        if m.endswith(suffix) and (m[:-1] in _SCALAR_BASES
                                   or (m[:-1].startswith(("cmov", "set", "j"))
                                       and _known_scalar(m[:-1]))):
            return True
    return False


def required_features(insn: Insn) -> frozenset[str]:
    """Feature set required to execute/emit ``insn``.

    Returns an empty set both for scalar instructions (no SIMD feature
    required) and for unrecognised instructions.  Callers that must reject
    unknown opcodes use asmopt.synth.catalog rather than treating this empty
    set as permission.
    """
    m = insn.mnemonic
    if not m:
        return frozenset()
    # Memory fence/prefetch/legacy scalar are not vector features.
    if m in ("sfence", "lfence", "mfence", "clflush", "ldmxcsr", "stmxcsr",
             "prefetchnta", "prefetcht0", "prefetcht1", "prefetcht2"):
        return frozenset({"sse"} if m in ("ldmxcsr", "stmxcsr", "prefetchnta",
                                          "prefetcht0", "prefetcht1",
                                          "prefetcht2") else set())

    names = _reg_names(insn)
    width = _vector_width(insn)
    evex = encoding_kind(insn) == "evex"
    is_vec = _has_vector_reg(insn) or m.startswith("v") or _has_k_reg(insn)
    if not is_vec:
        if not _known_scalar(m):
            return frozenset({"unknown"})
        return frozenset()

    req: set[str] = set()
    # Determine base family for both legacy and VEX/EVEX spellings.
    vm = m[1:] if m.startswith("v") else m

    # Independent extensions first.
    if m.startswith(("aes", "vaes")) or vm.startswith("aes"):
        req.add("vaes" if m.startswith("v") else "aes")
        if m.startswith("v"):
            req.add("avx")
    if "pclmul" in m:
        req.add("vpclmul" if m.startswith("v") else "pclmul")
        if m.startswith("v"):
            req.add("avx")
    if "gf2p8" in m:
        req.add("gfni")
        if m.startswith("v"):
            req.add("avx")
    if m.startswith(("sha1", "sha256", "vsha")):
        req.add("sha")
        if m.startswith("v"):
            req.add("avx")
    if (vm in ("pdpbusd", "pdpbusds", "pdpwssd", "pdpwssds", "dpbusd",
               "dpwssd") or "dpbusd" in m or "dpwssd" in m):
        if evex:
            req.add("avx512vnni")
        else:
            req.add("avx_vnni")
            req.add("avx2")
    if m.startswith(("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub",
                     "vfmsubadd")):
        req.add("fma")
        req.add("avx")
    if m.startswith("vzero"):
        return _with_avx_level(req | {"avx"}, width, evex)

    # MMX registers.
    if any(n.startswith("mm") for n in names):
        req.add("mmx")

    # EVEX / AVX-512 core and subsets.
    if evex:
        req.add("avx512f")
        if width and width < 512:
            req.add("avx512vl")
        if m in _AVX512_CD:
            req.add("avx512cd")
        if m in _AVX512_DQ or m.startswith(("vpmullq", "vcvtqq", "vcvtps2qq",
                                           "vcvtpd2qq", "vcvttps2qq",
                                           "vcvttpd2qq")):
            req.add("avx512dq")
        if m in _AVX512_BW:
            req.add("avx512bw")
        if m in _AVX512_VBMI:
            req.add("avx512vbmi")
        if m in _AVX512_VBMI2:
            req.add("avx512vbmi2")
        if m in _AVX512_BITALG:
            req.add("avx512bitalg")
        if m.startswith(("kmov", "kand", "kor", "kxor", "knot", "kortest",
                         "ktest", "kshift", "kunpck")):
            req.add("avx512f")
        return frozenset(req)

    # VEX (AVX / AVX2) encodings.
    if m.startswith("v"):
        req.add("avx")
        # AVX2-only integer opcodes.
        if vm in _AVX2_ONLY_INT or m in _AVX2_ONLY_INT:
            req.add("avx2")
        elif width == 256 and _is_integer_vector(m):
            req.add("avx2")
        # VEX integer packed arithmetic (xmm/ymm) not in the AVX2-only list.
        if width == 256 and m.startswith("vp"):
            req.add("avx2")
        return _with_avx_level(req, width, evex)

    # Legacy SSE families.  Longest/most-specific families first.
    if m in _SSE42_EXACT:
        req.add("sse4.2")
    elif m in _SSE41_EXACT:
        req.add("sse4.1")
    elif m in _SSSE3_EXACT:
        req.add("ssse3")
    elif m in _SSE3_EXACT:
        req.add("sse3")
    elif m in _SSE2_PREFIXES or _base_stem(m) in _SSE2_PREFIXES:
        req.add("sse2")
    elif m in _SSE1_PREFIXES or _base_stem(m) in _SSE1_PREFIXES:
        req.add("sse")
    elif m in ("paddb", "paddw", "paddd", "paddq"):
        req.add("sse2")
    else:
        # An independent extension mnemonic (AES/GFNI/SHA/...) already has
        # its required feature(s).  Anything else is not permissioned.
        if not req:
            return frozenset({"unknown"})
        return frozenset(req)

    # MMX variants of packed integer ops need mmx.
    if width == 64:
        req.add("mmx")
    if m in ("movd", "movq"):
        req.add("sse2" if width >= 128 else "mmx")
    return frozenset(req)


def _with_avx_level(req: set[str], width: int, evex: bool) -> frozenset[str]:
    # AVX-encoded 128-bit FP/integer instructions require AVX itself.
    return frozenset(req)


def _is_integer_vector(mnemonic: str) -> bool:
    """Best-effort classifier for VEX packed-integer ops (AVX2 at 256-bit)."""
    m = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
    if m.startswith(("p", "pmov", "pack", "punpck", "pshuf", "psll", "psrl",
                     "psra", "palign", "phadd", "phsub", "pabs", "psign",
                     "pmadd", "pmul", "pavg", "pmin", "pmax", "pcmpeq",
                     "pcmpgt", "ptest")):
        return True
    if m.startswith(("movdqa", "movdqu", "movntdq", "movntdqa", "movd",
                     "movq", "pmovmskb")):
        return True
    return False


# --------------------------------------------------------------------------
# Decorative helpers for callers that need predicate/availability details.
# --------------------------------------------------------------------------

def os_state_requirements(features) -> set[str]:
    req = set()
    for f in features:
        if f.startswith("avx512"):
            req.add("os_avx512")
        if f in ("avx", "avx2", "fma", "vaes", "vpclmul", "avx_vnni"):
            req.add("os_avx")
    return req


__all__ = [
    "ALL_FEATURES", "DEPENDENCIES", "ISAConfig", "ISAConfigError", "LEVELS",
    "canonical_feature", "canonical_level", "encoding_kind", "features_for",
    "os_state_requirements", "required_features",
]


def features_for(insn: Insn) -> frozenset[str]:
    """Alias used by tests/documentation: features needed by an instruction."""
    req = required_features(insn)
    return frozenset(f for f in req if f != "unknown")
