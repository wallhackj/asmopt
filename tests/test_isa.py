"""ISA configuration: what instructions are legal on the target.

Availability is deliberately independent of performance modelling
(asmopt.cost).  --simd sets a maximum legacy/VEX/EVEX vector level; independent
extensions (AES, FMA, GFNI, SHA, AVX-VNNI, ...) must be requested explicitly.
"""
import unittest

from asmopt.isa import (ISAConfig, ISAConfigError, encoding_kind,
                        features_for, required_features)
from asmopt.parse import parse_line


def insn(text: str):
    return parse_line(f"  1000:\t{text}")


class TestConfiguration(unittest.TestCase):
    def test_avx2_implies_avx_and_sse_but_not_avx512(self):
        cfg = ISAConfig.from_simd("AVX2")
        self.assertTrue(cfg.supports_feature("avx2"))
        self.assertTrue(cfg.supports_feature("avx"))
        self.assertTrue(cfg.supports_feature("sse4.2"))
        self.assertFalse(cfg.supports_feature("avx512f"))
        self.assertFalse(cfg.supports_feature("aes"))

    def test_avx512_is_not_in_avx2_config(self):
        cfg = ISAConfig.from_simd("AVX2")
        self.assertFalse(cfg.supports_insn(insn("vaddps %zmm0,%zmm1,%zmm2")))
        self.assertFalse(cfg.supports_insn(insn("vpternlogd $0xff,%zmm0,%zmm1,%zmm2")))
        self.assertTrue(ISAConfig.from_simd("AVX512").supports_insn(
            insn("vpternlogd $0xff,%zmm0,%zmm1,%zmm2")))

    def test_independent_extensions_are_not_auto_enabled(self):
        cfg = ISAConfig.from_simd("AVX2")
        self.assertFalse(cfg.supports_insn(insn("aesenc %xmm1,%xmm0")))
        self.assertFalse(cfg.supports_insn(insn("vfmadd132ps %xmm1,%xmm2,%xmm0")))
        self.assertFalse(cfg.supports_insn(insn("vaesenc %xmm1,%xmm2,%xmm0")))
        self.assertFalse(cfg.supports_insn(insn("vpdpbusd %xmm1,%xmm2,%xmm0")))

    def test_explicit_features_enable_their_dependencies(self):
        cfg = ISAConfig.resolve(simd="AVX2", features=("AES", "FMA", "AVX-VNNI"))
        self.assertTrue(cfg.supports_insn(insn("aesenc %xmm1,%xmm0")))
        self.assertTrue(cfg.supports_insn(insn("vfmadd132ps %xmm1,%xmm2,%xmm0")))
        self.assertTrue(cfg.supports_insn(insn("vpdpbusd %xmm1,%xmm2,%xmm0")))

    def test_avx512_subset_dependency(self):
        with self.assertRaises(ISAConfigError):
            ISAConfig.resolve(simd=None, features=("AVX512BW",))
        cfg = ISAConfig.resolve(simd="AVX2", features=("AVX512F", "AVX512BW"))
        self.assertTrue(cfg.supports_insn(
            insn("vaddps %zmm0,%zmm1,%zmm0{%k1}{z}")))
        self.assertFalse(cfg.supports_feature("avx512vl"))
        self.assertFalse(cfg.supports_insn(
            insn("vpaddb %xmm0,%xmm1,%xmm0{%k1}{z}")))

    def test_os_vector_state_is_required_for_avx(self):
        with self.assertRaises(ISAConfigError):
            ISAConfig.resolve(simd="AVX2", os_avx=False)
        with self.assertRaises(ISAConfigError):
            ISAConfig.resolve(simd="AVX512", os_avx512=False)
        cfg = ISAConfig.from_simd("SSE2")
        self.assertTrue(cfg.supports_insn(insn("paddd %xmm1,%xmm0")))


class TestEncodingAndFeatures(unittest.TestCase):
    def test_legacy_vex_evex_distinction(self):
        self.assertEqual(encoding_kind(insn("addps %xmm1,%xmm0")), "legacy")
        self.assertEqual(encoding_kind(insn("vaddps %xmm1,%xmm0,%xmm0")), "vex")
        self.assertEqual(encoding_kind(insn("vaddps %xmm1,%xmm0,%xmm0")), "vex")
        self.assertEqual(encoding_kind(
            insn("vaddps %zmm1,%zmm0,%zmm2{%k1}")), "evex")

    def test_sse_family_features(self):
        self.assertIn("sse", features_for(insn("addps %xmm1,%xmm0")))
        self.assertIn("sse2", features_for(insn("paddd %xmm1,%xmm0")))
        self.assertIn("sse3", features_for(insn("lddqu (%rax),%xmm0")))
        self.assertIn("ssse3", features_for(insn("pshufb %xmm1,%xmm0")))
        self.assertIn("sse4.1", features_for(insn("pmulld %xmm1,%xmm0")))
        self.assertIn("sse4.2", features_for(insn("pcmpgtq %xmm1,%xmm0")))

    def test_avx2_requires_avx2_for_ymm_integer(self):
        self.assertIn("avx", features_for(insn("vaddps %xmm1,%xmm2,%xmm0")))
        self.assertIn("avx2", features_for(insn("vpaddd %ymm1,%ymm2,%ymm0")))
        self.assertNotIn("avx2", features_for(insn("vpaddd %xmm1,%xmm2,%xmm0")))

    def test_avx512_width_selects_vl_and_extension(self):
        self.assertIn("avx512f", features_for(insn("vaddps %zmm1,%zmm2,%zmm0")))
        self.assertIn("avx512vl", features_for(insn("vaddps %xmm1,%xmm2,%xmm0{%k1}")))
        self.assertIn("avx512bw", features_for(insn("vpaddb %zmm1,%zmm2,%zmm0")))
        self.assertIn("avx512dq", features_for(insn("vpmullq %zmm1,%zmm2,%zmm0")))
        self.assertIn("avx512cd", features_for(insn("vplzcntd %zmm1,%zmm0")))

    def test_unknown_instruction_is_not_claimed_supported(self):
        self.assertIn("unknown",
                      required_features(insn("frobnicate %rax,%rbx")))
        self.assertFalse(ISAConfig.from_simd("SSE2").supports_insn(
            insn("frobnicate %rax,%rbx")))

    def test_evex_only_instructions_are_not_classified_vex(self):
        for text in (
            "vrcp14ps %zmm1,%zmm0",
            "vfixupimmps $0,%zmm1,%zmm2,%zmm0",
            "vmovdqu8 %ymm1,%ymm0",
            "vmovdqa64 %ymm1,%ymm0",
            "vpermb %zmm1,%zmm2,%zmm0",
            "vpermt2w %xmm1,%xmm2,%xmm0",
        ):
            with self.subTest(text=text):
                i = insn(text)
                self.assertEqual(encoding_kind(i), "evex")
                self.assertIn("avx512f", required_features(i))
        self.assertFalse(ISAConfig.from_simd("AVX2").supports_insn(
            insn("vrcp14ps %xmm1,%xmm0")))
        self.assertFalse(ISAConfig.from_simd("AVX2").supports_insn(
            insn("vmovdqu8 %ymm1,%ymm0")))

    def test_avx512_subset_requirements(self):
        self.assertIn("avx512bw", required_features(insn("vmovdqu8 %ymm1,%ymm0")))
        self.assertIn("avx512vl", required_features(insn("vmovdqu8 %ymm1,%ymm0")))
        self.assertIn("avx512bw", required_features(insn("vpmovm2b %k1,%zmm0")))
        self.assertIn("avx512bw", required_features(insn("vptestnmb %zmm1,%zmm2,%k0")))
        self.assertIn("avx512vbmi", required_features(insn("vpermb %zmm1,%zmm2,%zmm0")))
        self.assertFalse(ISAConfig.from_simd("AVX512").supports_insn(
            insn("vpermb %zmm1,%zmm2,%zmm0")))
        self.assertTrue(ISAConfig.resolve(
            simd="AVX512", features=("AVX512VBMI",)).supports_insn(
                insn("vpermb %zmm1,%zmm2,%zmm0")))

    def test_avx512_shorthand_does_not_silently_add_prerequisites(self):
        with self.assertRaises(ISAConfigError):
            ISAConfig.resolve(simd="SSE2", features=("AVX512",))
        cfg = ISAConfig.resolve(simd="AVX2", features=("AVX512",))
        self.assertTrue(cfg.supports_feature("avx512f"))
        self.assertTrue(cfg.supports_feature("avx512vl"))


if __name__ == "__main__":
    unittest.main()
