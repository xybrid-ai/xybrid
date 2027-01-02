"""Unit tests for the Windows PE audit logic (no real DLL required)."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit_windows_dll import audit, check_bolt_crt, extract_csharp_entry_points, is_system_import


SYSTEM_IMPORTS = ["KERNEL32.dll", "ntdll.dll", "ws2_32.dll", "bcrypt.dll"]
BOLT_EXPORTS = ["boltffi_version", "boltffi_free_buf", "boltffi_configure_runtime"]


class AuditWindowsDllTests(unittest.TestCase):
    def test_unity_keeps_the_msvc_runtime_imports_even_with_speech(self):
        dll = Path("xybrid_bolt.dll")
        # v0.25.1 baseline. The original speech DLL kept all three providers
        # but lost these imports to the static engine.
        imports = {
            "vcruntime140.dll": {"memcmp", "memcpy", "memmove", "memset"},
            "api-ms-win-crt-string-l1-1-0.dll": {"strlen"},
            "api-ms-win-crt-math-l1-1-0.dll": set(
                "ceil ceilf cos exp floor floorf fmaf fmod log log10 round roundf sin sqrt trunc truncf".split()),
        }
        with patch("audit_windows_dll.read_pe", return_value=(imports, BOLT_EXPORTS)):
            check_bolt_crt(dll)
            for provider, names in list(imports.items()):
                for missing in names:
                    with self.subTest(missing=missing):
                        imports[provider] = names - {missing}
                        imports["other.dll"] = {missing}
                        with self.assertRaisesRegex(ValueError, rf"missing Windows CRT imports: {missing}$"):
                            check_bolt_crt(dll)
                imports[provider] = names

    def test_clean_system_only_imports_pass(self):
        result = audit(
            SYSTEM_IMPORTS + ["api-ms-win-core-synch-l1-2-0.dll"],
            BOLT_EXPORTS,
            required_exports=["boltffi_version", "boltffi_free_buf"],
        )
        self.assertTrue(result.ok)
        self.assertTrue(any("Windows-system-only" in line for line in result.lines))

    def test_speech_api_stays_private(self):
        for name in ("zzz_embed_open", "__xybrid_zzz_private_1"):
            exports = BOLT_EXPORTS + [name]
            result = audit(SYSTEM_IMPORTS, exports, required_exports=BOLT_EXPORTS)
            self.assertFalse(result.ok)
            self.assertTrue(any("speech engine API" in line for line in result.lines))
            with patch("audit_windows_dll.read_pe", return_value=({}, exports)):
                with self.assertRaisesRegex(ValueError, "engine API") as error:
                    check_bolt_crt(Path("xybrid_bolt.dll"))
                self.assertNotIn(name, str(error.exception))

    def test_forbidden_runtime_carrier_fails(self):
        result = audit(
            SYSTEM_IMPORTS + ["libc++.dll"],
            BOLT_EXPORTS,
            required_exports=["boltffi_version"],
        )
        self.assertFalse(result.ok)
        self.assertTrue(
            any("runtime-carrier" in line and "libc++.dll" in line for line in result.lines)
        )

    def test_mingw_pthread_and_gcc_flagged(self):
        for carrier in ("libwinpthread-1.dll", "libgcc_s_seh-1.dll", "libstdc++-6.dll"):
            result = audit(
                SYSTEM_IMPORTS + [carrier],
                BOLT_EXPORTS,
                required_exports=[],
            )
            self.assertFalse(result.ok, carrier)
            self.assertTrue(
                any("runtime-carrier" in line for line in result.lines), carrier
            )

    def test_msvc_redist_flagged(self):
        # msvcrt.dll is system; msvcp140/vcruntime140 are redistributables.
        result = audit(
            ["msvcrt.dll", "vcruntime140.dll"],
            BOLT_EXPORTS,
            required_exports=[],
        )
        self.assertFalse(result.ok)
        self.assertTrue(any("vcruntime140.dll" in line for line in result.lines))

    def test_unexpected_non_system_import_fails(self):
        result = audit(
            SYSTEM_IMPORTS + ["random_third_party.dll"],
            BOLT_EXPORTS,
            required_exports=[],
        )
        self.assertFalse(result.ok)
        self.assertTrue(
            any(
                "non-system" in line and "random_third_party.dll" in line
                for line in result.lines
            )
        )

    def test_missing_required_export_fails(self):
        result = audit(
            SYSTEM_IMPORTS,
            ["boltffi_version"],
            required_exports=["boltffi_version", "boltffi_run"],
        )
        self.assertFalse(result.ok)
        self.assertTrue(any("boltffi_run" in line for line in result.lines))

    def test_extra_allowed_import_permitted(self):
        result = audit(
            SYSTEM_IMPORTS + ["onnxruntime.dll"],
            BOLT_EXPORTS,
            required_exports=[],
            extra_allowed=frozenset({"onnxruntime.dll"}),
        )
        self.assertTrue(result.ok)

    def test_is_system_import_prefixes_and_case(self):
        allowed = frozenset()
        self.assertTrue(is_system_import("API-MS-Win-Core-Heap-L1-1-0.dll", extra_allowed=allowed))
        self.assertTrue(is_system_import("ext-ms-win-foo.dll", extra_allowed=allowed))
        self.assertTrue(is_system_import("KeRnEl32.DLL", extra_allowed=allowed))
        self.assertFalse(is_system_import("libunwind.dll", extra_allowed=allowed))

    def test_extracts_real_csharp_dllimport_entry_points_only(self):
        source = """
            [DllImport(LibName, EntryPoint = "boltffi_version")]
            private static extern FfiBuf Version();
            // [DllImport(LibName, EntryPoint = "commented_out")]
            [DllImport(NativeMethods.LibName, EntryPoint="boltffi_model_run")]
            private static extern FfiBuf Run();
            [DllImport(LibName, EntryPoint = "boltffi_version")]
            private static extern FfiBuf VersionAgain();
        """
        self.assertEqual(
            extract_csharp_entry_points(source),
            ["boltffi_version", "boltffi_model_run"],
        )


if __name__ == "__main__":
    unittest.main()
