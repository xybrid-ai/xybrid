import importlib.util
import io
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "verify_android_r8", ROOT / "tools/scripts/verify_android_r8.py"
)
r8 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = r8  # dataclasses resolve annotations through it
spec.loader.exec_module(r8)

# The shapes boltffi generates (bindings/kotlin/bazel/jni/jni_glue.c).
GLUE = r'''
static bool boltffi_jni_lookup_global_class_with_diagnostic(JNIEnv *env, const char *lookup_class_name, const char *diagnostic_class_name, jclass *out_class) {
    jclass local_class = (*env)->FindClass(env, lookup_class_name);
    return true;
}

static bool boltffi_jni_lookup_static_method_with_diagnostic(JNIEnv *env, jclass cls, const char *diagnostic_class_name, const char *lookup_method_name, const char *diagnostic_method_name, const char *lookup_signature, const char *diagnostic_signature, jmethodID *out_method) {
    *out_method = (*env)->GetStaticMethodID(env, cls, lookup_method_name, lookup_signature);
    return true;
}

static bool boltffi_jni_continuation_load(JNIEnv *env) {
    return boltffi_jni_lookup_static_method_with_diagnostic(env, boltffi_jni_native_class, "ai/xybrid/Native", "boltffiFutureContinuationCallback", "boltffiFutureContinuationCallback", "(JB)V", "(JB)V", &boltffi_jni_continuation_method);
}

static void boltffi_jni_throw_runtime(JNIEnv *env, const char *message) {
    jclass exception_class = (*env)->FindClass(env, "java/lang/RuntimeException");
}

static void boltffi_jni_throw_error_buffer(JNIEnv *env, FfiBuf_u8 buffer) {
    jclass exception_class = (*env)->FindClass(env, "ai/xybrid/BoltFfiErrorBufferException");
    jmethodID constructor = (*env)->GetMethodID(env, exception_class, "<init>", "([B)V");
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    if (!boltffi_jni_lookup_global_class_with_diagnostic(env, "ai/xybrid/Native", "ai/xybrid/Native", &boltffi_jni_native_class)) {
        return JNI_ERR;
    }
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL Java_ai_xybrid_Native_boltffi_1function_1version(JNIEnv *env, jclass cls) {
}

JNIEXPORT void JNICALL Java_ai_xybrid_Native_boltffi_1free_1buf(JNIEnv *env, jclass cls, jlong ptr) {
}
'''


def method(name, descriptor, access="0x0019 (PUBLIC STATIC FINAL)"):
    return (f"    #0              : (in L;)\n"
            f"      name          : '{name}'\n"
            f"      type          : '{descriptor}'\n"
            f"      access        : {access}\n"
            f"      code          -\n")


def dex_class(name, *members):
    return (f"Class #0            -\n"
            f"  Class descriptor  : 'L{name};'\n"
            f"  Access flags      : 0x0011 (PUBLIC FINAL)\n"
            f"  Superclass        : 'Ljava/lang/Object;'\n"
            f"  Direct methods    -\n" + "".join(members))


NATIVE = "0x0109 (PUBLIC STATIC NATIVE)"


def kept_dump(**drop):
    native = [method("<clinit>", "()V", "0x10008 (STATIC CONSTRUCTOR)"),
              method("boltffiFutureContinuationCallback", "(JB)V"),
              method("boltffi_function_version", "()V", NATIVE),
              method("boltffi_free_buf", "(J)V", NATIVE)]
    native = [m for m in native if not any(name in m for name in drop.get("native", ()))]
    dump = dex_class("ai/xybrid/Native", *native)
    if not drop.get("exception"):
        dump += dex_class("ai/xybrid/BoltFfiErrorBufferException",
                          method("<init>", "([B)V", "0x10001 (PUBLIC CONSTRUCTOR)"))
    return dump


class JniReferencesTest(unittest.TestCase):
    def test_reads_every_name_the_glue_resolves(self):
        refs = r8.jni_references(GLUE)
        self.assertEqual({"ai/xybrid/Native", "ai/xybrid/BoltFfiErrorBufferException"}, refs.classes)
        self.assertEqual({("ai/xybrid/Native", "boltffiFutureContinuationCallback", "(JB)V"),
                          ("ai/xybrid/BoltFfiErrorBufferException", "<init>", "([B)V")}, refs.methods)
        self.assertEqual({"boltffi_function_version", "boltffi_free_buf"}, refs.natives)

    def test_the_committed_glue(self):
        refs = r8.jni_references((ROOT / "bindings/kotlin/bazel/jni/jni_glue.c").read_text())
        self.assertIn(("ai/xybrid/Native", "boltffiFutureContinuationCallback", "(JB)V"), refs.methods)
        self.assertIn("ai/xybrid/BoltFfiErrorBufferException", refs.classes)
        self.assertGreater(len(refs.natives), 100)

    def test_unknown_lookups_fail_closed(self):
        for extra in (
            '(*env)->GetFieldID(env, cls, "handle", "J");',
            '(*env)->GetStaticMethodID(env, cls, "callback", "()V");',
            '(*env)->FindClass(env, class_name);',
            '(*env)->RegisterNatives(env, cls, methods, count);',
            'boltffi_jni_lookup_instance_method_with_diagnostic(env, cls, "ai/xybrid/X", "m", "()V");',
            'boltffi_jni_lookup_instance_method_with_diagnostic(env, cls, name, sig);',
        ):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "unrecognized"):
                r8.jni_references(GLUE + "\nstatic void f(JNIEnv *env) {\n    " + extra + "\n}\n")

    def test_get_method_id_needs_one_application_class(self):
        body = ('static void f(JNIEnv *env) {\n'
                '    jclass a = (*env)->FindClass(env, "ai/xybrid/A");\n'
                '    jclass b = (*env)->FindClass(env, "ai/xybrid/B");\n'
                '    jmethodID m = (*env)->GetMethodID(env, a, "<init>", "()V");\n}\n')
        with self.assertRaisesRegex(ValueError, "2 candidate application classes"):
            r8.jni_references(GLUE + body)

    def test_no_entry_points_or_no_native_class_fail(self):
        with self.assertRaisesRegex(ValueError, "no entry points"):
            r8.jni_references("")
        with self.assertRaisesRegex(ValueError, "never resolves ai/xybrid/Native"):
            r8.jni_references("JNIEXPORT void JNICALL Java_ai_xybrid_Native_f(JNIEnv *env) {\n}\n")

    def test_unmangle(self):
        self.assertEqual("boltffi_free_buf", r8.jni_unmangle("boltffi_1free_1buf"))
        self.assertEqual("café", r8.jni_unmangle("caf_000e9"))
        with self.assertRaisesRegex(ValueError, "overloaded"):
            r8.jni_unmangle("run__J")


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.refs = r8.jni_references(GLUE)

    def test_everything_kept(self):
        self.assertEqual(6, r8.verify(self.refs, r8.parse_dexdump(kept_dump())))

    def test_stripped_continuation_callback(self):
        # What R8 did to every Expo 58 release build of @xybrid/react-native 0.20.0.
        dump = kept_dump(native=["boltffiFutureContinuationCallback"])
        with self.assertRaisesRegex(ValueError, r"ai\.xybrid\.Native\.boltffiFutureContinuationCallback\(JB\)V is missing"):
            r8.verify(self.refs, r8.parse_dexdump(dump))

    def test_wrong_descriptor_does_not_count(self):
        dump = kept_dump(native=["boltffiFutureContinuationCallback"]).replace(
            method("boltffi_free_buf", "(J)V", NATIVE),
            method("boltffi_free_buf", "(J)V", NATIVE) + method("boltffiFutureContinuationCallback", "(J)V"))
        with self.assertRaisesRegex(ValueError, "boltffiFutureContinuationCallback"):
            r8.verify(self.refs, r8.parse_dexdump(dump))

    def test_removed_exception_class(self):
        with self.assertRaisesRegex(ValueError, "class ai.xybrid.BoltFfiErrorBufferException is missing"):
            r8.verify(self.refs, r8.parse_dexdump(kept_dump(exception=True)))

    def test_missing_and_renamed_natives(self):
        dump = kept_dump(native=["boltffi_free_buf"])
        with self.assertRaisesRegex(ValueError, "1 native method"):
            r8.verify(self.refs, r8.parse_dexdump(dump))
        renamed = kept_dump().replace("'boltffi_free_buf'", "'a'")
        with self.assertRaisesRegex(ValueError, "no JNI export \\(renamed\\?\\): a"):
            r8.verify(self.refs, r8.parse_dexdump(renamed))

    def test_fields_are_not_methods(self):
        dump = dex_class("ai/xybrid/Native",
                         "    #0              : (in L;)\n"
                         "      name          : 'boltffiFutureContinuationCallback'\n"
                         "      type          : 'J'\n"
                         "      access        : 0x0009 (PUBLIC STATIC)\n")
        classes = r8.parse_dexdump(dump)
        self.assertEqual([], classes["ai/xybrid/Native"])


class MainTest(unittest.TestCase):
    def test_reads_every_dex_in_the_apk(self):
        with tempfile.TemporaryDirectory() as tmp:
            apk, glue = Path(tmp) / "app.apk", Path(tmp) / "jni_glue.c"
            glue.write_text(GLUE)
            with zipfile.ZipFile(apk, "w") as archive:
                archive.writestr("classes.dex", b"one")
                archive.writestr("classes2.dex", b"two")
                archive.writestr("res/raw/classes3.dex", b"not code")
            dumps = {b"one": dex_class("ai/xybrid/Native", *[
                method("boltffiFutureContinuationCallback", "(JB)V"),
                method("boltffi_function_version", "()V", NATIVE),
                method("boltffi_free_buf", "(J)V", NATIVE)]),
                     b"two": dex_class("ai/xybrid/BoltFfiErrorBufferException",
                                       method("<init>", "([B)V"))}
            seen = []

            def fake_run(argv, **_):
                data = Path(argv[1]).read_bytes()
                seen.append(data)
                return mock.Mock(stdout=dumps[data])

            out = io.StringIO()
            with mock.patch.object(r8.subprocess, "run", fake_run), redirect_stdout(out), \
                    mock.patch("sys.argv", ["verify_android_r8.py", "--dexdump", "dexdump",
                                            "--glue", str(glue), str(apk)]):
                self.assertEqual(0, r8.main())
            self.assertEqual([b"one", b"two"], seen)
            self.assertIn("all 6 JNI-resolved names survived", out.getvalue())

    def test_failure_names_the_rules_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            apk, glue = Path(tmp) / "app.apk", Path(tmp) / "jni_glue.c"
            glue.write_text(GLUE)
            with zipfile.ZipFile(apk, "w") as archive:
                archive.writestr("classes.dex", b"one")
            err = io.StringIO()
            with mock.patch.object(r8.subprocess, "run",
                                   return_value=mock.Mock(stdout=kept_dump(exception=True))), \
                    redirect_stderr(err), \
                    mock.patch("sys.argv", ["verify_android_r8.py", "--dexdump", "dexdump",
                                            "--glue", str(glue), str(apk)]):
                self.assertEqual(1, r8.main())
            self.assertIn("BoltFfiErrorBufferException is missing", err.getvalue())
            self.assertIn("bindings/kotlin/consumer-rules.pro", err.getvalue())


if __name__ == "__main__":
    unittest.main()
