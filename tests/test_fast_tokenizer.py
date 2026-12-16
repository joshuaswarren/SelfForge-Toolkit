"""Loader robustness tests for the C fast tokenizer (.ftok)."""
import glob
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _build_ftok(workdir):
    if os.path.exists("/tmp/ftok"):
        return "/tmp/ftok"
    bin_path = os.path.join(workdir, "ftok")
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-O2", "-std=c11", "-pthread", "-o", bin_path,
                    os.path.join(ROOT, "tokenizer", "ftok_cli.c"),
                    os.path.join(ROOT, "tokenizer", "fast_tokenizer.c")],
                   check=True)
    return bin_path


def _export_ftok(tok_json, out):
    subprocess.run([sys.executable,
                    os.path.join(ROOT, "tokenizer", "export_tokenizer.py"),
                    tok_json, out], check=True)
    return out


def _qwen_tokenizer_json():
    hub = os.path.expanduser("~/.cache/huggingface/hub")
    hits = glob.glob(os.path.join(
        hub, "models--mlx-community--Qwen3.5-2B-4bit", "snapshots", "*",
        "tokenizer.json"))
    return hits[0] if hits else None


class TestFtokLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workdir = tempfile.mkdtemp(prefix="ftok-loader-")
        cls.ftok = _build_ftok(cls.workdir)
        tok_json = _qwen_tokenizer_json()
        if tok_json is None:
            raise unittest.SkipTest("qwen35 tokenizer.json not in HF cache")
        cls.model = _export_ftok(
            tok_json, os.path.join(cls.workdir, "qwen35.ftok"))

    def _encode(self, model_path, text="á"):
        return subprocess.run([self.ftok, "encode", model_path],
                              input=text.encode(), capture_output=True,
                              timeout=30)

    def test_clean_model_loads(self):
        r = self._encode(self.model)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_ccc_above_255_is_rejected_not_crash(self):
        """A corrupt .ftok ccc value must fail the load, never reach the
        256-bucket counting sort (w71: ccc 4096 -> SIGSEGV on -O2)."""
        data = bytearray(open(self.model, "rb").read())
        # NFC ccc table entry for U+0300: (cp=0x300, ccc=230) as u32 LE.
        pat = struct.pack("<II", 0x300, 230)
        offs = [i for i in range(len(data))
                if bytes(data[i:i + 8]) == pat]
        self.assertTrue(offs, "U+0300 ccc entry not found in .ftok")
        off = offs[0] + 4
        data[off:off + 4] = struct.pack("<I", 4096)
        bad = os.path.join(self.workdir, "bad-ccc.ftok")
        open(bad, "wb").write(data)
        r = self._encode(bad, "a" + "́" * 100)
        self.assertNotEqual(r.returncode, -11, "SIGSEGV on corrupt ccc")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b"load failed", r.stderr)


if __name__ == "__main__":
    unittest.main()
