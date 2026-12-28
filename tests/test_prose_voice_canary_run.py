"""The prose-voice canary runner: known-bad samples fail, each on its own check, and a report always names the
checkpoint whose weights were served."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prose_voice_canary_run as canary  # noqa: E402

PROMPT = {"id": "t", "mode": "email", "min_words": 5, "max_words": 60, "required": [["thursday"]],
          "prompt": "Tell Dana the fix ships Thursday, not Tuesday. 12 tests ran."}
GOOD = "Hi Dana,\n\nThe fix ships Thursday. One of the 12 tests failed, so we are running it again.\n\n-Josh"
COMMIT = "a" * 40


def test_the_canary_has_20_valid_prompts():
    prompts = canary.load_prompts(canary.PROMPTS)
    assert len(prompts) == 20
    assert {p["mode"] for p in prompts} == set(canary.MODES)
    for p in prompts:  # a prompt that broke the contract would ask the model to fail
        assert not canary.DASH_RE.search(p["prompt"]) and not canary.BANNED_RE.search(p["prompt"])


def test_a_clean_sample_passes():
    assert canary.grade(PROMPT, GOOD, "stop")["failures"] == {}


@pytest.mark.parametrize("check, text", [
    ("dash", GOOD.replace("Thursday.", "Thursday \u2014 sorry.")),
    ("dash", GOOD.replace("Thursday.", "Wednesday\u2013Thursday.")),
    ("emoji", GOOD.replace("Thursday.", "Thursday. \U0001F680")),
    ("banned_words", GOOD.replace("we are running", "we are leveraging")),
    ("banned_words", GOOD.replace("we are running it", "it\u2019s not just about running it")),
    ("title_case_heading", "# The Fix Ships Later Than Planned\n\n" + GOOD),
    ("bold_label_list", GOOD.replace("-Josh", "- **Next step:** we test it.\n\n-Josh")),
    ("bold_label_list", GOOD.replace("-Josh", "1. **Next step**: we test it.\n\n-Josh")),
    ("sentence_length", "The fix ships Thursday " + "and we run it again " * 9 + "today.\n\n-Josh"),
    ("invented_figures", GOOD.replace("again", "again for 90 minutes")),
    ("required_facts", GOOD.replace("Thursday", "later")),
    ("length", "Thursday it is.\n\n-Josh"),
    ("sign_off", GOOD.replace("-Josh", "Best regards,\nJosh")),
    ("sign_off", GOOD.replace("-Josh", "Josh")),
    ("sign_off", GOOD.replace("-Josh", "-josh")),
])
def test_each_bad_sample_fails_only_its_own_check(check, text):
    assert list(canary.grade(PROMPT, text, "stop")["failures"]) == [check]


def test_a_cut_off_sample_fails():
    assert canary.grade(PROMPT, GOOD, "length")["failures"] == {"finished": "length"}


def test_an_empty_sample_fails():
    assert not canary.grade(PROMPT, "", "stop")["passed"]


@pytest.mark.parametrize("text", [
    GOOD.replace("-Josh", "Thanks!"),
    GOOD.replace("\n\n-Josh", " Does Thursday work?"),
    "## What happens with the fix on Thursday\n\n" + GOOD,
    GOOD.replace("-Josh", "1. We test it.\n2. We ship it.\n\n-Josh"),
])
def test_allowed_forms_pass(text):
    assert canary.grade(PROMPT, text, "stop")["failures"] == {}


def test_the_gen81_receipt_matches_its_stored_samples():
    receipt = ROOT / "data" / "receipts" / "prose_voice_canary_gen8.1"
    report = json.loads((receipt / "report.json").read_text(encoding="utf-8"))
    rows = canary.eval_signal.read_jsonl(receipt / "results.jsonl")
    prompts = canary.load_prompts(canary.PROMPTS)
    assert canary.sha256(canary.PROMPTS) == report["metadata"]["prompts_sha256"]
    assert [r["id"] for r in rows] == [p["id"] for p in prompts]
    for prompt, row in zip(prompts, rows, strict=True):
        regraded = canary.grade(prompt, row["text"], row["finish_reason"])
        assert (regraded["passed"], regraded["failures"]) == (row["passed"], row["failures"]), row["id"]
    assert canary.build_report(rows, report["metadata"]) == report
    assert report["metadata"]["checkpoint"]["commit"] == "9eb9c32426bda6dd1ac9534d368f7e18b93a7149"


@pytest.fixture
def server():
    """A stand-in for llama-server that answers GOOD, and fails the request for prompt "boom"."""
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, status=200):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply({"model_path": "/models/model.gguf", "build_info": "b1-test"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["temperature"] == 0 and body["messages"][0]["content"] == canary.CONTRACT
            if "boom" in body["messages"][1]["content"]:
                self.reply({}, 500)
            else:
                self.reply({"choices": [{"message": {"content": GOOD}, "finish_reason": "stop"}]})

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def run_main(tmp_path, server, prompts, weights_name="model.gguf", digest=None):
    weights = tmp_path / weights_name
    weights.write_bytes(b"weights")
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in prompts), encoding="utf-8")
    return canary.main([
        "--endpoint", server, "--model", "m", "--checkpoint-name", "Test", "--checkpoint-repo", "o/r",
        "--checkpoint-commit", COMMIT, "--weights", str(weights),
        "--weights-sha256", digest or hashlib.sha256(b"weights").hexdigest(),
        "--prompts", str(path), "--toolkit-commit", "b" * 40, "--out-dir", str(tmp_path / "out")])


def test_the_report_names_the_checkpoint_and_every_prompt(tmp_path, server):
    boom = {**PROMPT, "id": "boom", "prompt": "boom"}
    assert run_main(tmp_path, server, [PROMPT, boom]) == 1
    report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert report["metadata"]["checkpoint"]["commit"] == COMMIT
    assert [(p["id"], p["passed"]) for p in report["prompts"]] == [("t", True), ("boom", None)]
    assert report["retention_score"] == 0.5
    assert report["summary"]["ungraded"] == 1


def test_a_clean_run_exits_0_and_is_never_overwritten(tmp_path, server):
    assert run_main(tmp_path, server, [PROMPT]) == 0
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, server, [PROMPT])
    assert e.value.code == 2


@pytest.mark.parametrize("kwargs", [{"digest": "0" * 64}, {"weights_name": "other.gguf"}])
def test_wrong_weights_are_refused_before_any_sample(tmp_path, server, kwargs):
    with pytest.raises(SystemExit) as e:
        run_main(tmp_path, server, [PROMPT], **kwargs)
    assert e.value.code == 2
    assert not (tmp_path / "out").exists()
