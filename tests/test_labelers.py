import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from weaklabel_audit import core, labelers
from test_core import FINDINGS


class Handler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append((self.headers.get("Authorization"), body))
        user = body["messages"][1]["content"]
        if "report text 1\n" in user:                       # one report gets a broken reply
            content = "sorry, no JSON"
        else:
            content = "```json\n" + json.dumps({"a": {"status": "Present", "evidence": "x"},
                                                 "b": "uncertain"}) + "\n```"
        out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def endpoint():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Handler.seen.clear()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def project(tmp_path):
    p = tmp_path / "reports.csv"
    p.write_text("report_id,text\n" + "".join(f"R{i},report text {i}\n" for i in range(4)))
    d = str(tmp_path / "proj")
    core.init_project(d, str(p), FINDINGS, domain="test reports")
    return d


def test_label_reports_local_endpoint(tmp_path, endpoint):
    d = project(tmp_path)
    out = labelers.label_reports(d, "m1", "some-model", endpoint, workers=2)
    assert out["labelled_now"] == 3 and out["failed_now"] == 1
    assert out["failure_reasons"] == {"unparsed reply": 1}
    auth, body = Handler.seen[0]
    assert auth is None                                     # no key needed or sent locally
    assert body["model"] == "some-model" and "test reports" in body["messages"][0]["content"]
    assert "finding a" in body["messages"][1]["content"]
    got = core._labeler_states(d, core.load_project(d), "m1")
    assert got["R0"] == {"a": "present", "b": "uncertain"} and "R1" not in got
    again = labelers.label_reports(d, "m1", "some-model", endpoint)      # resumes: only R1 retried
    assert again["already_done"] == 3 and again["failed_now"] == 1
    assert core.load_project(d)["labelers"] == ["m1"]


def test_remote_endpoint_needs_explicit_permission(tmp_path, monkeypatch):
    d = project(tmp_path)
    with pytest.raises(PermissionError):
        labelers.label_reports(d, "m1", "x", "https://api.example.com/v1")
    monkeypatch.delenv("SOME_KEY", raising=False)
    with pytest.raises(RuntimeError):                       # allowed, but no key: still nothing sent
        labelers.label_reports(d, "m1", "x", "https://api.example.com/v1", "SOME_KEY", allow_remote=True)


def test_server_exposes_the_workflow():
    import asyncio
    from weaklabel_audit.server import mcp
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert names == {"init_project", "label_reports", "add_labels", "vote_and_tier", "review_queue",
                     "apply_review", "audit_sample", "estimate_residual", "evaluate_model", "status"}
