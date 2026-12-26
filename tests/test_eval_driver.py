"""eval_openai.py against a fake endpoint: resume after a kill, protocol check, one pool across sets."""
import json, os, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@pytest.fixture
def server():
    state = {"n": 0, "delay": 0.0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            state["n"] += 1
            time.sleep(state["delay"])
            body = json.dumps({"choices": [{"message": {"content": "<moves>R</moves>"}, "finish_reason": "stop"}],
                               "usage": {"completion_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{s.server_port}/v1"
    yield state
    s.shutdown()


def cmd(server, out, *extra):
    return [sys.executable, "-u", os.path.join(ROOT, "scripts", "eval_openai.py"), "--base-url", server["url"], "--model", "m",
            "--sets", "d1,d2", "--limit", "5", "--samples", "2", "--concurrency", "2", "--out", str(out / "res"), *extra]


def rows(p):
    return [json.loads(l) for l in open(p)]


def test_full_run_order_and_cleanup(server, tmp_path):
    subprocess.run(cmd(server, tmp_path), check=True, timeout=60)
    assert os.listdir(tmp_path) == ["res"]
    assert sorted(os.listdir(tmp_path / "res")) == ["m_d1.jsonl", "m_d2.jsonl"]
    r = rows(tmp_path / "res" / "m_d1.jsonl")
    assert [(x["idx"], x["sample"]) for x in r] == [(i, s) for i in range(5) for s in range(2)]
    assert server["n"] == 20


def test_resume_after_kill(server, tmp_path):
    server["delay"] = 0.3
    p = subprocess.Popen(cmd(server, tmp_path))
    part = tmp_path / "res.partial" / "m_d1.jsonl"
    for _ in range(200):
        if part.exists() and len(part.read_text().splitlines()) >= 4:
            break
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert not (tmp_path / "res").exists()  # run scripts skip an eval whose --out exists
    saved = len(part.read_text().splitlines()) - 1
    assert 3 <= saved < 10
    with open(part, "a") as f:
        f.write('{"idx": 4, "sam')  # died mid-write
    server["delay"], server["n"] = 0.0, 0
    subprocess.run(cmd(server, tmp_path), check=True, timeout=60)
    assert server["n"] == 20 - saved
    assert len(rows(tmp_path / "res" / "m_d1.jsonl")) == len(rows(tmp_path / "res" / "m_d2.jsonl")) == 10


def test_refuses_other_protocol(server, tmp_path):
    subprocess.run(cmd(server, tmp_path), check=True, timeout=60)
    proto = {"model": "m", "prompt": "modulo", "temperature": 0.1}
    (tmp_path / "res.partial").mkdir()
    (tmp_path / "res.partial" / "m_d1.jsonl").write_text(json.dumps(proto) + "\n")
    r = subprocess.run(cmd(server, tmp_path), capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "other settings" in r.stderr
