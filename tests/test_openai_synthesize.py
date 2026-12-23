import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import openai
import pytest

import openai_synthesize

ROOT = Path(__file__).resolve().parent.parent


class Api:
    """A local stand-in for the OpenAI API; `reply(prompt)` returns (status, body)."""

    def __init__(self):
        self.prompts = []
        self.reply = lambda prompt: (200, completion(prompt.upper()))
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = request["messages"][1]["content"]
                api.prompts.append(prompt)
                status, body = api.reply(prompt)
                payload = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def client(self):
        return openai.OpenAI(api_key="test", base_url=self.url, max_retries=0)


def completion(text):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}


def error(code):
    return {"error": {"message": code, "type": "error", "param": None, "code": code}}


@pytest.fixture
def api():
    api = Api()
    yield api
    api.server.shutdown()
    api.server.server_close()


def run(api, prompts, num_workers=4):
    out = io.StringIO()
    items = [{"user_prompt": prompt, "input persona": prompt} for prompt in prompts]
    try:
        return openai_synthesize.synthesize(api.client(), "m", items, out, num_workers), out
    except openai.APIError as failure:
        return failure, out


def texts(out):
    return [json.loads(line)["synthesized text"] for line in out.getvalue().splitlines()]


def test_runs_concurrently(api):
    barrier = threading.Barrier(4, timeout=10)

    def reply(prompt):
        barrier.wait()  # only passes when 4 requests are in flight together
        return 200, completion(prompt.upper())

    api.reply = reply
    skipped, out = run(api, [f"p{i}" for i in range(12)])
    assert skipped == 0
    assert sorted(texts(out)) == sorted(f"P{i}" for i in range(12))
    assert min(map(json.loads, out.getvalue().splitlines()), key=lambda r: r["user_prompt"]) == {
        "user_prompt": "p0", "input persona": "p0", "finish_reason": "stop", "synthesized text": "P0"}


def test_a_slow_request_does_not_hold_up_the_others(api):
    others_done = threading.Event()

    def reply(prompt):
        if prompt == "p0":
            assert others_done.wait(10)
        elif prompt == "p99":
            others_done.set()
        return 200, completion(prompt)

    api.reply = reply
    _, out = run(api, [f"p{i}" for i in range(100)])
    assert len(texts(out)) == 100 and texts(out).index("p0") >= 95


def test_transient_errors_are_retried(api):
    api.reply = lambda prompt: (200, completion("ok")) if len(api.prompts) > 1 else (500, error("server_error"))
    skipped, out = run(api, ["a"])
    assert (skipped, texts(out)) == (0, ["ok"])


def test_declined_prompts_are_skipped_and_counted(api):
    replies = {
        "bad": (400, error("invalid_prompt")),
        "empty": (200, completion(None)),
        "malformed": (200, {**completion(""), "choices": []}),
    }
    api.reply = lambda prompt: replies.get(prompt, (200, completion("ok")))
    skipped, out = run(api, ["a", "bad", "empty", "malformed", "b"])
    assert (skipped, texts(out)) == (3, ["ok", "ok"])


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (400, "unsupported_value"), (429, "insufficient_quota")])
def test_fatal_errors_stop_the_run_but_keep_finished_results(api, status, code):
    api.reply = lambda prompt: (status, error(code)) if prompt == "p5" else (200, completion("ok"))
    failure, out = run(api, [f"p{i}" for i in range(500)])
    assert isinstance(failure, openai.APIStatusError) and failure.status_code == status
    prompts = [json.loads(line)["user_prompt"] for line in out.getvalue().splitlines()]
    assert "p5" not in prompts
    assert len(prompts) == len(api.prompts) - 1  # every paid result is saved
    assert len(api.prompts) < 15


def test_main_resumes_after_a_failure(api, monkeypatch, tmp_path):
    monkeypatch.setattr(openai_synthesize, "OpenAI", lambda **options: api.client())
    monkeypatch.setattr(openai_synthesize, "load_personas", lambda size: [f"persona {i}" for i in range(40)])
    parser = openai_synthesize.build_parser()
    args = parser.parse_args(["--template", "math", "--output_path", str(tmp_path / "out.jsonl"), "--resume"])
    args.model, args.num_workers = "m", 2

    api.reply = lambda prompt: (401, error("invalid_api_key")) if "persona 20" in prompt else (200, completion("ok"))
    with pytest.raises(openai.AuthenticationError):
        openai_synthesize.main(args)
    api.reply = lambda prompt: (200, completion("ok"))
    openai_synthesize.main(args)

    records = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert sorted(r["input persona"] for r in records) == sorted(f"persona {i}" for i in range(40))
    assert len(api.prompts) == 41  # only the failed request was repeated


def test_a_run_without_any_text_is_stopped(api):
    api.reply = lambda prompt: (200, completion(None))
    items = ({"user_prompt": f"p{i}"} for i in range(1000))
    with pytest.raises(RuntimeError, match="in a row had no text"):
        openai_synthesize.synthesize(api.client(), "m", items, io.StringIO(), 4)
    assert len(api.prompts) < openai_synthesize.MAX_EMPTY_IN_A_ROW + 10


def test_a_failed_write_is_reported_and_later_results_are_still_written(api):
    class FullOnce(io.StringIO):
        failed = False

        def write(self, text):
            if not self.failed:
                self.failed = True
                raise OSError("disk full")
            return super().write(text)

    barrier = threading.Barrier(4, timeout=10)

    def reply(prompt):
        barrier.wait()
        return 200, completion("ok")

    api.reply, out = reply, FullOnce()
    with pytest.raises(OSError, match="disk full"):
        openai_synthesize.synthesize(api.client(), "m", [{"user_prompt": str(i)} for i in range(400)], out, 4)
    assert len(texts(out)) == len(api.prompts) - 1


def start_script(api, path, stderr=subprocess.PIPE):
    script = (
        "import openai_synthesize as s, sys\n"
        "s.load_personas = lambda size: [f'persona {i}' for i in range(1000)]\n"
        "args = s.build_parser().parse_args(['--template', 'math', '--output_path', sys.argv[1]])\n"
        "args.model, args.num_workers = 'm', 4\n"
        "s.main(args)\n"
    )
    env = {**os.environ, "PYTHONPATH": "code", "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": api.url}
    return subprocess.Popen(
        [sys.executable, "-c", script, str(path)], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=stderr, text=True)


def wait_for_requests(api, process, number):
    while len(api.prompts) < number and process.poll() is None:
        time.sleep(0.01)
    assert process.poll() is None


def slow_reply(prompt):
    time.sleep(0.2)
    return 200, completion("ok")


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupting_saves_the_requests_in_progress(api, tmp_path, signum):
    api.reply, path = slow_reply, tmp_path / "out.jsonl"
    process = start_script(api, path)
    wait_for_requests(api, process, 10)
    process.send_signal(signum)
    _, stderr = process.communicate(timeout=20)

    assert process.returncode == 1 and "--resume" in stderr
    assert len(path.read_text().splitlines()) == len(api.prompts) < 20


def test_interrupting_ends_the_wait_between_retries(api, tmp_path):
    api.reply = lambda prompt: (503, error("overloaded"))
    process = start_script(api, tmp_path / "out.jsonl")
    wait_for_requests(api, process, 16)  # by now, the waits are about 2 seconds or longer
    process.send_signal(signal.SIGTERM)
    start = time.monotonic()
    _, stderr = process.communicate(timeout=20)
    assert time.monotonic() - start < 1.5
    assert process.returncode == 1 and "--resume" in stderr


def test_a_closed_terminal_does_not_lose_results(api, tmp_path):
    api.reply, path = slow_reply, tmp_path / "out.jsonl"
    read_end, write_end = os.pipe()
    process = start_script(api, path, stderr=write_end)
    os.close(write_end)
    wait_for_requests(api, process, 5)
    os.close(read_end)
    wait_for_requests(api, process, 20)
    process.send_signal(signal.SIGTERM)
    process.wait(timeout=20)
    assert len(path.read_text().splitlines()) == len(api.prompts)
