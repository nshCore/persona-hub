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
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def client(self, max_retries=0):
        return openai.OpenAI(api_key="test", base_url=f"http://127.0.0.1:{self.server.server_port}", max_retries=max_retries)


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


def run(api, prompts, num_workers=4, **client_options):
    out = io.StringIO()
    items = [{"user_prompt": prompt, "input persona": prompt} for prompt in prompts]
    try:
        return openai_synthesize.synthesize(api.client(**client_options), "m", items, out, num_workers), out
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
        "no choices": (200, {**completion(""), "choices": []}),
        "no message": (200, {**completion(""), "choices": [{"index": 0, "finish_reason": "stop", "message": None}]}),
        "not an object": (200, []),
        "cut off": (200, b'{"id": "x", "cho'),
    }
    api.reply = lambda prompt: replies.get(prompt, (200, completion("ok")))
    skipped, out = run(api, ["a", *replies, "b"])
    assert (skipped, texts(out)) == (6, ["ok", "ok"])


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (400, "unsupported_value"), (429, "insufficient_quota")])
def test_fatal_errors_stop_the_run_but_keep_finished_results(api, status, code):
    api.reply = lambda prompt: (status, error(code)) if prompt == "p5" else (200, completion("ok"))
    failure, out = run(api, [f"p{i}" for i in range(500)], max_retries=0)
    assert isinstance(failure, openai.APIStatusError) and failure.status_code == status
    prompts = [json.loads(line)["user_prompt"] for line in out.getvalue().splitlines()]
    assert "p5" not in prompts
    assert len(prompts) == len(api.prompts) - 1  # every paid result is saved
    assert len(api.prompts) < 15


def test_main_resumes_after_a_failure(api, monkeypatch, tmp_path):
    monkeypatch.setattr(openai_synthesize, "OpenAI", lambda **options: api.client(max_retries=0))
    monkeypatch.setattr(openai_synthesize, "load_personas", lambda size: [f"persona {i}" for i in range(40)])
    monkeypatch.setattr(openai_synthesize, "stop_on_signal", threading.Event)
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


@pytest.fixture
def start(api, tmp_path):
    """Start the script in a real process and wait until it has sent 10 requests."""
    processes = []

    def start(stderr, delay=0.2):
        api.reply = lambda prompt: time.sleep(delay) or (200, completion("ok"))
        script = (
            "import openai_synthesize as s, sys\n"
            "s.load_personas = lambda size: [f'persona {i}' for i in range(1000)]\n"
            "args = s.build_parser().parse_args(['--template', 'math', '--output_path', sys.argv[1]])\n"
            "args.model, args.num_workers = 'm', 10\n"
            "s.main(args)\n"
        )
        env = {**os.environ, "PYTHONPATH": "code", "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": f"http://127.0.0.1:{api.server.server_port}"}
        process = subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "out.jsonl")], cwd=ROOT, env=env, stderr=stderr, text=True)
        processes.append(process)
        while len(api.prompts) < 10 and process.poll() is None:
            time.sleep(0.01)
        return process

    yield start
    for process in processes:
        process.kill()
        process.wait()


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupting_saves_the_requests_in_progress(api, start, tmp_path, signum):
    process = start(subprocess.PIPE)
    process.send_signal(signum)
    _, stderr = process.communicate(timeout=20)
    assert process.returncode == 1 and "--resume" in stderr
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == len(api.prompts) < 40


def test_interrupting_saves_the_requests_in_progress_when_stderr_is_gone(api, start, tmp_path):
    # Ctrl-C in `... 2>&1 | tee log` also stops tee.
    read_end, write_end = os.pipe()
    process = start(write_end)
    os.close(write_end)
    os.close(read_end)
    process.send_signal(signal.SIGINT)
    assert process.wait(timeout=20) != 0
    assert len((tmp_path / "out.jsonl").read_text().splitlines()) == len(api.prompts) < 40


def test_a_second_interrupt_quits_immediately(start):
    process = start(subprocess.PIPE, delay=30)
    process.send_signal(signal.SIGINT)
    while "Interrupt again" not in process.stderr.readline():
        pass
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=5) == -signal.SIGTERM


def test_interrupting_ends_the_wait_between_retries(api, start):
    process = start(subprocess.PIPE)
    api.reply = lambda prompt: (503, error("overloaded"))
    while len(api.prompts) < 50 and process.poll() is None:
        time.sleep(0.01)
    process.send_signal(signal.SIGTERM)  # by now, the waits are 3 seconds or longer
    begin = time.monotonic()
    _, stderr = process.communicate(timeout=20)
    assert time.monotonic() - begin < 2
    assert process.returncode == 1 and "--resume" in stderr


def test_a_run_without_any_text_is_stopped(api):
    api.reply = lambda prompt: (200, completion(None))
    items = ({"user_prompt": f"p{i}"} for i in range(1000))
    with pytest.raises(RuntimeError, match="in a row had no text"):
        openai_synthesize.synthesize(api.client(), "m", items, io.StringIO(), 4)
    assert len(api.prompts) < openai_synthesize.MAX_EMPTY_IN_A_ROW + 10


def test_many_declined_prompts_in_a_row_do_not_stop_the_run(api):
    # --resume starts with all the prompts that were declined before the interruption.
    declined = [f"declined {i}" for i in range(2 * openai_synthesize.MAX_EMPTY_IN_A_ROW)]
    api.reply = lambda prompt: (400, error("content_filter")) if prompt in declined else (200, completion("ok"))
    skipped, out = run(api, [*declined, "a"])
    assert (skipped, texts(out)) == (len(declined), ["ok"])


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


def test_overwrite_discards_the_old_results(api, monkeypatch, tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text("old\n")
    monkeypatch.setattr(openai_synthesize, "OpenAI", lambda **options: api.client())
    monkeypatch.setattr(openai_synthesize, "load_personas", lambda size: ["a"])
    monkeypatch.setattr(openai_synthesize, "stop_on_signal", threading.Event)
    args = openai_synthesize.build_parser().parse_args(["--template", "math", "--output_path", str(path), "--overwrite"])
    args.model, args.num_workers = "m", 2
    api.reply = lambda prompt: (200, completion("new"))
    openai_synthesize.main(args)
    assert [json.loads(line)["synthesized text"] for line in path.read_text().splitlines()] == ["new"]
