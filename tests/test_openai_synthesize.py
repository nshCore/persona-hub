import io
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest

import openai_synthesize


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

    def client(self, max_retries=2):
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


def test_runs_concurrently_and_keeps_the_input_order(api):
    barrier = threading.Barrier(4, timeout=10)

    def reply(prompt):
        barrier.wait()  # only passes when 4 requests are in flight together
        time.sleep(0.05 if prompt == "p0" else 0)
        return 200, completion(prompt.upper())

    api.reply = reply
    skipped, out = run(api, [f"p{i}" for i in range(12)])
    assert skipped == 0
    assert texts(out) == [f"P{i}" for i in range(12)]
    assert json.loads(out.getvalue().splitlines()[0]) == {
        "user_prompt": "p0", "input persona": "p0", "finish_reason": "stop", "synthesized text": "P0"}


def test_transient_errors_are_retried(api):
    api.reply = lambda prompt: (200, completion("ok")) if len(api.prompts) > 1 else (500, error("server_error"))
    skipped, out = run(api, ["a"])
    assert (skipped, texts(out)) == (0, ["ok"])


def test_declined_prompts_are_skipped_and_counted(api):
    replies = {"bad": (400, error("invalid_prompt")), "empty": (200, completion(None))}
    api.reply = lambda prompt: replies.get(prompt, (200, completion("ok")))
    skipped, out = run(api, ["a", "bad", "empty", "b"])
    assert (skipped, texts(out)) == (2, ["ok", "ok"])


@pytest.mark.parametrize("status, code", [(401, "invalid_api_key"), (400, "unsupported_value"), (429, "insufficient_quota")])
def test_fatal_errors_stop_the_run_but_keep_finished_results(api, status, code):
    api.reply = lambda prompt: (status, error(code)) if prompt == "p5" else (200, completion("ok"))
    failure, out = run(api, [f"p{i}" for i in range(500)], max_retries=0)
    assert isinstance(failure, openai.APIStatusError) and failure.status_code == status
    prompts = [json.loads(line)["user_prompt"] for line in out.getvalue().splitlines()]
    assert prompts[:5] == ["p0", "p1", "p2", "p3", "p4"] and "p5" not in prompts
    assert len(prompts) == len(api.prompts) - 1  # every paid result is saved
    assert len(api.prompts) < 30


def test_ctrl_c_keeps_the_results_of_running_requests(api):
    main_thread = threading.main_thread().ident

    def reply(prompt):
        if prompt == "p20":
            signal.pthread_kill(main_thread, signal.SIGINT)
        time.sleep(0.1)
        return 200, completion("ok")

    api.reply = reply
    out = io.StringIO()
    items = [{"user_prompt": f"p{i}"} for i in range(500)]
    with pytest.raises(KeyboardInterrupt):
        openai_synthesize.synthesize(api.client(), "m", items, out, 4)
    saved = [json.loads(line)["user_prompt"] for line in out.getvalue().splitlines()]
    assert sorted(saved) == sorted(api.prompts)  # every paid result is saved, once
    assert len(saved) < 40


def test_main_resumes_after_a_failure(api, monkeypatch, tmp_path):
    monkeypatch.setattr(openai_synthesize, "OpenAI", lambda **options: api.client(max_retries=0))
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
