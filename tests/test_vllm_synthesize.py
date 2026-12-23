import io
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

BOS = "<bos>"


@pytest.fixture
def vllm_synthesize(monkeypatch):
    # vLLM needs a GPU build, so only its interface is stubbed.
    stub = ModuleType("vllm")
    stub.LLM = stub.SamplingParams = object
    monkeypatch.setitem(sys.modules, "vllm", stub)
    monkeypatch.delitem(sys.modules, "vllm_synthesize", raising=False)
    import vllm_synthesize
    return vllm_synthesize


@pytest.fixture
def tokenizer():
    """Like Llama 3: both the chat template and plain tokenization add a BOS token."""
    backend = Tokenizer(models.WordLevel({BOS: 0, "<unk>": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(single=f"{BOS} $A", special_tokens=[(BOS, 0)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, bos_token=BOS, unk_token="<unk>")
    tokenizer.chat_template = "{{ bos_token }}{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
    return tokenizer


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, sampling_params):
        self.calls.append(prompts)
        start = sum(len(call) for call in self.calls[:-1])
        return [SimpleNamespace(outputs=[SimpleNamespace(text=f"t{start + i}", finish_reason="stop")]) for i in range(len(prompts))]


def test_generates_in_chunks_with_a_single_bos_token(vllm_synthesize, tokenizer):
    items = [{"prompt": vllm_synthesize.request_input_format(f"hi {i}", tokenizer), "input persona": str(i)} for i in range(5)]
    assert tokenizer(items[0]["prompt"])["input_ids"].count(0) == 2  # what passing plain text would do

    llm, out = FakeLLM(), io.StringIO()
    vllm_synthesize.synthesize(llm, tokenizer, None, items, out, chunk_size=2)

    assert [len(call) for call in llm.calls] == [2, 2, 1]
    assert all(prompt["prompt_token_ids"].count(0) == 1 for call in llm.calls for prompt in call)
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [(r["input persona"], r["synthesized text"]) for r in records] == [(str(i), f"t{i}") for i in range(5)]
    assert list(records[0]) == ["prompt", "input persona", "finish_reason", "synthesized text"]


@pytest.fixture
def run_main(vllm_synthesize, tokenizer, monkeypatch, tmp_path):
    def run_main(load_model, personas, *flags):
        monkeypatch.setattr(vllm_synthesize, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: tokenizer))
        monkeypatch.setattr(vllm_synthesize, "LLM", lambda **options: load_model())
        monkeypatch.setattr(vllm_synthesize, "SamplingParams", lambda **options: None)
        monkeypatch.setattr(vllm_synthesize, "load_personas", lambda size: personas)
        args = vllm_synthesize.build_parser().parse_args(["--template", "math", "--output_path", str(tmp_path / "out.jsonl"), *flags])
        args.model_path, args.tensor_parallel_size = "m", 1
        vllm_synthesize.main(args)
        return [json.loads(line)["input persona"] for line in (tmp_path / "out.jsonl").read_text().splitlines()]

    return run_main


def fail_to_load():
    raise RuntimeError("out of memory")


def test_resume_across_a_date_change_in_the_chat_template(run_main, tokenizer):
    # Llama 3.2 puts the current date in the prompt, and Llama 3 trims the message.
    llm = FakeLLM()
    template = tokenizer.chat_template.replace("m.content", "m.content | trim")
    tokenizer.chat_template = "Monday " + template
    run_main(lambda: llm, ["a", "b"])
    tokenizer.chat_template = "Tuesday " + template
    assert run_main(lambda: llm, ["a", "b", "c"], "--resume") == ["a", "b", "c"]
    assert [len(call) for call in llm.calls] == [2, 1]
    run_main(fail_to_load, ["a", "b", "c"], "--resume")  # nothing left, so the model is not loaded


def test_overwrite_keeps_the_old_results_until_the_model_is_loaded(run_main, tmp_path):
    run_main(FakeLLM, ["a", "b"])
    old = (tmp_path / "out.jsonl").read_text()
    with pytest.raises(RuntimeError):
        run_main(fail_to_load, ["c"], "--overwrite")
    assert (tmp_path / "out.jsonl").read_text() == old
    assert run_main(FakeLLM, ["c"], "--overwrite") == ["c"]


def test_existing_results_are_reported_before_the_model_is_loaded(run_main):
    run_main(FakeLLM, ["a"])
    with pytest.raises(SystemExit, match="--resume"):
        run_main(fail_to_load, ["a"])
