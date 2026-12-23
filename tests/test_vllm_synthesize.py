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


def test_llama_end_of_turn_token_stops_generation(vllm_synthesize, tokenizer, monkeypatch):
    monkeypatch.setattr(vllm_synthesize, "SamplingParams", SimpleNamespace)
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids is None
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|eot_id|>"]})
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids == [tokenizer.convert_tokens_to_ids("<|eot_id|>")]


def test_main_resumes_and_loads_the_model_only_when_needed(vllm_synthesize, tokenizer, monkeypatch, tmp_path):
    loaded = []

    def load_llm(**options):
        loaded.append(options)
        return FakeLLM()

    monkeypatch.setattr(vllm_synthesize, "LLM", load_llm)
    monkeypatch.setattr(vllm_synthesize, "SamplingParams", SimpleNamespace)
    monkeypatch.setattr(vllm_synthesize, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: tokenizer))
    monkeypatch.setattr(vllm_synthesize, "load_personas", lambda size: ["a", "b", "c"][:size])
    path = tmp_path / "out.jsonl"

    def run(sample_size):
        vllm_synthesize.main(SimpleNamespace(
            template="math", sample_size=sample_size, output_path=path, resume=True, overwrite=False,
            model_path="m", tensor_parallel_size=2))
        return [json.loads(line)["input persona"] for line in path.read_text().splitlines()]

    assert run(1) == ["a"]
    assert run(3) == ["a", "b", "c"]
    assert run(3) == ["a", "b", "c"]
    assert loaded == [{"model": "m", "tensor_parallel_size": 2}] * 2
