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
    text = tokenizer.apply_chat_template(vllm_synthesize.build_messages("hi"), tokenize=False)
    assert tokenizer(text)["input_ids"].count(0) == 2  # what passing plain text would do

    llm, out = FakeLLM(), io.StringIO()
    vllm_synthesize.synthesize(llm, tokenizer, None, "hi {persona}", [str(i) for i in range(5)], out, chunk_size=2)

    assert [len(call) for call in llm.calls] == [2, 2, 1]
    assert all(prompt["prompt_token_ids"].count(0) == 1 for call in llm.calls for prompt in call)
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [(r["input persona"], r["synthesized text"]) for r in records] == [(str(i), f"t{i}") for i in range(5)]
    assert list(records[0]) == ["prompt", "input persona", "finish_reason", "synthesized text"]


def test_resume_across_a_date_change_in_the_chat_template(vllm_synthesize, tokenizer, monkeypatch, tmp_path):
    llm, path = FakeLLM(), tmp_path / "out.jsonl"
    monkeypatch.setattr(vllm_synthesize, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: tokenizer))
    monkeypatch.setattr(vllm_synthesize, "LLM", lambda **options: llm)
    monkeypatch.setattr(vllm_synthesize, "SamplingParams", lambda **options: None)
    template = tokenizer.chat_template

    def run(personas, *flags):
        monkeypatch.setattr(vllm_synthesize, "load_personas", lambda size: personas)
        args = vllm_synthesize.build_parser().parse_args(["--template", "math", "--output_path", str(path), *flags])
        args.model_path, args.tensor_parallel_size = "m", 1
        vllm_synthesize.main(args)

    # Llama 3.2 puts the current date in the prompt, and Llama 3 trims the message.
    tokenizer.chat_template = "Monday " + template.replace("m.content", "m.content | trim")
    run(["a", "b"])
    tokenizer.chat_template = "Tuesday " + template.replace("m.content", "m.content | trim")
    run(["a", "b", "c"], "--resume")
    assert [len(call) for call in llm.calls] == [2, 1]
    assert [json.loads(line)["input persona"] for line in path.read_text().splitlines()] == ["a", "b", "c"]


def test_llama_end_of_turn_token_stops_generation(vllm_synthesize, tokenizer, monkeypatch):
    monkeypatch.setattr(vllm_synthesize, "SamplingParams", SimpleNamespace)
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids is None
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|eot_id|>"]})
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids == [tokenizer.convert_tokens_to_ids("<|eot_id|>")]


def test_token_ids_come_from_the_chat_template_not_from_its_text(vllm_synthesize):
    # Mistral's tokenizer class treats control tokens in text as ordinary characters.
    class MistralLikeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, **options):
            return [[1, 3, 4] if tokenize else "<s>[INST]" for _ in messages]

    llm = FakeLLM()
    vllm_synthesize.synthesize(llm, MistralLikeTokenizer(), None, "{persona}", ["a"], io.StringIO())
    assert llm.calls == [[{"prompt_token_ids": [1, 3, 4]}]]


def test_a_rejected_system_message_does_not_cost_the_old_results(vllm_synthesize, tokenizer, monkeypatch, tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text("old")
    tokenizer.chat_template = "{{ raise_exception('System role not supported') }}"
    monkeypatch.setattr(vllm_synthesize, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: tokenizer))
    monkeypatch.setattr(vllm_synthesize, "load_personas", lambda size: ["a"])
    args = vllm_synthesize.build_parser().parse_args(["--template", "math", "--output_path", str(path), "--overwrite"])
    args.model_path = "m"
    with pytest.raises(Exception, match="System role not supported"):
        vllm_synthesize.main(args)
    assert path.read_text() == "old"
