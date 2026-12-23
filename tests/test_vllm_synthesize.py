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
    params = ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final only")
    monkeypatch.setitem(sys.modules, "vllm", stub)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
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
    """Runs up to 2 requests at a time and finishes the newest first."""

    def __init__(self):
        self.llm_engine = self
        self.requests = []
        self.waiting = []
        self.longest_queue = 0

    def add_request(self, request_id, prompt, sampling_params):
        self.requests.append(prompt["prompt_token_ids"])
        self.waiting.append((request_id, len(self.requests)))
        self.longest_queue = max(self.longest_queue, len(self.waiting))

    def step(self):
        *unfinished, (request_id, number) = self.waiting[:2]
        self.waiting.remove((request_id, number))
        outputs = [SimpleNamespace(request_id=other, finished=False) for other, _ in unfinished]
        return outputs + [SimpleNamespace(request_id=request_id, finished=True, outputs=[SimpleNamespace(text=f"t{number}", finish_reason="stop")])]


def test_each_result_is_saved_with_its_own_persona_and_a_single_bos_token(vllm_synthesize, tokenizer, monkeypatch):
    monkeypatch.setattr(vllm_synthesize, "TOKENIZE_BATCH_SIZE", 2)
    text = tokenizer.apply_chat_template(vllm_synthesize.build_messages("hi"), tokenize=False)
    assert tokenizer(text)["input_ids"].count(0) == 2  # what passing plain text would do

    llm, out = FakeLLM(), io.StringIO()
    vllm_synthesize.synthesize(llm, tokenizer, None, "hi {persona}", [str(i) for i in range(1, 10)], out, queue_size=4)

    assert llm.longest_queue in (4, 5)  # topped up in batches of 2
    assert len(llm.requests) == 9 and all(ids.count(0) == 1 for ids in llm.requests)
    records = [json.loads(line) for line in out.getvalue().splitlines()]
    assert sorted((r["input persona"], r["synthesized text"]) for r in records) == [(str(i), f"t{i}") for i in range(1, 10)]
    assert list(records[0]) == ["prompt", "input persona", "finish_reason", "synthesized text"]


def test_finished_results_are_saved_when_the_run_is_interrupted(vllm_synthesize, tokenizer):
    class InterruptedLLM(FakeLLM):
        def step(self):
            if len(self.waiting) == 2:
                raise KeyboardInterrupt
            return super().step()

    out = io.StringIO()
    with pytest.raises(KeyboardInterrupt):
        vllm_synthesize.synthesize(InterruptedLLM(), tokenizer, None, "{persona}", ["a", "b", "c", "d", "e"], out)
    assert len(out.getvalue().splitlines()) == 3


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
    assert sorted(run_main(lambda: llm, ["a", "b", "c"], "--resume")) == ["a", "b", "c"]
    assert len(llm.requests) == 3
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


def test_a_rejected_system_message_does_not_cost_the_old_results(run_main, tokenizer, tmp_path):
    run_main(FakeLLM, ["a"])
    old = (tmp_path / "out.jsonl").read_text()
    tokenizer.chat_template = "{{ raise_exception('System role not supported') }}"
    with pytest.raises(Exception, match="System role not supported"):
        run_main(fail_to_load, ["b"], "--overwrite")
    assert (tmp_path / "out.jsonl").read_text() == old


def test_token_ids_come_from_the_chat_template_not_from_its_text(vllm_synthesize):
    # Mistral's tokenizer class treats control tokens in text as ordinary characters.
    class MistralLikeTokenizer:
        def apply_chat_template(self, messages, tokenize=True, **options):
            return [[1, 3, 4] if tokenize else "<s>[INST]" for _ in messages]

    llm = FakeLLM()
    vllm_synthesize.synthesize(llm, MistralLikeTokenizer(), None, "{persona}", ["a"], io.StringIO())
    assert llm.requests == [[1, 3, 4]]


def test_llama_end_of_turn_token_stops_generation(vllm_synthesize, tokenizer, monkeypatch):
    monkeypatch.setattr(vllm_synthesize, "SamplingParams", SimpleNamespace)
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids is None
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|eot_id|>"]})
    assert vllm_synthesize.build_sampling_params(tokenizer).stop_token_ids == [tokenizer.convert_tokens_to_ids("<|eot_id|>")]
