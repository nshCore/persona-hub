import json
import subprocess
import sys
from pathlib import Path

import datasets
import pytest

import synthesis_utils as utils

ROOT = Path(__file__).resolve().parent.parent


def test_repo_root_on_path_does_not_shadow_stdlib_code_module():
    # On Python 3.13, a shadowed `code` module makes `import pdb` fail, and some torch versions import pdb.
    subprocess.run([sys.executable, "-c", "import code, pdb; code.InteractiveConsole"], cwd=ROOT, env={"PYTHONPATH": str(ROOT)}, check=True)


@pytest.mark.parametrize("name", utils.TEMPLATES)
def test_templates_insert_the_persona_verbatim(name):
    assert "A {curly} persona" in utils.fill_template(utils.TEMPLATES[name], "A {curly} persona")


def test_templates_may_contain_other_braces():
    assert utils.fill_template('{persona}: reply as {"name": "x"}', "Al") == 'Al: reply as {"name": "x"}'


@pytest.mark.parametrize("sample_size, expected", [(0, ["a", "b", "c"]), (2, ["a", "b"]), (99, ["a", "b", "c"])])
def test_load_personas(monkeypatch, sample_size, expected):
    data = datasets.Dataset.from_dict({"persona": [" a", "b\n", "c"]})
    monkeypatch.setattr(utils, "load_dataset", lambda *args, **kwargs: {"train": data})
    assert utils.load_personas(sample_size) == expected


@pytest.mark.parametrize("script", ["demo_openai_synthesize.sh", "demo_vllm_synthesize.sh"])
def test_demo_scripts_pass_on_extra_options(tmp_path, script):
    fake_python = tmp_path / "python"
    fake_python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake_python.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    result = subprocess.run(["bash", ROOT / script, "--resume", "a b"], env=env, check=True, capture_output=True, text=True)
    assert result.stdout.splitlines()[-2:] == ["--resume", "a b"]


def test_negative_sample_size_is_rejected():
    with pytest.raises(SystemExit):
        utils.build_parser().parse_args(["--template", "math", "--output_path", "x", "--sample_size", "-1"])


def open_output(path, *flags, template="math"):
    args = utils.build_parser().parse_args(["--template", template, "--output_path", str(path), *flags])
    return utils.open_output(path, args, prompt_field="user_prompt")


def record(persona, template="math"):
    prompt = utils.fill_template(utils.TEMPLATES[template], persona)
    return json.dumps({"user_prompt": prompt, "input persona": persona, "synthesized text": "é"}, ensure_ascii=False)


def personas(path):
    return [json.loads(line)["input persona"] for line in path.read_text(encoding="utf-8").splitlines()]


def test_existing_results_are_only_discarded_with_overwrite(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(record("a") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="--resume"):
        open_output(path)
    assert personas(path) == ["a"]
    out, done = open_output(path, "--overwrite")
    out.close()
    assert not done
    with pytest.raises(SystemExit):
        open_output(path, "--overwrite", "--resume")
    assert personas(path) == ["a"]  # the scripts empty it when they start generating


def test_resume_counts_duplicates_and_drops_an_interrupted_write(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(record("a") + "\n" + record("b") + "\n" + record("c")[:-5], encoding="utf-8")
    out, done = open_output(path, "--resume")
    with out:
        todo = utils.skip_done(["a", "b", "b", "c"], done)
        for persona in todo:
            out.write(record(persona) + "\n")
    assert todo == ["b", "c"]
    assert personas(path) == ["a", "b", "b", "c"]


def test_resume_keeps_a_complete_last_record_without_newline(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text(record("a"), encoding="utf-8")
    out, done = open_output(path, "--resume")
    with out:
        out.write(record("b") + "\n")
    assert done == {"a": 1}
    assert personas(path) == ["a", "b"]


@pytest.mark.parametrize("content", [
    record("a") + "\nnot json\n",
    '{"some": "other file"}',  # valid JSON without a final newline
    '{"user_prompt": "a", "completion": "b"}',
    "{",
    "not json",
    record("a", template="npc") + "\n",
])
def test_resume_refuses_other_files_without_changing_them(tmp_path, content):
    path = tmp_path / "out.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="Cannot resume: line"):
        open_output(path, "--resume")
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("flag", ["--resume", "--overwrite"])
def test_a_file_in_use_by_another_run_is_left_alone(tmp_path, flag):
    path = tmp_path / "out.jsonl"
    first, _ = open_output(path)
    with first:
        first.write(record("a") + "\n")
        with pytest.raises(SystemExit, match="Another run"):
            open_output(path, flag)
        first.write(record("b") + "\n")
    assert personas(path) == ["a", "b"]
    open_output(path, "--resume")[0].close()  # the lock ends with the run


def test_half_an_emoji_is_saved(tmp_path):
    path = tmp_path / "out.jsonl"
    out, _ = open_output(path)
    with out:
        utils.write_record(out, {"text": "é \ud83d"})
        assert path.read_bytes().endswith(b"\n")  # on disk already, in case the process is killed
    assert json.loads(path.read_text(encoding="utf-8")) == {"text": "é \ud83d"}
