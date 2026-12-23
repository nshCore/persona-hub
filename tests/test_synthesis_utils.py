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


def test_existing_results_are_only_discarded_on_request(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text("old\n")
    with pytest.raises(SystemExit, match="--resume"):
        utils.open_output(path, key="p")
    assert path.read_text() == "old\n"
    out, done = utils.open_output(path, key="p", overwrite=True)
    out.close()
    assert path.read_text() == "" and not done


def test_resume_drops_an_incomplete_last_line_and_counts_duplicates(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text('{"p": "é"}\n{"p": "b"}\n{"p": "c', encoding="utf-8")
    out, done = utils.open_output(path, resume=True, key="p")
    with out:
        todo = utils.skip_done([{"p": p} for p in ["é", "b", "b", "c"]], done, key="p")
        for item in todo:
            utils.write_record(out, item)
    assert todo == [{"p": "b"}, {"p": "c"}]
    assert [json.loads(line)["p"] for line in path.read_text(encoding="utf-8").splitlines()] == ["é", "b", "b", "c"]


def test_resume_refuses_a_foreign_file_without_changing_it(tmp_path):
    path = tmp_path / "out.jsonl"
    path.write_text('{"p": "a"}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        utils.open_output(path, resume=True, key="p")
    assert path.read_text() == '{"p": "a"}\nnot json\n'
