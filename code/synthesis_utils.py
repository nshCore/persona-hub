"""Helpers shared by the OpenAI and vLLM synthesis scripts."""
import argparse
import json
import os
from collections import Counter

from datasets import load_dataset

from prompt_templates import instruction_template, knowledge_template, math_template, npc_template

SYSTEM_PROMPT = "You are a helpful assistant."

# Register customized templates here to make them available through --template.
TEMPLATES = {
    "instruction": instruction_template,
    "knowledge": knowledge_template,
    "npc": npc_template,
    "math": math_template,
}


def non_negative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {number}")
    return number


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def build_parser():
    """Create a parser with the arguments common to both scripts."""
    parser = argparse.ArgumentParser(description="Synthesize text using a specified model and template.")
    parser.add_argument('--sample_size', type=non_negative_int, default=0, help='Number of samples to process from the dataset; Set it to 0 if you want to use the full set of 200k personas.')
    parser.add_argument('--template', required=True, choices=list(TEMPLATES), help='Prompt template. You can add customized templates in code/prompt_templates.py and register them in code/synthesis_utils.py.')
    parser.add_argument('--output_path', required=True, help='Path to the output file.')
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument('--resume', action='store_true', help='Keep the results already in --output_path and only process the remaining personas.')
    existing.add_argument('--overwrite', action='store_true', help='Discard the results already in --output_path.')
    return parser


def fill_template(template, persona):
    # Unlike str.format, this allows other braces (e.g. JSON examples) in templates.
    return template.replace("{persona}", persona)


def load_personas(sample_size):
    """Return the first `sample_size` personas, or all of them if it is 0."""
    dataset = load_dataset("proj-persona/PersonaHub", data_files="persona.jsonl")['train']
    if sample_size > 0:
        dataset = dataset.select(range(min(sample_size, len(dataset))))
    # Materialize the column once: indexing it repeatedly re-reads the dataset.
    return [persona.strip() for persona in dataset['persona']]


def open_output(path, args, prompt_field):
    """Open the output file and count how often each persona is already in it.

    Results cost money or GPU time, so an existing file is only replaced with
    --overwrite, and only resumed if this script wrote it with this template.
    With --overwrite, the caller empties the file once it is ready to generate.
    """
    done = Counter()
    # Line buffering keeps every finished record if the run is interrupted. Models
    # can return half of an emoji, which UTF-8 rejects; it is written as a JSON escape.
    options = {"encoding": "utf-8", "errors": "backslashreplace", "buffering": 1}
    has_results = os.path.exists(path) and os.path.getsize(path) > 0
    if not has_results or args.overwrite:
        return open(path, "a", **options), done
    if not args.resume:
        raise SystemExit(f"{path} already has results. Use --resume to continue that run or --overwrite to discard them.")

    template = TEMPLATES[args.template]
    record_start = f'{{"{prompt_field}": '.encode()
    valid_bytes = 0
    terminated = True
    with open(path, "rb") as existing:
        for number, line in enumerate(existing, 1):
            try:
                record = json.loads(line)
                persona, prompt = record["input persona"], record[prompt_field]
                # Chat templates may trim the prompt or add e.g. the current date around it.
                same_template = fill_template(template, persona).strip() in prompt
            except (ValueError, KeyError, TypeError) as error:
                is_json = not isinstance(error, ValueError)
                interrupted_write = not is_json and not line.endswith(b"\n") and (line.startswith(record_start) or record_start.startswith(line))
                if interrupted_write:
                    break
                raise SystemExit(f"Cannot resume: line {number} of {path} is not a record written by this script") from error
            if not same_template:
                raise SystemExit(f"Cannot resume: line {number} of {path} was not made with the '{args.template}' template")
            done[persona] += 1
            valid_bytes += len(line)
            terminated = line.endswith(b"\n")
    os.truncate(path, valid_bytes)
    out = open(path, "a", **options)
    if not terminated:
        out.write("\n")
    return out, done


def skip_done(personas, done):
    """Drop the personas already finished, counting duplicates individually."""
    remaining = Counter(done)
    todo = []
    for persona in personas:
        if remaining[persona] > 0:
            remaining[persona] -= 1
        else:
            todo.append(persona)
    return todo


def write_record(out, record):
    out.write(json.dumps(record, ensure_ascii=False) + '\n')
