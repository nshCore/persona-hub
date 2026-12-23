"""Helpers shared by the OpenAI and vLLM synthesis scripts."""
import argparse
import json
import os
import sys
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
    parser.add_argument('--output_path', required=True, help='Path to the output file. If it already has results, choose --resume or --overwrite.')
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument('--overwrite', action='store_true', help='Discard the results already in --output_path.')
    existing.add_argument('--resume', action='store_true', help='Keep the results already in --output_path and only process the remaining personas.')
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


def open_output(path, key, resume=False, overwrite=False):
    """Open the output file and count the results it already holds.

    Returns the file and a Counter of the `key` values of the finished records.
    When resuming, a last line left incomplete by an interrupted run is dropped.
    Exits if the file has results and neither `resume` nor `overwrite` is set.
    """
    done = Counter()
    has_results = os.path.isfile(path) and os.path.getsize(path) > 0
    if has_results and not (resume or overwrite):
        sys.exit(f"{path} already has results. Use --resume to continue that run or --overwrite to discard it.")
    if not (has_results and resume):
        # Line buffering keeps every finished record if the run is interrupted.
        return open(path, "w", encoding="utf-8", buffering=1), done

    valid_bytes = 0
    with open(path, "rb") as existing:
        for number, line in enumerate(existing, 1):
            if not line.endswith(b"\n"):
                break
            try:
                done[json.loads(line)[key]] += 1
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Cannot resume: line {number} of {path} is not a record written by this script") from error
            valid_bytes += len(line)
    os.truncate(path, valid_bytes)
    return open(path, "a", encoding="utf-8", buffering=1), done


def skip_done(items, done, key):
    """Drop the items already finished, counting duplicates individually."""
    remaining = Counter(done)
    todo = []
    for item in items:
        if remaining[item[key]] > 0:
            remaining[item[key]] -= 1
        else:
            todo.append(item)
    return todo


def write_record(out, record):
    out.write(json.dumps(record, ensure_ascii=False) + '\n')
