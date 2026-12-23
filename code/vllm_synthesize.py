from contextlib import suppress
from itertools import count, islice

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind

from synthesis_utils import (
    SYSTEM_PROMPT,
    TEMPLATES,
    build_parser,
    fill_template,
    load_personas,
    open_output,
    positive_int,
    skip_done,
    write_record,
)

MAX_TOKENS = 2048
# Requests given to vLLM at a time. More than it runs at once (max_num_seqs, 256
# to 1024 by default), so that the GPUs never wait for the next prompts.
QUEUE_SIZE = 4096
TOKENIZE_BATCH_SIZE = 256


def build_messages(user_prompt):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


def build_sampling_params(tokenizer):
    # Llama 3 ends its turns with <|eot_id|>. A stop string would not match it,
    # because vLLM removes special tokens from the text before looking for it.
    eot_id = tokenizer.get_vocab().get("<|eot_id|>")
    return SamplingParams(
        temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, stop_token_ids=None if eot_id is None else [eot_id],
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


def synthesize(llm, tokenizer, sampling_params, template, personas, out, queue_size=QUEUE_SIZE):
    """Keep vLLM's queue filled and write one record per persona as soon as it finishes.

    LLM.generate() returns only when all its prompts are done. Calling it in
    chunks leaves the GPUs partly idle at the end of each chunk, and an
    interrupted run loses the results of the current one.
    """
    engine = llm.llm_engine
    # Prompts are built on demand: 200k filled npc prompts take several GB.
    waiting = iter(personas)
    request_ids = map(str, count())
    running = {}
    with tqdm(total=len(personas)) as progress:
        while True:
            while len(running) < queue_size and (batch := list(islice(waiting, TOKENIZE_BATCH_SIZE))):
                messages = [build_messages(fill_template(template, persona)) for persona in batch]
                prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                # The rendered text is only for the record. Tokenizing it could add a second BOS token
                # (Llama 3) or split control tokens such as [INST] into plain text (Mistral).
                token_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
                for persona, prompt, ids in zip(batch, prompts, token_ids, strict=True):
                    request_id = next(request_ids)
                    engine.add_request(request_id, {"prompt_token_ids": ids}, sampling_params)
                    running[request_id] = {"prompt": prompt, "input persona": persona}
            if not running:
                return
            for output in engine.step():
                if output.finished:
                    completion = output.outputs[0]
                    write_record(out, {**running.pop(output.request_id), "finish_reason": completion.finish_reason, "synthesized text": completion.text})
                    with suppress(OSError):  # the terminal may be gone
                        progress.update()


def main(args):
    template = TEMPLATES[args.template]
    personas = load_personas(args.sample_size)
    print(f"Total number of input personas: {len(personas)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    # Checked before loading the model, which can take many minutes.
    out, done = open_output(args.output_path, args, prompt_field="prompt")
    with out:
        personas = skip_done(personas, done)
        print(f"Loaded {len(personas)} entries to process...\n\n")
        if personas:
            sample = build_messages(fill_template(template, personas[0]))
            print(f"Sample 0: {tokenizer.apply_chat_template(sample, tokenize=False, add_generation_prompt=True)}")
            llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size)
            if args.overwrite:
                out.truncate(0)
            synthesize(llm, tokenizer, build_sampling_params(tokenizer), template, personas, out)

    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model_path', required=True, help='Path to the model.')
    parser.add_argument('--tensor_parallel_size', type=positive_int, default=4, help='Number of GPUs to split the model across.')
    main(parser.parse_args())
