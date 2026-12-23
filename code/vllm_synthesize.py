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


def request_input_format(user_prompt, tokenizer):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def synthesize(llm, tokenizer, sampling_params, items, out, total=None, queue_size=QUEUE_SIZE):
    """Keep vLLM's queue filled and write one record per item as soon as it finishes.

    LLM.generate() returns only when all its prompts are done. Calling it in
    chunks leaves the GPUs partly idle at the end of each chunk, and an
    interrupted run loses the results of the current one.
    """
    engine = llm.llm_engine
    items = iter(items)
    request_ids = map(str, count())
    running = {}
    with tqdm(total=total) as progress:
        while True:
            while len(running) < queue_size and (batch := list(islice(items, TOKENIZE_BATCH_SIZE))):
                # The chat template already adds the special tokens. Passing the text to
                # vLLM would add them again and give e.g. Llama 3 two BOS tokens.
                token_ids = tokenizer([item["prompt"] for item in batch], add_special_tokens=False)["input_ids"]
                for item, ids in zip(batch, token_ids, strict=True):
                    request_id = next(request_ids)
                    engine.add_request(request_id, {"prompt_token_ids": ids}, sampling_params)
                    running[request_id] = item
            if not running:
                return
            for output in engine.step():
                if output.finished:
                    completion = output.outputs[0]
                    write_record(out, {**running.pop(output.request_id), "finish_reason": completion.finish_reason, "synthesized text": completion.text})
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
            # Built on demand: 200k filled npc prompts take several GB.
            items = (
                {"prompt": request_input_format(fill_template(template, persona), tokenizer), "input persona": persona}
                for persona in personas
            )
            print(f"Sample 0: {request_input_format(fill_template(template, personas[0]), tokenizer)}")
            llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size)
            if args.overwrite:
                out.truncate(0)
            sampling_params = SamplingParams(
                temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, stop=["<|eot_id|>"],
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            synthesize(llm, tokenizer, sampling_params, items, out, len(personas))

    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model_path', required=True, help='Path to the model.')
    parser.add_argument('--tensor_parallel_size', type=positive_int, default=4, help='Number of GPUs to split the model across.')
    main(parser.parse_args())
