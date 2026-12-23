from itertools import islice

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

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
# Results are saved after each chunk, so an interrupted run loses at most one.
CHUNK_SIZE = 10000


def request_input_format(user_prompt, tokenizer):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_sampling_params(tokenizer):
    # Llama 3 ends its turns with <|eot_id|>. A stop string would never match it,
    # because vLLM removes special tokens from the text before looking for it.
    eot_id = tokenizer.get_vocab().get("<|eot_id|>")
    stop_token_ids = None if eot_id is None else [eot_id]
    return SamplingParams(temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, stop_token_ids=stop_token_ids)


def synthesize(llm, tokenizer, sampling_params, items, out, chunk_size=CHUNK_SIZE):
    items = iter(items)
    while chunk := list(islice(items, chunk_size)):
        # The chat template already adds the special tokens. Passing the text to
        # vLLM would add them again and give e.g. Llama 3 two BOS tokens.
        token_ids = tokenizer([item["prompt"] for item in chunk], add_special_tokens=False)["input_ids"]
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in token_ids], sampling_params)
        for item, output in zip(chunk, outputs, strict=True):
            completion = output.outputs[0]
            write_record(out, {**item, "finish_reason": completion.finish_reason, "synthesized text": completion.text})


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
            synthesize(llm, tokenizer, build_sampling_params(tokenizer), items, out)

    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model_path', required=True, help='Path to the model.')
    parser.add_argument('--tensor_parallel_size', type=positive_int, default=4, help='Number of GPUs to split the model across.')
    main(parser.parse_args())
