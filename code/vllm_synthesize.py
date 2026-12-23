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


def build_messages(user_prompt):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]


def build_sampling_params(tokenizer):
    # Llama 3 ends its turns with <|eot_id|>. A stop string would not match it,
    # because vLLM removes special tokens from the text before looking for it.
    eot_id = tokenizer.get_vocab().get("<|eot_id|>")
    stop_token_ids = None if eot_id is None else [eot_id]
    return SamplingParams(temperature=0.6, top_p=0.95, max_tokens=MAX_TOKENS, stop_token_ids=stop_token_ids)


def synthesize(llm, tokenizer, sampling_params, template, personas, out, chunk_size=CHUNK_SIZE):
    for start in range(0, len(personas), chunk_size):
        chunk = personas[start:start + chunk_size]
        messages = [build_messages(fill_template(template, persona)) for persona in chunk]
        prompts = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # The rendered text is only for the record. Tokenizing it could add a second BOS token
        # (Llama 3) or split control tokens such as [INST] into plain text (Mistral).
        token_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
        outputs = llm.generate([{"prompt_token_ids": ids} for ids in token_ids], sampling_params)
        for persona, prompt, output in zip(chunk, prompts, outputs, strict=True):
            completion = output.outputs[0]
            write_record(out, {
                "prompt": prompt,
                "input persona": persona,
                "finish_reason": completion.finish_reason,
                "synthesized text": completion.text,
            })


def main(args):
    template = TEMPLATES[args.template]
    personas = load_personas(args.sample_size)
    print(f"Total number of input personas: {len(personas)}")

    # Done before opening the output, so that a model whose chat template rejects
    # the messages cannot cost the results that --overwrite discards.
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    sample = tokenizer.apply_chat_template(
        build_messages(fill_template(template, personas[0])), tokenize=False, add_generation_prompt=True)
    print(f"Sample 0: {sample}")

    # Checked before loading the model, which can take many minutes.
    out, done = open_output(args.output_path, args, prompt_field="prompt")
    with out:
        personas = skip_done(personas, done)
        print(f"Loaded {len(personas)} entries to process...\n\n")
        if personas:
            llm = LLM(model=args.model_path, tensor_parallel_size=args.tensor_parallel_size)
            synthesize(llm, tokenizer, build_sampling_params(tokenizer), template, personas, out)

    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model_path', required=True, help='Path to the model.')
    parser.add_argument('--tensor_parallel_size', type=positive_int, default=4, help='Number of GPUs to split the model across.')
    main(parser.parse_args())
