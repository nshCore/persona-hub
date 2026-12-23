import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from openai import BadRequestError, OpenAI
from tqdm import tqdm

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

# Error codes that reject one specific prompt; any other error would affect every request.
REJECTED_PROMPT_CODES = {"content_filter", "content_policy_violation", "invalid_prompt"}


def get_response(client, model, user_prompt):
    """Return the generated text and finish reason; the text is None if the prompt was declined."""
    try:
        completion = client.chat.completions.create(
            model=model,
            temperature=0.7,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ]
        )
    except BadRequestError as error:
        if error.code in REJECTED_PROMPT_CODES:
            return None, error.code
        raise
    choice = completion.choices[0]
    return choice.message.content, choice.finish_reason


def synthesize(client, model, items, out, num_workers):
    """Write one record per item, in order, and return how many got no output.

    If a request fails for good or the run is interrupted with Ctrl-C, no new
    requests are started, the results of those already running are saved, and
    the error is raised.
    """
    skipped = 0
    failure = None
    pending = deque()

    def finish_oldest():
        nonlocal skipped, failure
        item, future = pending[0]
        if failure is not None and future.cancel():
            pending.popleft()
            return
        try:
            text, finish_reason = future.result()
        except Exception as error:
            pending.popleft()
            failure = failure or error
            return
        pending.popleft()
        progress.update()
        if text:
            write_record(out, {**item, "finish_reason": finish_reason, "synthesized text": text})
        else:
            skipped += 1

    with ThreadPoolExecutor(num_workers) as pool, tqdm(total=len(items)) as progress:
        try:
            for item in items:
                pending.append((item, pool.submit(get_response, client, model, item["user_prompt"])))
                if len(pending) >= 2 * num_workers:
                    finish_oldest()
                if failure is not None:
                    break
            while pending and failure is None:
                finish_oldest()
        except KeyboardInterrupt as interrupt:
            failure = interrupt
        while pending:
            finish_oldest()

    if failure is not None:
        raise failure
    return skipped


def main(args):
    template = TEMPLATES[args.template]
    # Set up your config/env/api for calling openai models. Rate limits and
    # transient errors are retried with exponential backoff.
    client = OpenAI(max_retries=8)

    personas = load_personas(args.sample_size)
    print(f"Total number of input personas: {len(personas)}")
    items = [{"user_prompt": fill_template(template, persona), "input persona": persona} for persona in personas]

    out, done = open_output(args.output_path, "user_prompt", args.resume, args.overwrite)
    with out:
        items = skip_done(items, done, key="user_prompt")
        if args.resume:
            print(f"Resuming with {len(items)} personas left")
        try:
            skipped = synthesize(client, args.model, items, out, args.num_workers)
        except (Exception, KeyboardInterrupt):
            print(f"Stopped early. Finished results are in {args.output_path}; rerun with --resume to continue.", file=sys.stderr)
            raise

    if skipped:
        print(f"{skipped} personas got no output because the model declined the prompt", file=sys.stderr)
    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model', default='gpt-4o', help='OpenAI model to use.')
    parser.add_argument('--num_workers', type=positive_int, default=8, help='Number of concurrent requests.')
    main(parser.parse_args())
