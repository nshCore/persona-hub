import json
import os
import random
import signal
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import suppress
from itertools import count, islice

from openai import APIConnectionError, APIError, APIStatusError, BadRequestError, OpenAI, Timeout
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


# Retries wait up to 8 seconds each, or as long as the server asks, so they outlast an outage of a few minutes.
MAX_RETRIES = 30
# This many responses in a row without text point to a problem with the model or the settings.
# Declined prompts do not count: --resume tries them again first, so many can follow each other.
MAX_EMPTY_IN_A_ROW = 50


def is_transient(error):
    if isinstance(error, APIStatusError):
        return error.code != "insufficient_quota" and (error.status_code in (408, 409, 429) or error.status_code >= 500)
    return isinstance(error, APIConnectionError)


def retry_delay(error, attempt):
    if isinstance(error, APIStatusError):
        try:
            return min(max(float(error.response.headers["retry-after"]), 0.5), 60)
        except (KeyError, ValueError):
            pass
    return min(0.5 * 2 ** attempt, 8) * random.uniform(0.75, 1)


def get_response(client, model, user_prompt, stop):
    """Return the generated text and finish reason; the text is None if there is none.

    Transient errors are retried here rather than by the client, whose retries
    cannot be ended by the `stop` event.
    """
    for attempt in count():
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=0.7,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ]
            )
            break
        except APIError as error:
            if isinstance(error, BadRequestError) and error.code in REJECTED_PROMPT_CODES:
                return None, error.code
            if attempt >= MAX_RETRIES or not is_transient(error) or stop.wait(retry_delay(error, attempt)):
                raise
        except json.JSONDecodeError:  # an empty or cut-off body
            return None, "malformed_response"
    # Some OpenAI-compatible servers send an error or another unexpected body with status 200.
    choices = getattr(completion, "choices", None)
    if not choices or not choices[0].message:
        return None, "malformed_response"
    return choices[0].message.content, choices[0].finish_reason


def synthesize(client, model, items, out, num_workers, total=None, stop=None):
    """Write one record per item as soon as it finishes, and return how many got no output.

    If a request fails for good or the `stop` event is set, no new requests are
    started and the results of those already running are saved. The error, if
    any, is then raised.
    """
    stop = stop or threading.Event()
    skipped = empty_in_a_row = 0
    failure = None
    items = iter(items)
    running = {}
    with ThreadPoolExecutor(num_workers) as pool, tqdm(total=total) as progress:
        while True:
            if not stop.is_set():
                for item in islice(items, num_workers - len(running)):
                    running[pool.submit(get_response, client, model, item["user_prompt"], stop)] = item
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                item = running.pop(future)
                try:
                    text, finish_reason = future.result()
                    if text:
                        write_record(out, {**item, "finish_reason": finish_reason, "synthesized text": text})
                        empty_in_a_row = 0
                    else:
                        skipped += 1
                        empty_in_a_row += finish_reason not in REJECTED_PROMPT_CODES
                        if empty_in_a_row >= MAX_EMPTY_IN_A_ROW:
                            raise RuntimeError(f"{empty_in_a_row} responses in a row had no text (last reason: {finish_reason})")
                except Exception as error:
                    # Requests that give up because of `stop` are not failures themselves.
                    if not stop.is_set() or isinstance(error, OSError):
                        failure = failure or error
                        stop.set()
                    continue
                # The terminal may be gone, or Ctrl-C may have stopped a pipe such as `| tee`.
                with suppress(OSError):
                    progress.update()

    if failure is not None:
        raise failure
    return skipped


def stop_on_signal():
    """Return an event set by the first Ctrl-C or SIGTERM; a second one quits immediately."""
    stop = threading.Event()

    def handler(signum, frame):
        stop.set()
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        # print() is not safe in a signal handler.
        with suppress(OSError):
            os.write(2, b"\nSaving the requests in progress. Interrupt again to quit without them.\n")

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    return stop


def main(args):
    template = TEMPLATES[args.template]
    # Set up your config/env/api for calling openai models. get_response does the retries.
    client = OpenAI(max_retries=0, timeout=Timeout(600, connect=5))

    personas = load_personas(args.sample_size)
    print(f"Total number of input personas: {len(personas)}")

    out, done = open_output(args.output_path, args, prompt_field="user_prompt")
    with out:
        if args.overwrite:
            out.truncate(0)
        personas = skip_done(personas, done)
        if args.resume:
            print(f"Resuming with {len(personas)} personas left")
        # Built on demand: 200k filled npc prompts take several GB.
        items = ({"user_prompt": fill_template(template, persona), "input persona": persona} for persona in personas)
        stopped_early = f"Stopped early. Finished results are in {args.output_path}; rerun with --resume to continue."
        stop = stop_on_signal()
        try:
            skipped = synthesize(client, args.model, items, out, args.num_workers, len(personas), stop)
        except Exception:
            print(stopped_early, file=sys.stderr)
            raise

    if skipped:
        print(f"{skipped} personas got no output because the prompt was declined or the response was empty; --resume tries them again", file=sys.stderr)
    if stop.is_set():
        raise SystemExit(stopped_early)
    print(f"Outputted the results to: {args.output_path}")


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument('--model', default='gpt-4o', help='OpenAI model to use.')
    parser.add_argument('--num_workers', type=positive_int, default=8, help='Number of concurrent requests.')
    main(parser.parse_args())
