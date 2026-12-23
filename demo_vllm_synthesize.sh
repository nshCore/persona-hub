#!/bin/bash
# Extra arguments are passed on, e.g. --resume or --overwrite if the output file already exists.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

template=instruction   # template can also be "npc", "knowledge" or "math". Feel free to try others; You can also add your customized data synthesis prompt in code/prompt_templates.py
sample_size=10  # Set sample_size=0 if you want to use the full version of 200k personas.
out_path=vllm_${template}_synthesis_output.jsonl
model_path=meta-llama/Meta-Llama-3-70B-Instruct # feel free to replace it with any other open-sourced LLMs supported by vllm.
num_gpus=4    # number of GPUs to split the model across

# ensure that the necessary libraries such as transformers and vllm are installed or configured properly before running the following command.
python code/vllm_synthesize.py --model_path "$model_path" --tensor_parallel_size "$num_gpus" --template "$template" --sample_size "$sample_size" --output_path "$out_path" "$@"
