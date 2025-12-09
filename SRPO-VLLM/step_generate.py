import os
import sys
from transformers import HfArgumentParser
from datasets import load_dataset
from src.common.arguments import ModelArguments, DataArguments, GenerationArguments
from src.common.utils import save_jsonl
from src.generation.vllm_worker import VLLMPipeline

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, GenerationArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, gen_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, gen_args = parser.parse_args_into_dataclasses()

    # Load Prompts
    ds = load_dataset(data_args.dataset_name, split="train")
    prompts = ds.select(range(data_args.num_prompts))['instruction']

    # Execute
    pipeline = VLLMPipeline(model_args.model_name_or_path, tp_size=gen_args.tensor_parallel_size)
    data = pipeline.run_cycle(prompts, threshold=gen_args.delta_threshold)

    # Save
    os.makedirs(data_args.output_dir, exist_ok=True)
    out_file = os.path.join(data_args.output_dir, f"data_iter_{data_args.iter_id}.jsonl")
    save_jsonl(data, out_file)

if __name__ == "__main__":
    main()