import sys
import os
from transformers import HfArgumentParser
from src.common.arguments import ModelArguments, DataArguments, TrainingArguments
from src.training.dpo_trainer import FullDPOTrainer

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, train_args = parser.parse_args_into_dataclasses()

    data_file = os.path.join(data_args.output_dir, f"data_iter_{data_args.iter_id}.jsonl")
    output_model_dir = os.path.join(data_args.output_dir, f"policy_iter_{data_args.iter_id}")

    trainer = FullDPOTrainer(model_args, train_args, data_file)
    trainer.train(output_model_dir)

if __name__ == "__main__":
    main()