import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer
from src.common.logger import setup_logger

logger = setup_logger("DPO_Trainer")


class FullDPOTrainer:
    def __init__(self, model_args, train_args, data_path):
        self.model_args = model_args
        self.train_args = train_args
        self.data_path = data_path

    def train(self, output_dir):
        logger.info(f"Loading data from {self.data_path}")
        dataset = load_dataset("json", data_files=self.data_path, split="train")

        logger.info("Loading Models (BF16 Full Weights)...")
        # Load Policy Model
        model = AutoModelForCausalLM.from_pretrained(
            self.model_args.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        # Load Reference Model (Frozen)
        ref_model = AutoModelForCausalLM.from_pretrained(
            self.model_args.ref_model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_args.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        hf_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=self.train_args.batch_size,
            gradient_accumulation_steps=self.train_args.gradient_accumulation_steps,
            learning_rate=self.train_args.learning_rate,
            num_train_epochs=self.train_args.num_train_epochs,
            bf16=True,
            logging_steps=5,
            gradient_checkpointing=self.train_args.gradient_checkpointing,
            save_strategy="no",  # Save manually at end
            optim="adamw_torch",
            remove_unused_columns=False
        )

        trainer = DPOTrainer(
            model=model,
            ref_model=ref_model,
            args=hf_args,
            beta=self.train_args.beta,
            train_dataset=dataset,
            tokenizer=tokenizer,
            max_prompt_length=512,
            max_length=1024,
        )

        logger.info("Starting Training...")
        trainer.train()

        logger.info(f"Saving model to {output_dir}")
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)