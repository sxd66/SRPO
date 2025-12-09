import sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import DPOTrainer
from peft import LoraConfig


def train_dpo(model_path, ref_model_path, data_path, output_dir):
    # 1. Load Dataset
    dataset = load_dataset("json", data_files=data_path, split="train")

    # 2. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )



    ref_model = AutoModelForCausalLM.from_pretrained(
        ref_model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )



    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-7,
        num_train_epochs=1,
        remove_unused_columns=False,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        optim="paged_adamw_32bit"
    )


    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=0.1,
        train_dataset=dataset,
        tokenizer=tokenizer,

        max_prompt_length=512,
        max_length=1024,
    )


    dpo_trainer.train()

    dpo_trainer.save_model(output_dir)


if __name__ == "__main__":

    train_dpo(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])