from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelArguments:
    model_name_or_path: str = field(metadata={"help": "Path to the policy model"})
    ref_model_name_or_path: Optional[str] = field(default=None, metadata={"help": "Path to reference model"})

@dataclass
class DataArguments:
    dataset_name: str = field(default="openbmb/UltraFeedback", metadata={"help": "HuggingFace dataset name"})
    output_dir: str = field(default="./output", metadata={"help": "Root directory for outputs"})
    iter_id: int = field(default=0, metadata={"help": "Current iteration ID"})
    num_prompts: int = field(default=1000, metadata={"help": "Number of prompts to sample"})

@dataclass
class GenerationArguments:
    temperature: float = field(default=0.8)
    max_new_tokens: int = field(default=512)
    delta_threshold: float = field(default=1.0, metadata={"help": "Margin (S2-S1) to accept sample"})
    tensor_parallel_size: int = field(default=1, metadata={"help": "Number of GPUs for vLLM"})

@dataclass
class TrainingArguments:
    learning_rate: float = field(default=5e-7)
    batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=8)
    num_train_epochs: int = field(default=1)
    beta: float = field(default=0.1, metadata={"help": "DPO beta parameter"})
    gradient_checkpointing: bool = field(default=True, metadata={"help": "Save VRAM for full finetuning"})