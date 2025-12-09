import sys
import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Import logic from previous parts (assuming they are in the same folder)
from data_loader import get_ultrafeedback_prompts
from generator import generate_initial_answer, generate_refined_answer
from evaluator import evaluate_response


def run_generation(model_path, output_file):
    DELTA = 1.0
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading generator model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # Limit to small number for demo speed
    questions = get_ultrafeedback_prompts(limit=50)

    accepted_count = 0
    buffer_data = []

    for Q in tqdm(questions):
        try:
            A1 = generate_initial_answer(model, tokenizer, Q, device=DEVICE)
            C1, S1 = evaluate_response(model, tokenizer, Q, A1, device=DEVICE)

            if S1 >= 10: continue

            A2 = generate_refined_answer(model, tokenizer, Q, A1, C1, device=DEVICE)
            C2, S2 = evaluate_response(model, tokenizer, Q, A2, device=DEVICE)

            if (S2 - S1) > DELTA:
                entry = {
                    "prompt": Q,
                    "chosen": A2,
                    "rejected": A1,
                    "score_chosen": S2,
                    "score_rejected": S1
                }
                buffer_data.append(entry)
                accepted_count += 1
        except Exception:
            continue

    # Write all data at once or append
    with open(output_file, "w", encoding="utf-8") as f:
        for entry in buffer_data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Generation finished. Saved {len(buffer_data)} pairs to {output_file}")


if __name__ == "__main__":
    # Usage: python generate_data.py <model_path> <output_file>
    run_generation(sys.argv[1], sys.argv[2])