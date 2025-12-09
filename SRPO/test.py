import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from data_loader import get_ultrafeedback_prompts
from generator import generate_initial_answer, generate_refined_answer
from evaluator import evaluate_response


def main():
    MODEL_NAME = " "
    DELTA = 1.0
    OUTPUT_FILE = "srpo_dataset.jsonl"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    questions = get_ultrafeedback_prompts(limit=50)

    for Q in tqdm(questions):
        try:
            A1 = generate_initial_answer(model, tokenizer, Q, device=DEVICE)
            C1, S1 = evaluate_response(model, tokenizer, Q, A1, device=DEVICE)

            if S1 >= 10:
                continue

            A2 = generate_refined_answer(model, tokenizer, Q, A1, C1, device=DEVICE)
            C2, S2 = evaluate_response(model, tokenizer, Q, A2, device=DEVICE)

            score_diff = S2 - S1

            if score_diff > DELTA:
                data_entry = {
                    "prompt": Q,
                    "chosen": A2,
                    "rejected": A1,
                    "score_chosen": S2,
                    "score_rejected": S1,
                    "critique": C1
                }

                with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(data_entry, ensure_ascii=False) + "\n")

        except Exception:
            continue


if __name__ == "__main__":
    main()