import json
import re

EVAL_TEMPLATE = """You are an expert evaluator. You will be given a question and a model’s answer. Question: {question}
Answer: {answer} Your task is to judge the overall quality of the answer — focusing on correctness,
completeness, clarity, and reasoning soundness. Provide a concise and balanced critique. Then,
assign an overall score between 0 and 10. Return your response strictly in the following JSON format:
{{"critique": "<your short critique>", "score": <0-10>}}."""


def parse_evaluation_json(eval_output):
    try:
        return json.loads(eval_output)
    except json.JSONDecodeError:
        pass

    try:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", eval_output, re.DOTALL)
        if match:
            json_str = match.group(1)
            return json.loads(json_str)

        match = re.search(r"(\{.*\})", eval_output, re.DOTALL)
        if match:
            json_str = match.group(1)
            return json.loads(json_str)

    except Exception:
        pass

    return {"critique": "Error parsing critique.", "score": 0}


def evaluate_response(model, tokenizer, question, answer, device="cuda"):
    prompt = EVAL_TEMPLATE.format(question=question, answer=answer)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7
    )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    eval_text = full_output[len(prompt):].strip()

    result = parse_evaluation_json(eval_text)

    score = int(result.get("score", 0))
    critique = result.get("critique", "No critique provided.")

    return critique, score