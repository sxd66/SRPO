import torch

REFINE_TEMPLATE = """You are a self-reflective language model performing iterative refinement.
You will be given:
(1) a question,
(2) your initial answer to that question, and
(3) a critique that comments on your initial answer.
Your task is to carefully read the critique and improve the original answer accordingly. The
refined answer should address the identified issues, correct factual or logical errors, and
enhance the clarity, structure, and overall quality of the response. Do not repeat the critique
or justification — only produce the improved final answer.
—
Question: {question}
Initial Answer: {initial_answer}
Critique: {critique}
—
Now write your improved answer below.
Refined Answer:"""


def generate_initial_answer(model, tokenizer, question, device="cuda"):
    inputs = tokenizer(question, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if response.startswith(question):
        response = response[len(question):].strip()

    return response


def generate_refined_answer(model, tokenizer, question, initial_answer, critique, device="cuda"):
    prompt = REFINE_TEMPLATE.format(
        question=question,
        initial_answer=initial_answer,
        critique=critique
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.8
    )

    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if prompt in full_response:
        response = full_response.split(prompt)[-1].strip()
    else:
        response = full_response[len(prompt):].strip()

    return response