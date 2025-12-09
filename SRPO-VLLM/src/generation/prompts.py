class PromptTemplates:
    # Template for Evaluation (Outputting JSON)
    EVALUATION = """You are an expert evaluator. Question: {question}
Answer: {answer}
Critique the answer and assign a score (0-10).
Return strictly JSON: {{"critique": "...", "score": <int>}}."""

    # Template for Self-Refinement
    REFINEMENT = """You are a self-reflective AI.
Question: {question}
Initial Answer: {initial_answer}
Critique: {critique}
Write a refined answer based on the critique.
Refined Answer:"""

    @staticmethod
    def format_eval(q, a):
        return PromptTemplates.EVALUATION.format(question=q, answer=a)

    @staticmethod
    def format_refine(q, a1, c1):
        return PromptTemplates.REFINEMENT.format(question=q, initial_answer=a1, critique=c1)