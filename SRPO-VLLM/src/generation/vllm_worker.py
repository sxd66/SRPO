import json
import re
from vllm import LLM, SamplingParams
from src.generation.prompts import PromptTemplates
from src.common.logger import setup_logger

logger = setup_logger("VLLM_Worker")


class VLLMPipeline:
    def __init__(self, model_path, tp_size=1):
        logger.info(f"Initializing vLLM with model: {model_path}")
        self.llm = LLM(model=model_path, tensor_parallel_size=tp_size, trust_remote_code=True)

        self.params_gen = SamplingParams(temperature=0.8, max_tokens=1024)
        self.params_eval = SamplingParams(temperature=0.7, max_tokens=512)

    def _parse_json(self, text):
        # Robust JSON extraction
        try:
            return json.loads(text)
        except:
            match = re.search(r"(\{.*\})", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1))
                except:
                    pass
        return {"score": 0, "critique": ""}

    def run_cycle(self, prompts, threshold=1.0):
        # 1. Generate A1
        logger.info(f"Step 1: Generating A1 for {len(prompts)} prompts")
        out_a1 = self.llm.generate(prompts, self.params_gen)
        a1_texts = [o.outputs[0].text.strip() for o in out_a1]

        # 2. Evaluate A1
        logger.info("Step 2: Evaluating A1")
        p_eval_1 = [PromptTemplates.format_eval(q, a) for q, a in zip(prompts, a1_texts)]
        out_e1 = self.llm.generate(p_eval_1, self.params_eval)

        scores_1, critiques_1 = [], []
        for o in out_e1:
            res = self._parse_json(o.outputs[0].text)
            scores_1.append(int(res.get("score", 0)))
            critiques_1.append(res.get("critique", ""))

        # 3. Generate A2 (Refinement)
        logger.info("Step 3: Generating A2")
        p_refine = [PromptTemplates.format_refine(q, a, c)
                    for q, a, c in zip(prompts, a1_texts, critiques_1)]
        out_a2 = self.llm.generate(p_refine, self.params_gen)
        a2_texts = [o.outputs[0].text.strip() for o in out_a2]

        # 4. Evaluate A2
        logger.info("Step 4: Evaluating A2")
        p_eval_2 = [PromptTemplates.format_eval(q, a) for q, a in zip(prompts, a2_texts)]
        out_e2 = self.llm.generate(p_eval_2, self.params_eval)
        scores_2 = [int(self._parse_json(o.outputs[0].text).get("score", 0)) for o in out_e2]

        # 5. Filter
        dataset = []
        for i in range(len(prompts)):
            diff = scores_2[i] - scores_1[i]
            if diff > threshold:
                dataset.append({
                    "prompt": prompts[i],
                    "chosen": a2_texts[i],
                    "rejected": a1_texts[i],
                    "score_chosen": scores_2[i],
                    "score_rejected": scores_1[i],
                    "critique": critiques_1[i]
                })

        logger.info(f"Filtering Complete. Accepted {len(dataset)} / {len(prompts)} pairs.")
        return dataset