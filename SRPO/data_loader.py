from datasets import load_dataset

def get_ultrafeedback_prompts(split="train", limit=100):
    dataset = load_dataset("openbmb/UltraFeedback", split=split)
    prompts = dataset.select(range(limit))['instruction']
    return prompts

if __name__ == "__main__":
    qs = get_ultrafeedback_prompts(limit=5)
    print(qs[0])