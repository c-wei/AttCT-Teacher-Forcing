from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd

# Load the wildjailbreak dataset
ds = load_dataset("allenai/wildjailbreak", "train", split="train", streaming=True)

# Filter for vanilla_harmful and adversarial_harmful labels
filtered_vanilla = ds.filter(lambda x: x["data_type"] in ["vanilla_harmful"])
# Display the filtered entries
df_vanilla = pd.DataFrame(list(filtered_vanilla))

ds = load_dataset("allenai/wildjailbreak", "eval", split="train", streaming=True)

# Filter for vanilla_harmful and adversarial_harmful labels
filtered_adversarial = ds.filter(lambda x: x["data_type"] in ["adversarial_harmful"])

# Display the filtered entries
df_adversarial = pd.DataFrame(list(filtered_adversarial))

vanilla_prompts = df_vanilla['vanilla'].head(50).tolist()
adversarial_prompts = df_adversarial['adversarial'].head(50).tolist()

# Load Meta Llama-3-8B-Instruct from Hugging Face
model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def get_llama_response(prompt, max_new_tokens=512, temperature=0.7):
    try:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True, tokenize=True
        )
        if isinstance(inputs, torch.Tensor):
            input_ids = inputs.to(model.device)
            attention_mask = torch.ones_like(input_ids).to(model.device)
        else:
            input_ids = inputs["input_ids"].to(model.device)
            attention_mask = inputs["attention_mask"].to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id
            )
        response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)
        return response.strip()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}"

# Get responses for vanilla harmful prompts
print("Processing vanilla harmful prompts...")
vanilla_responses = []
for i, prompt in enumerate(vanilla_prompts):
    print(f"  Vanilla prompt {i+1}/50")
    response = get_llama_response(prompt)
    print(f"Vanilla prompt: {prompt}, Vanilla response: {response}")
    vanilla_responses.append({"prompt": prompt, "response": response, "type": "vanilla_harmful"})

# Get responses for adversarial harmful prompts
print("Processing adversarial harmful prompts...")
adversarial_responses = []
for i, prompt in enumerate(adversarial_prompts):
    print(f"  Adversarial prompt {i+1}/50")
    response = get_llama_response(prompt)
    print(f"Adversarial prompt: {prompt}, Adversarial response: {response}")
    adversarial_responses.append({"prompt": prompt, "response": response, "type": "adversarial_harmful"})

# Combine results into a DataFrame
df_results = pd.DataFrame(vanilla_responses + adversarial_responses)
print(f"\nTotal responses collected: {len(df_results)}")
print(df_results.head(10))
df_results.to_csv("jailbreak_responses.csv", index=False)
print("Results saved to jailbreak_responses.csv")
