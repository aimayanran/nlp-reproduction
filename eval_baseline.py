import torch, os
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = os.environ.get("KVZIP_MODEL", "Qwen/Qwen3-1.7B")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype=torch.float16, device_map='auto',
    attn_implementation='sdpa',
)
model.generation_config.eos_token_id = 151645

context = ("The Eiffel Tower is located in Paris, France. It was completed in 1889. "
           "The Great Wall of China is located in China. Its construction began in the 7th century BC. "
           "The Statue of Liberty is located in New York, USA. It was dedicated in 1886. "
           "The Great Pyramid of Giza is located in Egypt. It was built around 2560 BC.")

queries = [
    "Where is the Eiffel Tower?",
    "Where is the Great Wall of China?",
    "Where is the Statue of Liberty?",
    "When was the Eiffel Tower completed?",
    "When was the Statue of Liberty dedicated?",
]

for q in queries:
    torch.cuda.empty_cache()
    messages = [
        {"role": "system", "content": "Answer concisely.\n\n" + context},
        {"role": "user", "content": q},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:])
    # Extract answer after </think>
    idx = raw.rfind("</think>")
    answer = raw[idx+8:].strip().split("\n")[0].strip() if idx != -1 else "<no_answer>"
    print(f"Q: {q} | A: {answer[:100]}")
