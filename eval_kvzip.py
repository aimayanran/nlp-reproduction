import sys, torch, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "KVzip"))

model_path = os.environ.get("KVZIP_MODEL", "Qwen/Qwen3-1.7B")
import model.load as ml
ml.get_model_id = lambda name: model_path

from model import ModelKVzip
kv_model = ModelKVzip("Qwen/Qwen3-1.7B")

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

kv = kv_model.prefill(context, load_score=False, do_score=True)
print(f"KV before: {kv._seen_tokens} tokens")
kv.prune(ratio=0.3)
print(f"KV after: pruned")

for q in queries:
    output = kv_model.generate(q, kv=kv, update_cache=False)
    idx = output.rfind("</think>")
    answer = output[idx+8:].strip().split("\n")[0].strip() if idx != -1 else "<no_answer>"
    print(f"Q: {q} | A: {answer[:100]}")
