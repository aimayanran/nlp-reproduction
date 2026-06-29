"""Profile KVzip: KV cache memory & prefill latency.
Note: Generation with SDPA fallback for varlen attention is very slow;
this script focuses on measurable metrics: KV cache size, peak memory, prefill time.
"""
import sys, torch, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "KVzip"))
MODEL_PATH = os.environ.get("KVZIP_MODEL", "Qwen/Qwen3-1.7B")

import transformers

LONG_CTX = (
    "The Eiffel Tower is located in Paris, France. It was completed in 1889 as the entrance arch to the 1889 World's Fair. "
    "It was designed by the engineer Gustave Eiffel. The tower is 330 meters tall and was the tallest structure in the world until 1930. "
    "It is made of wrought iron and weighs approximately 10,100 tonnes. "
    "The Great Wall of China is located in northern China. Its construction began in the 7th century BC and continued for over 2,000 years. "
    "It was built by various Chinese dynasties to protect against invasions. It stretches for 21,196 kilometers. "
    "It is the longest man-made structure in the world and a UNESCO World Heritage site. "
    "The Statue of Liberty is located in New York Harbor, USA. It was dedicated on October 28, 1886. "
    "It was a gift from France to the United States, designed by Frederic Auguste Bartholdi. "
    "The statue is 93 meters tall including its pedestal and is made of copper sheets. "
    "The Great Pyramid of Giza is located in Egypt. It was built around 2560 BC as a tomb for Pharaoh Khufu. "
    "It is the oldest of the Seven Wonders of the Ancient World and the only one still largely intact. "
    "Originally 146.6 meters tall, it was the tallest man-made structure for over 3,800 years. "
    "The Colosseum is located in Rome, Italy. It was built between 70-80 AD under Emperor Vespasian. "
    "It could hold 50,000 to 80,000 spectators and was used for gladiatorial contests and public spectacles. "
    "Machu Picchu is located in Peru. It was built around 1450 AD by the Inca emperor Pachacuti. "
    "It sits at 2,430 meters above sea level in the Andes Mountains. It was declared a UNESCO World Heritage site in 1983. "
    "The Taj Mahal is located in Agra, India. It was built between 1631 and 1648 by Emperor Shah Jahan. "
    "It is a white marble mausoleum built to house the tomb of his wife Mumtaz Mahal. "
    "It is considered one of the finest examples of Mughal architecture and a UNESCO World Heritage site. "
    "The Sydney Opera House is located in Sydney, Australia. It was designed by Danish architect Jorn Utzon. "
    "It was completed in 1973 and is one of the most distinctive buildings in the world. "
    "It is a UNESCO World Heritage site and hosts over 1,500 performances annually. "
    "The Christ the Redeemer statue is located in Rio de Janeiro, Brazil. It was completed in 1931. "
    "The statue stands 30 meters tall on a pedestal of 8 meters. It was built by Heitor da Silva Costa and sculpted by Paul Landowski. "
    "The Leaning Tower of Pisa is located in Pisa, Italy. Its construction began in 1173 and took 199 years. "
    "The tower began leaning during construction due to soft ground. It leans at an angle of about 3.97 degrees. "
    "The Petronas Towers are located in Kuala Lumpur, Malaysia. They were completed in 1998. "
    "They were the tallest buildings in the world from 1998 to 2004, standing at 451.9 meters. "
    "One World Trade Center is located in New York City, USA. It was completed in 2014. "
    "It stands at 541 meters tall and is the tallest building in the Western Hemisphere. "
)

QUERIES = [
    "Where is the Eiffel Tower and who designed it?",
    "Where is the Great Wall of China and how long is it?",
    "Where is the Statue of Liberty and when was it dedicated?",
    "Where is the Great Pyramid of Giza and who built it?",
    "Where is the Colosseum and when was it built?",
    "Where is the Sydney Opera House and when was it completed?",
    "Where is the Taj Mahal and who built it?",
    "Where is Machu Picchu and who built it?",
]

RATIOS = [1.0, 0.7, 0.5, 0.3]

Q = QUERIES[0]  # single query for comparison


def compute_baseline_kv_mem():
    """Compute theoretical KV cache size for baseline (no compression)."""
    # Qwen3-1.7B: 28 layers, 4 KV heads, head_dim=128, dtype=float16
    n_layers = 28
    n_kv_heads = 4
    head_dim = 128
    dtype_size = 2  # float16 = 2 bytes
    return lambda ctx_len: round(2 * n_layers * n_kv_heads * ctx_len * head_dim * dtype_size / 10**9, 2)


@torch.inference_mode()
def profile_baseline_generation():
    """Baseline generation metrics."""
    model_path = MODEL_PATH
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map='auto',
        attn_implementation='sdpa',
    )
    model.generation_config.eos_token_id = 151645
    model.generation_config.temperature = None
    model.generation_config.top_p = None

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    messages = [
        {"role": "system", "content": "Answer concisely.\n\n" + LONG_CTX},
        {"role": "user", "content": Q},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    n_input = inputs.input_ids.shape[1]

    # Warmup
    _ = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t0

    mem_peak = torch.cuda.max_memory_allocated() / 10**9
    n_output = out.shape[1] - n_input

    kv_mem = compute_baseline_kv_mem()(n_input)

    raw = tokenizer.decode(out[0][n_input:])
    idx = raw.rfind("</think>")
    answer = raw[idx+8:].strip().split("\n")[0].strip() if idx != -1 else "<no_answer>"

    print(f"  Input tokens: {n_input}")
    print(f"  Output tokens: {n_output}")
    print(f"  Generation time: {t_gen:.3f}s")
    print(f"  Time per token: {t_gen/n_output*1000:.1f}ms")
    print(f"  Peak GPU memory: {mem_peak:.2f} GB")
    print(f"  Theoretical KV cache: {kv_mem} GB")
    print(f"  Answer: {answer[:80]}")

    del model, tokenizer
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    return {
        "ratio": "baseline",
        "method": "Baseline (HF generate)",
        "input_tokens": n_input,
        "output_tokens": n_output,
        "gen_time": round(t_gen, 3),
        "ms_per_token": round(t_gen / n_output * 1000, 1),
        "peak_mem_gb": round(mem_peak, 2),
        "kv_mem_gb": kv_mem,
        "prefill_time": "-",
    }


@torch.inference_mode()
def profile_kvzip_memory(ratio):
    """Measure KVzip KV cache memory and prefill time for a given ratio."""
    import model.load as ml
    model_path = MODEL_PATH
    ml.get_model_id = lambda name: model_path

    from model import ModelKVzip
    kv_model = ModelKVzip("Qwen/Qwen3-1.7B")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    kv = kv_model.prefill(LONG_CTX, load_score=False, do_score=True)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    kv_mem_before = kv._mem()
    mem_after_prefill = round(torch.cuda.max_memory_allocated() / 10**9, 2)
    n_input = kv._seen_tokens

    if ratio < 1.0:
        t0 = time.perf_counter()
        kv.prune(ratio=ratio)
        torch.cuda.synchronize()
        t_prune = time.perf_counter() - t0
    else:
        t_prune = 0.0

    kv_mem_after = kv._mem()

    # Peak memory after everything
    torch.cuda.synchronize()
    mem_peak = round(torch.cuda.max_memory_allocated() / 10**9, 2)

    print(f"  Ratio: {ratio}")
    print(f"  Input tokens: {n_input}")
    print(f"  KV cache before: {kv_mem_before} GB")
    print(f"  KV cache after: {kv_mem_after} GB")
    print(f"  Compression: {kv_mem_before} -> {kv_mem_after} GB "
          f"({(1 - kv_mem_after/kv_mem_before)*100:.0f}% reduction)")
    print(f"  Prefill+score time: {t_prefill:.3f}s")
    if t_prune:
        print(f"  Prune time: {t_prune:.3f}s")
    print(f"  Peak GPU memory: {mem_peak:.2f} GB")

    del kv_model, kv
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    import gc; gc.collect()
    torch.cuda.empty_cache()

    return {
        "ratio": ratio,
        "method": f"KVzip ratio={ratio}",
        "input_tokens": n_input,
        "output_tokens": "-",
        "gen_time": "-",
        "ms_per_token": "-",
        "peak_mem_gb": mem_peak,
        "kv_mem_before_gb": kv_mem_before,
        "kv_mem_after_gb": kv_mem_after,
        "compression_pct": round((1 - kv_mem_after/kv_mem_before) * 100, 1),
        "prefill_time": round(t_prefill, 3),
        "kv_mem_gb": kv_mem_after,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--kvzip", action="store_true")
    parser.add_argument("--ratios", type=str, default="1.0,0.7,0.5,0.3")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    results = []

    if args.baseline or args.all:
        print("\n" + "=" * 65)
        print("Profile 1: Baseline (Standard HF Generate)")
        print("=" * 65)
        r = profile_baseline_generation()
        results.append(r)

    if args.kvzip or args.all:
        ratios = [float(x) for x in args.ratios.split(",")]
        for ratio in ratios:
            print("\n" + "=" * 65)
            print(f"Profile: KVzip ratio={ratio}")
            print("=" * 65)
            r = profile_kvzip_memory(ratio)
            results.append(r)

    if results:
        print("\n" + "=" * 65)
        print("SUMMARY")
        print("=" * 65)
        h = f"{'Method':<22} {'In':>5} {'KV(GB)':>8} {'Peak(GB)':>9} {'Prefill(s)':>10} {'Reduct%':>8}"
        print(h)
        print("-" * 65)
        for r in results:
            m = r["method"]
            kv = r.get("kv_mem_gb", "-")
            red = r.get("compression_pct", "-") if r.get("compression_pct") else "-"
            pf = str(r.get("prefill_time", "-"))
            print(f"{m:<22} {r['input_tokens']:>5} {str(kv):>8} {str(r['peak_mem_gb']):>9} "
                  f"{pf:>10} {str(red):>8}")
