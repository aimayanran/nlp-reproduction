"""Profile KVzip with long context (10K+ tokens) using flash-attn."""
import sys, torch, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "KVzip"))

CTX_BLOCK = (
    "The Eiffel Tower is located in Paris, France. It was completed in 1889. "
    "The Great Wall of China is located in northern China. Its construction began in the 7th century BC. "
    "The Statue of Liberty is located in New York Harbor, USA. It was dedicated in 1886. "
    "The Great Pyramid of Giza is located in Egypt. It was built around 2560 BC. "
    "The Colosseum is located in Rome, Italy. It was built between 70-80 AD. "
    "Machu Picchu is located in Peru. It was built around 1450 AD. "
    "The Taj Mahal is located in Agra, India. It was built between 1631 and 1648. "
    "The Sydney Opera House is located in Sydney, Australia. It was completed in 1973. "
    "Christ the Redeemer is located in Rio de Janeiro, Brazil. It was completed in 1931. "
    "The Leaning Tower of Pisa is located in Pisa, Italy. Its construction began in 1173. "
    "The Petronas Towers are located in Kuala Lumpur, Malaysia. They were completed in 1998. "
    "One World Trade Center is located in New York City, USA. It was completed in 2014. "
    "The Burj Khalifa is located in Dubai, UAE. It was completed in 2010. "
    "The Golden Gate Bridge is located in San Francisco, USA. It was completed in 1937. "
    "The Sagrada Familia is located in Barcelona, Spain. Construction began in 1882. "
)


@torch.inference_mode()
def profile_long(target_tokens=5000):
    import model.load as ml
    model_path = os.environ.get("KVZIP_MODEL", "Qwen/Qwen3-1.7B")
    ml.get_model_id = lambda name: model_path

    from model import ModelKVzip
    kv_model = ModelKVzip("Qwen/Qwen3-1.7B")
    print(f"  Attn: {kv_model.model.config._attn_implementation}")

    repeats = max(1, target_tokens // 100)
    long_ctx = CTX_BLOCK * repeats

    # Single prefill + scoring
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    kv = kv_model.prefill(long_ctx, load_score=False, do_score=True)
    torch.cuda.synchronize()
    t_total = time.perf_counter() - t0

    n_tokens = kv._seen_tokens
    kv_mem_full = kv._mem()
    mem_peak = torch.cuda.max_memory_allocated() / 10**9

    print(f"\n  Tokens: {n_tokens}")
    print(f"  KV cache (full): {kv_mem_full} GB")
    print(f"  Prefill+score: {t_total:.1f}s")
    print(f"  Peak memory: {mem_peak:.2f} GB")

    # Test each ratio with a fresh prefill+score
    for ratio in [0.7, 0.5, 0.3, 0.1]:
        torch.cuda.empty_cache()
        kv2 = kv_model.prefill(long_ctx, load_score=False, do_score=True)
        kv_before = kv2._mem()
        t0 = time.perf_counter()
        thres, r_ = kv2.prune(ratio=ratio)
        torch.cuda.synchronize()
        t_prune = time.perf_counter() - t0
        kv_after = kv2._mem()

        n_evicted = int((1 - r_) * kv2.ctx_len) if hasattr(kv2, 'ctx_len') else 0

        # Answer quality check
        out = kv_model.generate("Where is the Eiffel Tower?", kv=kv2, update_cache=False)
        idx = out.rfind("</think>")
        answer = out[idx+8:].strip().split("\n")[0].strip() if idx != -1 else "<no_answer>"
        correct = "Paris" in answer

        print(f"\n  ratio={ratio:.1f} (actual={r_:.2f}, evict {n_evicted} pairs):")
        print(f"    KV: {kv_before:.2f} -> {kv_after:.2f} GB "
              f"(saved {kv_before-kv_after:.2f} GB, "
              f"{(1-kv_after/kv_before)*100:.0f}%)")
        print(f"    Prune: {t_prune:.3f}s | Answer: {'✓' if correct else '✗'} {answer[:60]}")

        del kv2
        torch.cuda.empty_cache()

    del kv_model, kv
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=5000)
    args = parser.parse_args()

    print("=" * 60)
    print(f"Long Context Profile (~{args.tokens} tokens)")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    print("=" * 60)
    profile_long(args.tokens)
