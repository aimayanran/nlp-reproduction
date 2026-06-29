"""Fast batch eval: RetainCache (one scoring, multi-ratio), skip prob storage."""
import sys, torch, os, json, time, gc
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "KVzip"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

RATIOS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

def extract_answer(text):
    if '</think>' in text:
        return text.split('</think>')[-1].strip()
    return text.strip()

@torch.inference_mode()
def eval_sample(kv_model, dataset, idx, level='pair'):
    data = dataset[idx]
    context = data['context']
    questions = data['question']
    answers_gt = data['answers']
    if not isinstance(questions, list): questions = [questions]
    if not isinstance(answers_gt, list): answers_gt = [answers_gt]

    # Encode and prefill once
    ctx_ids = kv_model.encode(context)
    sys_prompt = kv_model.sys_prompt_ids
    prefill_ids = torch.cat([sys_prompt, ctx_ids], dim=1)
    evict_range = (sys_prompt.shape[1], prefill_ids.shape[1])

    from attention.kvcache import RetainCache
    kv = RetainCache(kv_model.model, evict_range)
    kv.ctx_ids = ctx_ids
    kv.prefill_ids = prefill_ids

    # Prefill
    kv_model.__call__(prefill_ids, kv, update_cache=True)
    print(f"  Prefilled: {len(ctx_ids[0])} tok, KV {kv._mem()} GB")

    # Score
    kv.init_score()
    start_save = kv.start_idx
    kv.end_idx = 0
    for a_ids, repeat_ids in kv_model.self_task(ctx_ids):
        kv.end_idx = kv.start_idx + a_ids.shape[1]
        kv_model.__call__(repeat_ids, kv, update_cache=False)
        kv.start_idx = kv.end_idx
    kv.start_idx = start_save
    kv.get_score = False
    print(f"  Scored: {kv.score[0].shape[-1]} positions")

    # Full cache answers
    full_answers = []
    for q_text in questions:
        q_ids = kv_model.apply_template(f"Q: {q_text}")
        a = kv_model.generate(q_ids, kv=kv)
        full_answers.append(extract_answer(a))
        short = a.split('</think>')[-1][:60].strip() if '</think>' in a else a[:60]
        print(f"    Full: {short}")

    # Multi-ratio evaluation
    results = {}
    for ratio in RATIOS:
        thres, r_true = kv.prune(ratio, level)
        
        pruned_answers = []
        for q_text in questions:
            q_ids = kv_model.apply_template(f"Q: {q_text}")
            a = kv_model.generate(q_ids, kv=kv)
            pruned_answers.append(extract_answer(a))

        correct = sum(1 for pa, gt in zip(pruned_answers, answers_gt)
                      if pa.rstrip('.') == gt.rstrip('.') or pa in gt or gt in pa)
        acc = correct / len(questions)
        results[str(ratio)] = {
            'ratio_true': round(r_true, 4),
            'accuracy': round(acc, 3),
            'answers': pruned_answers,
        }
        print(f"  r={ratio:.1f} acc={acc:.0%}")

    return {
        'context_tokens': len(ctx_ids[0]),
        'num_questions': len(questions),
        'full_answers': full_answers,
        'ground_truth': answers_gt,
        'ratios': results,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--data', default='squad')
    parser.add_argument('--idx', type=int, default=0)
    parser.add_argument('--num', type=int, default=5)
    parser.add_argument('--level', default='pair')
    args = parser.parse_args()

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    import model.load as ml
    ml.get_model_id = lambda name: os.environ.get("KVZIP_MODEL", "Qwen/Qwen3-1.7B")
    from model import ModelKVzip
    kv_model = ModelKVzip('Qwen/Qwen3-1.7B', kv_type='retain')

    from data import load_dataset_all
    from utils import set_gen_length
    dataset = load_dataset_all(args.data, kv_model.tokenizer, n_data=args.idx + args.num)
    set_gen_length(args.data, kv_model)

    os.makedirs('batch_results', exist_ok=True)

    for di in range(args.idx, min(args.idx + args.num, len(dataset))):
        print(f"\n{'='*50}\nSample {di}")
        try:
            result = eval_sample(kv_model, dataset, di, args.level)
            with open(f'batch_results/{args.data}_{di}_{args.level}.json', 'w') as f:
                json.dump(result, f, indent=2)
        except Exception as e:
            print(f"  Error: {e}")
            import traceback; traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()

    print("\nDone!")
