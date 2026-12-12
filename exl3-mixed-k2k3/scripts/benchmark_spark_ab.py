#!/usr/bin/env python3
"""Paired single-Spark decode and cold TTFT measurements. Stop serving first."""
import argparse
import gc
import hashlib
import json
import os
import statistics
import time
import uuid
from pathlib import Path

from serve_exl3 import format_glm53_chat, load_eos_ids


def edit_prompt():
    fields = ("name email role alias phone street city county state postcode country "
              "company title team division supervisor region timezone")
    src = "".join(
        f'def read_{k}(row: dict) -> str:\n    return str(row.get("{k}", "")).strip()\n\n'
        for k in fields.split()
    )
    return ("Edit the following Python module. Rename read_city to read_town and read_title "
            "to read_job_title. Preserve all other bytes. Return the entire updated module, "
            "no commentary.\n```python\n" + src + "```")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, help="Four preformatted JSON prompts")
    parser.add_argument("--suite", choices=["all", "decode", "cold", "edit"], default="all")
    parser.add_argument("--order", default="candidate,control")
    parser.add_argument("--candidate-chunk-size", type=int, default=6144)
    args = parser.parse_args()
    modes = args.order.split(",")
    if set(modes) - {"candidate", "control", "chunk_only"}:
        parser.error("Choose candidate, control or chunk_only")
    if args.suite in ("all", "decode") and not args.prompts:
        parser.error("--prompts is required for decode")

    import torch
    from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.generator.sampler import ArgmaxSampler, ComboSampler

    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    cfg = Config.from_directory(args.model)
    tok = Tokenizer.from_config(cfg)
    eos = load_eos_ids(args.model, tok)
    print(json.dumps({"extension": Path(ext.__file__).name, "gpu": torch.cuda.get_device_name()}))

    def load(name):
        model = Model.from_config(cfg, component=name)
        cache = None
        if name != "vision":
            cache = Cache(model, max_num_tokens=36864, max_batch_size=4, max_history=17)
        model.load(progressbar=False)
        return model, cache

    model, cache = load("text")
    mtp, draft_cache = load("mtp")
    vision, _ = load("vision")  # Keep the FP16 tower resident in both arms.

    def enc(text):
        return tok.encode(text, encode_special_tokens=True)

    def chat(text):
        return enc(format_glm53_chat([dict(role="user", content=text)], enable_thinking=False)[0])

    def run(tag, ids, count, sampled=False, stop=False):
        sampler = ComboSampler(temperature=1., top_p=.95, top_k=0) if sampled else ArgmaxSampler()
        job = Job(input_ids=ids, max_new_tokens=count, seed=42, sampler=sampler,
                  stop_conditions=eos if stop else [])
        tokens = []
        first = result = None
        hybrid = gen.hybrid_rounds
        torch.cuda.synchronize()
        start = time.perf_counter()
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for event in gen.iterate():
                if "error" in event:
                    raise RuntimeError(event["error"])
                if event.get("stage") != "streaming":
                    continue
                ids_out = event.get("token_ids")
                if ids_out is not None:
                    tokens.extend(ids_out.reshape(-1).tolist())
                    if first is None:
                        first = time.perf_counter()
                if event.get("eos"):
                    result = event
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert first is not None and result is not None
        n = result["new_tokens"]
        assert stop or n == count
        ttft = first - start
        cached = result["cached_tokens"]
        row = dict(mode=mode, tag=tag, prompt=ids.shape[1], cached=cached,
                   ttft_s=ttft, wall_s=elapsed, tokens=n, decode_tps=n / result["time_generate"],
                   hybrid_rounds=gen.hybrid_rounds - hybrid,
                   accepted=result["accepted_draft_tokens"],
                   rejected=result["rejected_draft_tokens"],
                   token_hash=hashlib.sha256(str(tokens).encode()).hexdigest()[:16])
        if tag.startswith("cold"):
            assert cached == 0, "Invalid cold run"
            row["prefill_tps"] = ids.shape[1] / ttft
        print(json.dumps(row), flush=True)
        return result["full_completion"], row["decode_tps"]

    def needle(n):
        key = f"SPARK-AUDIT-{n}-8421"
        head = enc("[gMASK]<sop><|user|>Archive " + uuid.uuid4().hex + "\nRead these records.\n")
        tail = enc("\nWhat is the exact audit passphrase? Return only the passphrase."
                   "<|assistant|><think></think>")
        mid = enc("\nThe audit passphrase is " + key + ". Remember this passphrase.\n")
        filler = enc("Routine log entry. The delivery arrived on time. No further action is required.\n")
        filler = filler.repeat(1, n // filler.size(1) + 1)
        pad = n - head.size(1) - mid.size(1) - tail.size(1)
        ids = torch.cat((head, filler[:, :pad//2], mid, filler[:, :pad-pad//2], tail), 1)
        assert ids.size(1) == n
        answer, _ = run(f"cold-{n}", ids, 32, stop=True)
        assert answer.strip() == key
        if n in (8192, 16384):
            more = enc(answer + "<|user|>Repeat that same passphrase.<|assistant|><think></think>")
            answer, _ = run(f"turn2-{n}", torch.cat((ids, more), 1), 32, stop=True)
            assert answer.strip() == key

    for mode in modes:
        os.environ["EXL3_HC_PREFILL_MR"] = "1" if mode == "candidate" else "0"
        gc.collect()
        torch.cuda.empty_cache()
        gen = Generator(
            model=model, cache=cache, tokenizer=tok, max_batch_size=4,
            max_chunk_size=4096 if mode == "control" else args.candidate_chunk_size, draft_model=mtp,
            draft_cache=draft_cache, num_draft_tokens=3, hybrid_draft_tokens=4,
            adaptive_hybrid_tokens=15 if mode == "candidate" else 0,
            dynamic_draft_tokens=True, draft_confidence=.4, draft_max_rows=16,
            sparse_draft_head=2048, recurrent_cache_size=1024**3, show_embeddings=False,
        )
        # Both arms start with the same saved profile and discard local updates.
        gen.sparse_head.profile_path = None
        run("warm", chat("Say OK."), 16, stop=True)
        if args.suite in ("all", "decode"):
            prompts = json.loads(args.prompts.read_text())
            assert [x["category"] for x in prompts] == ["code", "math", "prose", "structured"]
            for sampled in (False, True):
                rates = [run(x["category"], enc(x["prompt"]), 400, sampled)[1] for x in prompts]
                print(json.dumps(dict(mode=mode, sampled=sampled, mean4=statistics.mean(rates))))
                if not sampled:
                    run("edit", chat(edit_prompt()), 384)
        if args.suite == "edit":
            ids = chat(edit_prompt())
            answer, _ = run("edit-one", ids, 600, stop=True)
            assert "def read_town(" in answer and "def read_job_title(" in answer
            follow = enc(answer + "<|user|>Now rename read_phone to read_mobile. Return the entire "
                         "updated module, unchanged otherwise, no commentary.<|assistant|><think></think>")
            result, _ = run("edit-two", torch.cat((ids, follow), 1), 600, stop=True)
            assert result.strip() == answer.strip().replace("read_phone", "read_mobile")
        if args.suite in ("all", "cold"):
            for n in (1024, 4096, 8192, 16384, 32768):
                needle(n)
        gen.close()
        del gen


if __name__ == "__main__":
    main()

