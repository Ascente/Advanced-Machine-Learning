"""Run or resume one GSM8K 4-shot baseline on a CUDA device."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tqdm import tqdm

from pretrain.model import ModelConfig, TransformerLM
from .generation import Decoder
from .chat import QUESTION, expand_base, save_tokenizer
from .gsm8k import chat_reference, clean_answer, prepare
from .verifier import score, score_chat, strict_answer


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def verify(decoder, smoke):
    # Check both prefill and cached decoding against the original model on train questions.
    prompts = smoke + [smoke[-1]] * (decoder.batch_size - len(smoke))
    lengths = torch.tensor(list(map(len, prompts)), device=decoder.device)
    width = max(map(len, prompts))
    ids = torch.tensor([p + [decoder.pad] * (width - len(p)) for p in prompts], device=decoder.device)
    logits = decoder.logits(ids, lengths, prefill=True)
    for step in range(4):
        for i, prompt in enumerate(smoke):
            reference = decoder.model(torch.tensor([prompt], device=decoder.device))[0, -1].float()
            similarity = torch.cosine_similarity(reference, logits[i].float(), dim=0).item()
            if similarity < 0.999:
                raise RuntimeError(f"KV cache check failed at step {step}: cosine={similarity}")
            print(f"Train check {i}, step {step}: cosine={similarity:.6f}, "
                  f"same top token={reference.argmax().item() == logits[i].argmax().item()}")
        token = decoder.greedy(logits)
        for i, prompt in enumerate(smoke):
            prompt.append(token[i].item())
        logits = decoder.logits(token[:, None], lengths, prefill=False)
        lengths.add_(1)


def summarize(rows):
    count = len(rows)
    summary = {"total": count}
    if "answer_correct" in rows[0]:
        summary["answer_correct"] = sum(row["answer_correct"] for row in rows)
        summary["answer_accuracy"] = summary["answer_correct"] / count
    for key in ("strict_correct", "flexible_correct", "format_valid"):
        summary[key] = sum(row[key] for row in rows)
    summary["strict_accuracy"] = summary["strict_correct"] / count
    summary["flexible_accuracy"] = summary["flexible_correct"] / count
    summary["format_valid_rate"] = summary["format_valid"] / count
    summary["mean_answer_tokens"] = sum(row["answer_tokens"] for row in rows) / count
    summary["length_limit_rate"] = sum(row["stop"] == "length" for row in rows) / count
    return summary


def evaluate(args):
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if args.chat:
        model, tokenizer = expand_base(saved)
        save_tokenizer(tokenizer)
    else:
        tokenizer = Tokenizer.from_str(saved["tokenizer_json"])
        model = TransformerLM(ModelConfig(**saved["model_config"]))
        model.load_state_dict(saved["model"], strict=True)
    model.cuda().eval()
    prefix, test, prompts, smoke = prepare(args.data_dir, tokenizer, model.config.context_length,
                                          args.max_new_tokens, chat=args.chat)
    settings = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": saved["step"],
        "checkpoint_mtime": args.checkpoint.stat().st_mtime_ns,
        "tokenizer_sha256": hashlib.sha256(saved["tokenizer_json"].encode()).hexdigest(),
        "data_dir": str(args.data_dir.resolve()), "split": "main/test", "size": len(test),
        "test_sha256": hashlib.sha256(json.dumps(test.to_dict(), sort_keys=True).encode()).hexdigest(),
        "prefix": prefix, "template": "Question: {question}\nAnswer:", "bos": True,
        "max_prompt_tokens": max(map(len, prompts)), "train_indices": [0, 1, 2, 3],
        "temperature": 0, "precision": "bf16", "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "protocol": "gsm8k-4shot-v1",
    }
    if args.chat:
        settings.update(protocol="hw2-chat-4shot-v1", template=QUESTION, vocab_size=model.config.vocab_size,
                        tokenizer_sha256=hashlib.sha256(tokenizer.to_str().encode()).hexdigest(),
                        stop_token_id=tokenizer.token_to_id("</s>"))
    grade = score_chat if args.chat else score
    del saved
    output = args.output_dir
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Evaluation configuration changed. Use a different output directory.")
    write_json(config_path, settings)
    decoder = Decoder(model, tokenizer, args.batch_size, chat=args.chat)
    smoke = smoke[:args.batch_size]
    verify(decoder, [p.copy() for p in smoke])
    print("Smoke generations:", decoder.generate(smoke, 12))
    results = output / "predictions.jsonl"
    rows = []
    if results.exists():
        with results.open("rb+") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    file.truncate(offset)
                    break
                row = json.loads(line)
                if row["index"] != len(rows) or row["question"] != test[len(rows)]["question"]:
                    raise ValueError("Unexpected prediction order")
                rows.append(row)
    # Replay the entire last batch after an interruption to preserve the batch layout.
    start = len(rows) // args.batch_size * args.batch_size
    with results.open("a") as file, tqdm(total=len(test), initial=len(rows), desc=output.name) as progress:
        while len(rows) < len(test):
            batch = prompts[start:start + args.batch_size]
            for i, (text, length, reason) in enumerate(decoder.generate(batch, args.max_new_tokens), start):
                if i < len(rows):
                    continue
                item = test[i]
                reference = chat_reference(item["answer"]) if args.chat else clean_answer(item["answer"])
                gold = strict_answer(item["answer"])
                row = {"index": i, "question": item["question"], "reference": reference,
                       "gold": gold, "output": text, "answer_tokens": length, "stop": reason,
                       **grade(text, gold)}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows.append(row)
                progress.update()
            file.flush()
            start += args.batch_size
    summary = summarize(rows)
    write_json(output / "summary.json", summary)
    print(output.name, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat", action="store_true", help="Use the HW2 vocabulary and dialogue format")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("/user-data/chaojh26/data/gsm8k"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Use a positive batch size and generation budget")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), torch.autocast("cuda", torch.bfloat16):
            evaluate(args)


if __name__ == "__main__":
    main()
