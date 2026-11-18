"""Load a trained BPE tokenizer and demonstrate encoding and decoding."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

if __package__:
    from .bpe import BPETokenizer, unicode_token
else:
    from bpe import BPETokenizer, unicode_token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="tinystories-bpe-16000",
                        help="Custom model directory or flexitok/bpe_fw_edu_16000")
    parser.add_argument("--text", default="Once upon a time, a little cat found a red ball.")
    args = parser.parse_args()

    raw = args.text.encode("utf-8")
    print(f"原文：{args.text!r}")
    print(f"字符数：{len(args.text)}；UTF-8 字节数：{len(raw)}")
    print(f"UTF-8 字节（十进制）：{list(raw)}")

    if args.model_dir == "flexitok/bpe_fw_edu_16000":
        model = Tokenizer.from_pretrained(args.model_dir)
        model.no_padding()
        model.no_truncation()
        normalized = model.normalizer.normalize_str(args.text) if model.normalizer else args.text
        print(f"归一化文本：{normalized!r}")
        print(f"预切分：{model.pre_tokenizer.pre_tokenize_str(normalized)}")
        print("参考分词器的 Rust 接口不提供内部逐步合并记录。")
        encoding = model.encode(args.text, add_special_tokens=False)
        ids = encoding.ids
        tokens = encoding.tokens
        decoded = model.decode(ids, skip_special_tokens=False)
    else:
        model_dir = Path(args.model_dir)
        if not model_dir.is_dir():
            model_dir = Path(__file__).resolve().parent / model_dir
        model = BPETokenizer.load(model_dir)
        print(f"预切分：{[piece.decode('utf-8') for piece in model.pretokenize(args.text)]}")
        token_steps = []
        id_steps = []
        piece_number = 0

        def print_trace(event):
            nonlocal piece_number
            current_ids = event["ids"]
            current_tokens = [unicode_token(model.vocab[token_id]) for token_id in current_ids]
            if event["stage"] == "start":
                piece_number += 1
                print(f"\n片段 {piece_number}：{event['piece'].decode('utf-8')!r}")
                token_steps.clear()
                id_steps.clear()
            if event["stage"] in {"start", "merge"}:
                token_steps.append(str(current_tokens))
                id_steps.append(str(list(current_ids)))
            else:
                print(" -> ".join(token_steps))
                print(" -> ".join(id_steps))

        ids = model.encode(args.text, trace=print_trace)
        tokens = [unicode_token(model.vocab[token_id]) for token_id in ids]
        decoded = model.decode(ids)
    print("\n最终结果：")
    print(json.dumps({
        "text": args.text,
        "token_count": len(ids),
        "tokens": tokens,
        "ids": ids,
        "decoded": decoded,
        "is_match": decoded == args.text,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
