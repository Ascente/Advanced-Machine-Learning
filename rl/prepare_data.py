"""Run once with /usr/bin/python -m rl.prepare_data, after conversion."""
import argparse
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from sft.chat import QUESTION
from sft.data import load_examples
from .convert_checkpoint import ROOT, MODEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--input", type=Path, default=ROOT / "data/gsm8k")
    parser.add_argument("--output", type=Path, default=ROOT / "rl/data")
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    source = Path(config["source"]).parent
    tokenizer = Tokenizer.from_file(str(args.model / "original.json"))
    hf = PreTrainedTokenizerFast.from_pretrained(args.model)
    splits, indices = load_examples(args.input, tokenizer, 42)
    if indices != json.loads((source / "split_indices.json").read_text()):
        raise ValueError("GSM8K split differs from SFT")
    args.output.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val", "test"):
        rows = []
        for s in splits[split]:
            prompt = QUESTION.format(question=s.question)
            assert hf.encode(prompt, add_special_tokens=False) == s.prompt
            rows.append(dict(index=s.index, question=s.question, reference=s.reference,
                             prompt=s.prompt, gold=s.gold, data_source="gsm8k",
                             reward_model={"style": "rule", "ground_truth": s.gold}))
        pq.write_table(pa.Table.from_pylist(rows), args.output / f"{split}.parquet")
        print(split, len(rows), "max prompt", max(len(r["prompt"]) for r in rows))


if __name__ == "__main__":
    main()
