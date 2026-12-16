"""Run once with /usr/bin/python -m rl.convert_checkpoint."""
import argparse
from pathlib import Path
import torch
from transformers import PreTrainedTokenizerFast
from sft.evaluate_sft import load_model
from .modeling import HFTransformerConfig, HFTransformerLM

ROOT = Path("/user-data/chaojh26")
SOURCE = ROOT / "sft/runs/gsm8k-sft-fineweb-1/best.pt"
MODEL = ROOT / "rl/models/gsm8k-sft-fineweb-1-hf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    net, tokenizer, step = load_model(args.checkpoint, "cpu")
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>",
                                 pad_token="<pad>", unk_token="<unk>", padding_side="left")
    assert hf.get_vocab() == tokenizer.get_vocab()
    config = HFTransformerConfig(architecture=vars(net.config), source=str(args.checkpoint.resolve()),
                         source_step=step, tie_word_embeddings=False, pad_token_id=hf.pad_token_id,
                         eos_token_id=hf.eos_token_id, bos_token_id=hf.bos_token_id)
    model = HFTransformerLM(config)
    model.net.load_state_dict(net.state_dict())
    model.save_pretrained(args.output)
    hf.save_pretrained(args.output)
    (args.output / "original.json").write_text(tokenizer.to_str())
    restored = HFTransformerLM.from_pretrained(args.output)
    assert all(torch.equal(w, restored.net.state_dict()[k]) for k, w in net.state_dict().items())
    with torch.no_grad():
        ids = torch.tensor([[3, 3, 1, 16000, 42, 16001], [1, 16000, 5, 6, 7, 16001]])
        actual = restored(ids, ids.ne(3)).logits
        for i, start in enumerate([2, 0]):
            expected = net(ids[i:i+1, start:])[0]
            expected[:, hf.pad_token_id] = -1e4
            torch.testing.assert_close(actual[i, start:], expected, atol=1e-4, rtol=1e-4)
    print("Weights, vocabulary and FP32 logits OK", step, args.output)


if __name__ == "__main__":
    main()
