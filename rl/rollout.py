"""verl HF rollout with the original model's CUDA graph KV cache."""
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from verl import DataProto
from verl.workers.rollout.hf_rollout import HFRollout
from sft.generation import Decoder
from .reward import grade


class Sampler(Decoder):
    def __init__(self, model, pad, eos, size, temperature):
        super().__init__(model, model.tokenizer, size, chat=True)
        assert (self.pad, self.eos) == (pad, eos)
        self.temperature = temperature

    def greedy(self, logits):
        if not self.temperature:
            return super().greedy(logits)
        # Exponential race samples a categorical without synchronizing the GPU.
        scores = logits.float() / self.temperature
        scores[:, self.pad] = -torch.inf
        return (scores - torch.empty_like(scores).exponential_().log_()).argmax(-1)

    def trim(self, ids):
        return ids[:ids.index(self.eos)+1] if self.eos in ids else ids


def rollout(model, tokenizer, questions, args, device):
    world = dist.get_world_size()
    size = len(questions) * args.group_size // world
    start = dist.get_rank() * size
    rows = [questions[i // args.group_size] for i in range(start, start + size)]
    pad, eos = tokenizer.token_to_id("<pad>"), tokenizer.token_to_id("</s>")
    width = max(len(q["prompt"]) for q in questions)
    inputs = torch.tensor([[pad] * (width - len(q["prompt"])) + q["prompt"] for q in rows], device=device)
    mask = inputs.ne(pad).long()
    prompts = DataProto.from_dict(
        tensors=dict(input_ids=inputs, attention_mask=mask, position_ids=(mask.cumsum(1)-1).clamp_min(0)),
        meta_info=dict(eos_token_id=eos, pad_token_id=pad))
    # Expand exactly once above, never again in HFRollout.
    config = OmegaConf.create(dict(n=1, temperature=args.temperature, top_p=args.top_p, top_k=0,
                                   response_length=args.max_new_tokens, do_sample=True))
    data = HFRollout(model, config).generate_sequences(prompts)
    data.meta_info.update(temperature=args.temperature, micro_batch_size=args.micro_batch_size,
                          use_dynamic_bsz=False)
    data.batch["response_mask"] = data.batch["attention_mask"][:, width:].contiguous()
    stats = grade(data.batch, rows, tokenizer, args.group_size)
    return data, stats
