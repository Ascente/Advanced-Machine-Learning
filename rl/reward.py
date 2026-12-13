"""Only strict GSM8K correctness earns reward. Keep EOS and reasoning tags."""
import numpy as np
import torch
import torch.distributed as dist
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from sft.verifier import score_chat


def grade(batch, rows, tokenizer, group_size):
    mask = batch["response_mask"]
    lengths = mask.sum(-1).tolist()
    ids = batch["responses"].tolist()
    scores = []
    for item, tokens, length in zip(rows, ids, lengths, strict=True):
        text = tokenizer.decode(tokens[:length], skip_special_tokens=False)
        result = score_chat(text, item["gold"])
        scores.append([result["strict_correct"], result["format_valid"],
                       tokens[length-1] != tokenizer.token_to_id("</s>"), length, item["index"]])
    # A question may straddle the rank boundary. Gather before normalizing.
    local = torch.tensor(scores, device=mask.device, dtype=torch.float32)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    reward, valid, truncated, length, index = torch.cat(gathered).cpu().T
    _, counts = index.unique(return_counts=True)
    if not (counts == group_size).all() or not (index.view(-1, group_size).std(1) == 0).all():
        raise ValueError("Invalid rollout groups")
    # Outcome rewards use one scalar per sequence, broadcast only to active tokens.
    advantage, _ = compute_grpo_outcome_advantage(
        reward[:, None], torch.ones_like(reward[:, None]), index.numpy().astype(np.int64))
    batch["advantages"] = advantage.chunk(dist.get_world_size())[dist.get_rank()].to(mask.device) * mask
    rate = reward.view(-1, group_size).mean(1)
    return dict(reward_mean=reward.mean().item(), format_valid_rate=valid.mean().item(),
                response_length=length.mean().item(), truncation_rate=truncated.mean().item(),
                all_wrong_rate=(rate == 0).float().mean().item(),
                all_correct_rate=(rate == 1).float().mean().item(),
                mixed_group_rate=((rate > 0) & (rate < 1)).float().mean().item())
