"""Two-GPU GRPO. torchrun owns dispatch, verl owns rollout, advantages and PPO."""
import argparse
import json
import math
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from verl.trainer.ppo.core_algos import kl_penalty
from verl.workers.actor.dp_actor import DataParallelPPOActor

from sft.evaluate_base import write_json
from sft.evaluate_sft import generate, setup
from .evaluate import split
from .modeling import HFTransformerLM
from .rollout import rollout


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data-dir", "output-dir", "pretrain-data", "wandb-project", "wandb-mode"):
        p.add_argument("--"+key, required=True)
    for key in ("epochs", "prompt-batch-size", "group-size", "ppo-epochs", "micro-batch-size",
                "max-new-tokens", "generation-batch-size", "eval-every", "save-every", "seed"):
        p.add_argument("--"+key, type=int, required=True)
    for key in ("temperature", "top-p", "learning-rate", "warmup-ratio", "weight-decay", "grad-clip",
                "clip-ratio", "kl-coef"):
        p.add_argument("--"+key, type=float, required=True)
    p.add_argument("--min-lr", type=float, help="Cosine decay floor after warmup. Omit to keep LR constant.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, help="Limit the run for a smoke test")
    p.add_argument("--val-limit", type=int, help="Use a smaller validation set for smoke tests only")
    p.add_argument("--preflight", action="store_true", help="Sample 128 questions without updating")
    args = p.parse_args()
    if args.min_lr is None:
        args.min_lr = args.learning_rate
    if not 0 <= args.min_lr <= args.learning_rate or not 0 <= args.warmup_ratio < 1:
        p.error("Expected 0 <= min_lr <= learning_rate and 0 <= warmup_ratio < 1")
    return args


def learning_rate_at(update, total, warmup, peak, minimum):
    """One-based optimizer updates, including both PPO passes per rollout."""
    if update <= warmup:
        return peak * (update / warmup)
    progress = (update - warmup) / (total - warmup)
    return minimum + (peak - minimum) * 0.5 * (1 + math.cos(math.pi * progress))


def worker(args, module, local_size, optimizer=None):
    config = OmegaConf.create(dict(
        use_remove_padding=False, use_torch_compile=False, use_dynamic_bsz=False,
        ulysses_sequence_parallel_size=1, entropy_from_logits_with_chunking=False,
        entropy_checkpointing=False, entropy_coeff=0.0, grad_clip=args.grad_clip,
        ppo_mini_batch_size=local_size, ppo_micro_batch_size_per_gpu=args.micro_batch_size,
        ppo_epochs=args.ppo_epochs, policy_loss=dict(loss_mode="vanilla"),
        loss_agg_mode="seq-mean-token-mean", clip_ratio=args.clip_ratio,
        clip_ratio_low=None, clip_ratio_high=None, use_kl_loss=True,
        kl_loss_type="low_var_kl", kl_loss_coef=args.kl_coef))
    return DataParallelPPOActor(config, module, optimizer)


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def validate(model, tokenizer, samples, run, step, args):
    with FSDP.summon_full_params(model, writeback=False):
        model.eval()
        result = generate(model.module.net, tokenizer, samples, run / "val" / str(step), step,
                          args.generation_batch_size, args.max_new_tokens)
    return {"val/"+k: result[k] for k in ("strict_accuracy", "flexible_accuracy", "format_valid_rate",
                                         "mean_answer_tokens", "length_limit_rate")}


def checkpoint(model, optimizer, run, step, best, improved, tokenizer, run_id):
    rank = dist.get_rank()
    folder = run / "checkpoints" / str(step)
    folder.mkdir(parents=True, exist_ok=True)
    save(dict(optimizer=optimizer.state_dict(), rng=torch.cuda.get_rng_state(),
              cpu_rng=torch.get_rng_state()), folder / f"rank{rank}.pt")
    with FSDP.summon_full_params(model, writeback=False, rank0_only=True):
        if rank == 0:
            net = model.module.net
            weights = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            saved = dict(model=weights, model_config=vars(net.config), tokenizer_json=tokenizer.to_str(),
                         step=step, best=best, run_id=run_id)
            save(saved, folder / "model.pt")
            if improved:
                save(saved, run / "best.pt")
            save(saved, run / "last.pt")
    dist.barrier()


def update(data, actor, reference, device):
    b = data.batch
    old, entropy = actor.compute_log_prob(data, calculate_entropy=True)
    ref, _ = reference.compute_log_prob(data)
    b["old_log_probs"], b["ref_log_prob"] = old, ref
    mask = b["response_mask"]
    def mean(x):
        return ((x.float() * mask).sum(1) / mask.sum(1)).mean()
    kl = mean(kl_penalty(old.float(), ref.float(), "low_var_kl"))
    metrics = actor.update_policy(data)
    values = dict(kl_to_sft=kl.item(), entropy=mean(entropy).item())
    for name, key in [("policy_loss", "pg_loss"), ("clip_fraction", "pg_clipfrac"),
                      ("grad_norm", "grad_norm"), ("ppo_kl", "ppo_kl")]:
        items = metrics["actor/"+key]
        values[name] = sum(items) / len(items)
    tensor = torch.tensor(list(values.values()), device=device)
    dist.all_reduce(tensor)
    if not torch.isfinite(tensor).all():
        raise FloatingPointError(values)
    return dict(zip(values, (tensor / dist.get_world_size()).tolist()))


def main():
    args = parse()
    device = setup()
    rank, world = dist.get_rank(), dist.get_world_size()
    run = Path(args.output_dir)
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    tokenizer = Tokenizer.from_file(str(Path(args.model)/"original.json"))
    train = pq.read_table(Path(args.data_dir)/"train.parquet").to_pylist()
    val = split(args.data_dir, "val")[:args.val_limit]
    batch = args.prompt_batch_size
    local_size, rem = divmod(batch * args.group_size, world)
    if rem or local_size % args.micro_batch_size or len(train) % batch or args.group_size < 2:
        raise ValueError("Use full prompt groups and equal microbatches per rank")
    if args.top_p != 1 or args.temperature <= 0 or args.max_new_tokens < 1:
        raise ValueError("Expected full-distribution sampling at positive temperature")
    schedule = []
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        schedule.extend(order[i:i+batch] for i in range(0, len(order), batch))
    total = len(schedule)
    limit = args.max_steps or total
    if not 1 <= limit <= total:
        raise ValueError("Invalid step limit")
    model = HFTransformerLM.from_pretrained(args.model)
    source = Path(model.config.source)
    if max(len(q["prompt"]) for q in train) + args.max_new_tokens > model.net.config.context_length:
        raise ValueError("Response would exceed model context")
    model.net.tokenizer = tokenizer
    cfg = {**vars(args), "world_size": world, "total_steps": total, "checkpoint": str(source),
           "source_step": model.config.source_step, "precision": "bf16"}
    last = run / "last.pt"
    start, best, run_id = 0, None, None
    if args.resume:
        prev = json.loads((run/"config.json").read_text())
        prev.setdefault("min_lr", prev["learning_rate"])  # Earlier runs used constant LR.
        for key in cfg.keys() - {"resume", "max_steps", "wandb_mode"}:
            if cfg[key] != prev[key]:
                raise ValueError(f"Resume config mismatch: {key}")
        state = torch.load(last, map_location="cpu", weights_only=True, mmap=True)
        start, best, run_id = state["step"], state["best"], state["run_id"]
        model.net.load_state_dict(state["model"])
        del state
    elif last.exists():
        raise FileExistsError(f"{last} exists. Pass --resume or set OUTPUT_DIR")
    model = FSDP(model, device_id=device, use_orig_params=True)
    if args.preflight:
        validate(model, tokenizer, val, run, 0, args)
        totals = {}
        for i in range(0, 128, 16):
            _, stats = rollout(model, tokenizer, [train[j] for j in order[i:i+16]], args, device)
            for k, value in stats.items():
                totals[k] = totals.get(k, 0) + value / 8
        if rank == 0:
            print(totals)
            write_json(run / "preflight.json", totals)
        dist.destroy_process_group()
        return
    reference = worker(args, HFTransformerLM.from_pretrained(args.model).to(device).requires_grad_(False), local_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    actor = worker(args, model, local_size, optimizer)
    if args.resume:
        state = torch.load(run / "checkpoints" / str(start) / f"rank{rank}.pt",
                           map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"])
        torch.set_rng_state(state["cpu_rng"])
        del state
    logger = None
    if rank == 0:
        write_json(run / "config.json", cfg)
        if args.wandb_mode != "disabled":
            import wandb
            logger = wandb.init(project=args.wandb_project, name=run.name, dir=str(run), config=cfg,
                                mode=args.wandb_mode, id=run_id, resume="allow")
            run_id = logger.id

    def log(step, values):
        if rank == 0:
            row = dict(step=step, optimizer_step=step*args.ppo_epochs, **values)
            print(json.dumps(row), flush=True)
            with (run/"metrics.jsonl").open("a") as f:
                f.write(json.dumps(row)+"\n")
            if logger:
                logger.log(row, step=step)

    if not start:
        log(0, validate(model, tokenizer, val, run, 0, args))
    total_updates = total * args.ppo_epochs
    warmup = math.ceil(total_updates * args.warmup_ratio)
    updates = start * args.ppo_epochs

    def set_lr(opt, *unused):
        nonlocal updates
        updates += 1
        opt.param_groups[0]["lr"] = learning_rate_at(
            updates, total_updates, warmup, args.learning_rate, args.min_lr)

    optimizer.register_step_pre_hook(set_lr)
    for step in range(start+1, limit+1):
        questions = [train[i] for i in schedule[step-1]]
        data, stats = rollout(model, tokenizer, questions, args, device)
        stats.update(update(data, actor, reference, device))
        stats["lr"] = optimizer.param_groups[0]["lr"]
        metrics = {"train/"+k: v for k, v in stats.items()}
        improved = False
        if step % args.eval_every == 0 or step == limit:
            metrics.update(validate(model, tokenizer, val, run, step, args))
            score = (metrics["val/strict_accuracy"], metrics["val/format_valid_rate"], -stats["kl_to_sft"])
            improved = best is None or score > best
            if improved:
                best = score
        log(step, metrics)
        if improved or step % args.save_every == 0 or step == limit:
            checkpoint(model, optimizer, run, step, best, improved, tokenizer, run_id)
    if logger:
        logger.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
