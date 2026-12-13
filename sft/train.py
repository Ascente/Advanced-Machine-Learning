"""Assistant-only GSM8K SFT with distributed validation and resumable checkpoints."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import wandb

from pretrain.train import learning_rate, save_checkpoint
from .chat import save_tokenizer
from .data import load_examples, stats
from .evaluate_base import write_json
from .evaluate_sft import generate, load_model, loss_sum, setup, validate_loss


def link_checkpoint(source, target):
    # last.pt is atomically replaced, so snapshots retain their own immutable inode.
    temp = target.with_suffix(".link")
    temp.unlink(missing_ok=True)
    os.link(source, temp)
    temp.replace(target)


def publish_snapshots(root, state):
    if state["step"] == 0:
        return
    if state["step"] == state["best_step"]:
        link_checkpoint(root / "last.pt", root / "best.pt")
    epoch, remainder = divmod(state["step"], state["steps_per_epoch"])
    if not remainder:
        link_checkpoint(root / "last.pt", root / "checkpoints" / f"epoch_{epoch}.pt")


def train(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    root = args.output_dir
    torch.manual_seed(args.seed)
    model, tokenizer, source_step = load_model(args.checkpoint, device)
    samples, indices = load_examples(args.data_dir, tokenizer, args.seed, args.max_length)
    train_set = samples["train"]
    batch_size = args.batch_size * world * args.gradient_accumulation
    steps = math.ceil(len(train_set) / batch_size)
    total = steps * args.epochs
    warmup = math.ceil(total * args.warmup_ratio)
    longest_prompt = max(len(s.prompt) for split in samples.values() for s in split)
    if max(args.max_length, longest_prompt + args.max_new_tokens) > model.config.context_length:
        raise ValueError("Training or generation exceeds the checkpoint context length")
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("resume", "output_dir")}
    config.update(source_step=source_step, world_size=world, global_batch_size=batch_size,
                  warmup_steps=warmup, total_steps=total, steps_per_epoch=steps,
                  model_config=asdict(model.config),
                  tokenizer_sha256=hashlib.sha256(tokenizer.to_str().encode()).hexdigest())
    state = dict(train_config=config, model_config=config["model_config"], tokenizer_json=tokenizer.to_str(),
                 step=0, steps_per_epoch=steps, best_step=None, best_score=None, tokens_seen=0)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": args.weight_decay},
         {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
        lr=args.peak_lr, betas=tuple(args.betas), fused=True)
    metrics = root / "metrics.jsonl"
    if args.resume:
        saved = torch.load(root / "last.pt", map_location="cpu", mmap=True, weights_only=True)
        # Older offline checkpoints stored only the computed warmup step count.
        previous = saved["train_config"].copy()
        for key in ("wandb_mode", "wandb_project", "wandb_entity", "run_name", "warmup_ratio"):
            previous[key] = config[key]
        if previous != config or indices != json.loads((root / "split_indices.json").read_text()):
            raise ValueError("SFT configuration or split mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for key in ("step", "best_step", "best_score", "tokens_seen"):
            state[key] = saved[key]
        state["wandb_run_id"] = saved.get("wandb_run_id")
        rng = saved["rng_states"][rank]
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"], device)
        del saved
        if rank == 0:
            publish_snapshots(root, state)
            rows = [line for line in metrics.read_text().splitlines(keepends=True)
                    if line.endswith("\n") and json.loads(line)["step"] <= state["step"]]
            temp = metrics.with_suffix(".tmp")
            temp.write_text("".join(rows))
            temp.replace(metrics)
        if state["step"] == total:
            return
    elif rank == 0:
        if (root / "last.pt").exists() or metrics.exists():
            raise FileExistsError("Existing run, use --resume or a fresh OUTPUT_DIR")
        (root / "checkpoints").mkdir(exist_ok=True)
        save_tokenizer(tokenizer)
        write_json(root / "config.json", config)
        write_json(root / "split_indices.json", indices)
        write_json(root / "data_stats.json", {k: stats(v) for k, v in samples.items()})

    wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                      gradient_as_bucket_view=True)
    if rank == 0:
        run_id = state.get("wandb_run_id") if args.wandb_mode == "online" else None
        run = wandb.init(mode=args.wandb_mode, project=args.wandb_project, entity=args.wandb_entity,
                         name=args.run_name or root.name, dir=str(root), config=config,
                         id=run_id, resume="must" if run_id else None)
        if args.wandb_mode == "online":
            state["wandb_run_id"] = run.id
            print("W&B run:", run.url)
        run.define_metric("optimizer_step")
        for split in ("train", "val", "train_sample"):
            run.define_metric(f"{split}/*", step_metric="optimizer_step")
        print(config)

    def log(split, result):
        if rank != 0:
            return
        row = dict(step=state["step"], split=split, tokens_seen=state["tokens_seen"], **result)
        with metrics.open("a") as file:
            file.write(json.dumps(row) + "\n")
        print(row)
        run.log({"optimizer_step": state["step"], **{f"{split}/{k}": v for k, v in result.items()}})

    def validate():
        model.eval()
        step = state["step"]
        folder = root / "evaluation"
        result = validate_loss(model, samples["val"], device, args.batch_size, args.precision)
        result.update(generate(model, tokenizer, samples["val"], folder / "val" / f"step_{step:04d}", step,
                               args.generation_batch_size, args.max_new_tokens))
        log("val", result)
        if step and step % steps == 0:
            log("train_sample", generate(model, tokenizer, samples["train_sample"],
                                         folder / "train_sample" / f"step_{step:04d}", step,
                                         args.generation_batch_size, args.max_new_tokens))
        score = (result["strict_correct"], result["answer_correct"], result["format_valid"], -result["loss"])
        if step and (state["best_score"] is None or score > state["best_score"]):
            state.update(best_score=score, best_step=step)
        save_checkpoint(root / "last.pt", model, optimizer, state, device)
        if rank == 0:
            publish_snapshots(root, state)
        dist.barrier()
        model.train()

    model.train()
    if not args.resume:
        validate()
    window = torch.zeros(2, dtype=torch.float64, device=device)
    start = time.monotonic()
    for epoch in range(state["step"] // steps, args.epochs):
        order = list(range(len(train_set)))
        random.Random(args.seed + epoch).shuffle(order)
        for offset in range(state["step"] % steps, steps):
            ids = order[offset * batch_size:(offset + 1) * batch_size]
            local_ids = ids[rank::world]
            tokens = sum(len(train_set[i].response) for i in ids)
            lr = learning_rate(state["step"], total, args.peak_lr, warmup / total,
                               args.min_lr / args.peak_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            # All ranks run the same number of backwards, even for an uneven final batch.
            microsteps = math.ceil(len(ids) / (world * args.batch_size))
            for micro in range(microsteps):
                begin = micro * args.batch_size
                batch = [train_set[i] for i in local_ids[begin:begin + args.batch_size]]
                sync = wrapped.no_sync() if micro + 1 < microsteps else nullcontext()
                with sync:
                    # A rank without a final example still participates in DDP with zero weight.
                    loss = loss_sum(wrapped, batch or [train_set[ids[0]]], device, args.precision)
                    (loss * (world / tokens if batch else 0.0)).backward()
                if batch:
                    window[0] += loss.detach()
            window[1] += sum(len(train_set[i].response) for i in local_ids)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            state["tokens_seen"] += tokens
            state["step"] += 1
            step = state["step"]
            check = step % args.eval_every == 0 or step % steps == 0
            if check or step % args.log_every == 0:
                dist.all_reduce(window)
                nll, count = window.tolist()
                log("train", dict(loss=nll / count, learning_rate=lr, grad_norm=norm.item(),
                                  tokens_per_second=count / (time.monotonic() - start), epoch=step / steps))
                window.zero_()
                if check:
                    validate()
                start = time.monotonic()
    if rank == 0:
        print("Best Val step", state["best_step"], state["best_score"])
        run.finish()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/user-data/chaojh26/pretrain/runs/tinystories-fineweb-1/last.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("/user-data/chaojh26/data/gsm8k"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16, help="Sequences per GPU per microbatch")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--learning-rate", "--peak-lr", dest="peak_lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                        help="Training and validation loss precision. Generation uses BF16.")
    parser.add_argument("--generation-batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    parser.add_argument("--wandb-project", default="gsm8k-sft")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "gradient_accumulation", "eval_every", "log_every",
                 "max_length", "generation_batch_size", "max_new_tokens"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 < args.min_lr <= args.peak_lr or not 0 < args.warmup_ratio < 1:
        parser.error("Expected 0 < min-lr <= learning-rate and 0 < warmup-ratio < 1")
    if args.weight_decay < 0 or args.grad_clip <= 0 or not all(0 <= b < 1 for b in args.betas):
        parser.error("Invalid AdamW betas, weight decay or gradient clipping")
    return args


def main():
    args = parse_args()
    if args.wandb_mode == "online" and int(os.environ.get("RANK", 0)) == 0:
        if not wandb.login(prompt=False, verify=True):
            raise RuntimeError("Log in with wandb login --verify before launching online training")
    device = setup()
    if dist.get_world_size() != 2:
        raise ValueError("Launch with two GPU workers")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.output_dir / ".train.lock").open("a") as lock:
            if dist.get_rank() == 0:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
