"""Assistant-only GSM8K SFT with distributed validation and resumable checkpoints."""

import argparse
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
    torch.manual_seed(42)
    model, tokenizer, source_step = load_model(args.checkpoint, device)
    samples, indices = load_examples(args.data_dir, tokenizer, 42)
    train_set = samples["train"]
    batch_size = 16 * world
    steps = math.ceil(len(train_set) / batch_size)
    total = steps * 5
    warmup = math.ceil(total * 0.05)
    config = dict(checkpoint=str(args.checkpoint.resolve()), source_step=source_step,
                  data_dir=str(args.data_dir.resolve()), seed=42, epochs=5, world_size=world,
                  batch_size=16, global_batch_size=batch_size, gradient_accumulation=1,
                  peak_lr=5e-5, min_lr=5e-6, warmup_steps=warmup, weight_decay=0.1,
                  betas=[0.9, 0.95], grad_clip=1.0, eval_every=50, log_every=10,
                  max_length=512, precision="bf16", generation_batch_size=32, max_new_tokens=320,
                  total_steps=total, steps_per_epoch=steps, model_config=asdict(model.config),
                  tokenizer_sha256=hashlib.sha256(tokenizer.to_str().encode()).hexdigest())
    state = dict(train_config=config, model_config=config["model_config"], tokenizer_json=tokenizer.to_str(),
                 step=0, steps_per_epoch=steps, best_step=None, best_score=None, tokens_seen=0)
    optimizer = torch.optim.AdamW(
        [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": config["weight_decay"]},
         {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}],
        lr=config["peak_lr"], betas=tuple(config["betas"]), fused=True)
    metrics = root / "metrics.jsonl"
    if args.resume:
        saved = torch.load(root / "last.pt", map_location="cpu", mmap=True, weights_only=True)
        if saved["train_config"] != config or indices != json.loads((root / "split_indices.json").read_text()):
            raise ValueError("SFT configuration or split mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for key in ("step", "best_step", "best_score", "tokens_seen"):
            state[key] = saved[key]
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
        run = wandb.init(mode="offline", project="gsm8k-sft", name=root.name, dir=str(root), config=config)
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
        result = validate_loss(model, samples["val"], device)
        result.update(generate(model, tokenizer, samples["val"], folder / "val" / f"step_{step:04d}", step))
        log("val", result)
        if step and step % steps == 0:
            log("train_sample", generate(model, tokenizer, samples["train_sample"],
                                         folder / "train_sample" / f"step_{step:04d}", step))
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
    for epoch in range(state["step"] // steps, config["epochs"]):
        order = list(range(len(train_set)))
        random.Random(config["seed"] + epoch).shuffle(order)
        for offset in range(state["step"] % steps, steps):
            ids = order[offset * batch_size:(offset + 1) * batch_size]
            batch = [train_set[i] for i in ids[rank::world]]
            tokens = sum(len(train_set[i].response) for i in ids)
            lr = learning_rate(state["step"], total, config["peak_lr"], warmup / total,
                               config["min_lr"] / config["peak_lr"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = loss_sum(wrapped, batch, device)
            # Every rank knows the full shuffled batch. DDP averages its gradients.
            (loss * (world / tokens)).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            window[0] += loss.detach()
            window[1] += sum(len(s.response) for s in batch)
            state["tokens_seen"] += tokens
            state["step"] += 1
            step = state["step"]
            check = step % config["eval_every"] == 0 or step % steps == 0
            if check or step % config["log_every"] == 0:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("/user-data/chaojh26/pretrain/runs/tinystories-fineweb-1/last.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("/user-data/chaojh26/data/gsm8k"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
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
