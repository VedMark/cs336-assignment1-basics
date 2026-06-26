import argparse
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch
import wandb
import wandb.util
import yaml

from tests import adapters


def load_memmap(path: str, dtype: str) -> np.ndarray:
    return np.memmap(path, dtype=np.dtype(dtype), mode="r")


@torch.no_grad()
def compute_grad_norms(model: torch.nn.Module) -> dict[str, float]:
    """Computes L2 norm of each parameter's gradient plus the global gradient norm."""
    norms: dict[str, float] = {}
    total_sq = 0.0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        norm = param.grad.detach().norm(2).item()
        norms[f"grad_norm/{name}"] = norm
        total_sq += norm * norm
    norms["grad_norm/global"] = total_sq ** 0.5
    return norms


@torch.no_grad()
def compute_weight_norms(model: torch.nn.Module) -> dict[str, float]:
    """Computes L2 norm of each parameter tensor plus the global norm of all weights."""
    norms: dict[str, float] = {}
    total_sq = 0.0
    for name, param in model.named_parameters():
        if param is None:
            continue
        norm = param.detach().norm(2).item()
        norms[f"weight_norm/{name}"] = norm
        total_sq += norm * norm
    norms["weight_norm/global"] = total_sq ** 0.5
    return norms


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    cfg: wandb.sdk.wandb_config.Config,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0

    val_loader = torch.utils.data.DataLoader(
        TokenDataset(
            load_memmap(cfg["data"]["val_path"], cfg["data"]["dtype"]),
            cfg["training"]["batch_size"],
            cfg["model"]["context_length"],
        ),
        batch_size=None,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    val_iter = iter(val_loader)

    for _ in range(cfg["training"]["val_iters"]):
        try:
            x, y = next(val_iter)
        except StopIteration:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = adapters.cross_entropy(
            logits.view(-1, cfg["model"]["vocab_size"]), y.view(-1)
        )
        total_loss += loss.item()
    model.train()
    return total_loss / cfg["training"]["val_iters"]


class TokenDataset(torch.utils.data.Dataset):
    def __init__(self, data: np.ndarray, batch_size: int, context_length: int):
        self.data = data
        self.batch_size = batch_size
        self.context_length = context_length

    def __len__(self) -> int:
        return len(self.data) - self.context_length - 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = adapters.get_batch(
            self.data, self.batch_size, self.context_length, "cpu"
        )
        return x, y


def train(config: dict[str, Any]) -> adapters.TransformerLM:
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    with wandb.init(
        name=config["experiment"]["name"],
        notes=config["experiment"]["description"],
        project=config["wandb"]["project"],
        tags=config["wandb"].get("tags"),
        group=config["wandb"].get("group"),
        config=config,
    ) as run:
        cfg = run.config

        train_loader = torch.utils.data.DataLoader(
            TokenDataset(
                load_memmap(cfg["data"]["train_path"], cfg["data"]["dtype"]),
                cfg["training"]["batch_size"],
                cfg["model"]["context_length"],
            ),
            batch_size=None,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        train_iter = iter(train_loader)

        experiments_dir = pathlib.Path(cfg["experiment"]["experiments_dir"])
        checkpoint_dir = experiments_dir / cfg["experiment"]["name"]
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        train_data = load_memmap(cfg["data"]["train_path"], cfg["data"]["dtype"])
        val_data = load_memmap(cfg["data"]["val_path"], cfg["data"]["dtype"])
        print(f"Train tokens : {len(train_data):,}")
        print(f"Val tokens   : {len(val_data):,}")

        model = adapters.TransformerLM(
            vocal_size=cfg["model"]["vocab_size"],
            context_length=cfg["model"]["context_length"],
            d_model=cfg["model"]["d_model"],
            num_layers=cfg["model"]["num_layers"],
            num_heads=cfg["model"]["num_heads"],
            d_ff=cfg["model"]["d_ff"],
            rope_theta=cfg["model"]["rope_theta"],
        ).to(device)

        print(f"Parameters   : {sum(p.numel() for p in model.parameters()):,}")

        optimizer = adapters.AdamW(
            model.parameters(),
            lr=cfg["optimizer"]["max_lr"],
            betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
            eps=cfg["optimizer"]["eps"],
            weight_decay=cfg["optimizer"]["weight_decay"],
        )

        start_iteration = 1
        resume_from = cfg["training"].get("resume_from")
        if resume_from:
            start_iteration = adapters.load_checkpoint(model, optimizer, resume_from) + 1
            print(f"Resumed from {resume_from!r}, continuing at iter {start_iteration}")
        model.compile()
        model.train()
        t0 = time.perf_counter()
        last_log_iter = start_iteration - 1

        next_batch = next(train_iter)
        next_batch = [x.cuda(non_blocking=True) for x in next_batch]

        for it in range(start_iteration, cfg["training"]["max_iters"] + 1):
            batch = next_batch
            try:
                next_batch = next(train_iter)
                next_batch = [x.cuda(non_blocking=True) for x in next_batch]
            except StopIteration:
                train_iter = iter(train_loader)
                next_batch = next(train_iter)
                next_batch = [_.cuda(non_blocking=True) for _ in next_batch]

            x, y = batch

            lr = adapters.lr_cosine_schedule(
                it,
                max_learning_rate=cfg["optimizer"]["max_lr"],
                min_learning_rate=cfg["optimizer"]["min_lr"],
                warmup_iters=cfg["training"]["warmup_iters"],
                cosine_cycle_iters=cfg["training"]["max_iters"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            logits = model(x)
            loss = adapters.cross_entropy(logits.view(-1, cfg["model"]["vocab_size"]), y.view(-1))

            optimizer.zero_grad()
            loss.backward()
            if cfg["optimizer"]["max_grad_norm"] > 0:
                adapters.gradient_clipping(model.parameters(), cfg["optimizer"]["max_grad_norm"])
            optimizer.step()

            if it % cfg["training"]["log_interval"] == 0 or it == start_iteration:
                dt = time.perf_counter() - t0
                steps = it - last_log_iter
                tok_per_sec = steps * cfg["training"]["batch_size"] * cfg["model"]["context_length"] / dt
                print(
                    f"iter {it:7d} | loss {loss.item():.4f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s"
                )
                log_data = {
                    "train/loss": loss.item(),
                    "train/lr": lr,
                    "train/tokens_per_sec": tok_per_sec,
                }

                if cfg["training"].get("monitor_norms", True):
                    log_data.update({"grad_norm/global": compute_grad_norms(model)["grad_norm/global"]})
                    log_data.update({"weight_norm/global": compute_weight_norms(model)["weight_norm/global"]})

                run.log(log_data, step=it)
                t0 = time.perf_counter()
                last_log_iter = it

            if it % cfg["training"]["val_interval"] == 0:
                val_loss = estimate_val_loss(model, cfg, device)
                print(f"iter {it:7d} | val_loss {val_loss:.4f}")
                run.log({"val/loss": val_loss}, step=it)

            if it % cfg["training"]["checkpoint_interval"] == 0:
                ckpt_path = checkpoint_dir / f"ckpt_{it:07d}.pt"
                adapters.save_checkpoint(model, optimizer, it, ckpt_path)
                print(f"Checkpoint saved at {ckpt_path}")

        final_path = checkpoint_dir / "ckpt_final.pt"
        adapters.save_checkpoint(model, optimizer, cfg["training"]["max_iters"], final_path)
        print(f"Training complete. Final checkpoint at {final_path}")

    return model


def debug(config: dict[str, Any]) -> None:
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    data = load_memmap(config["data"]["train_path"], config["data"]["dtype"])
    x, y = adapters.get_batch(
        data, config["training"]["batch_size"], config["model"]["context_length"], device
    )

    model = adapters.TransformerLM(
        vocal_size=config["model"]["vocab_size"],
        context_length=config["model"]["context_length"],
        d_model=config["model"]["d_model"],
        num_layers=config["model"]["num_layers"],
        num_heads=config["model"]["num_heads"],
        d_ff=config["model"]["d_ff"],
        rope_theta=config["model"]["rope_theta"],
    ).to(device)
    print(f"Parameters   : {sum(p.numel() for p in model.parameters()):,}")

    optimizer = adapters.AdamW(
        model.parameters(),
        lr=config["optimizer"]["max_lr"],
        betas=(config["optimizer"]["beta1"], config["optimizer"]["beta2"]),
        eps=config["optimizer"]["eps"],
        weight_decay=config["optimizer"]["weight_decay"],
    )

    model.train()
    t0 = time.perf_counter()
    last_log_iter = 0

    for it in range(1, config["training"]["max_iters"] + 1):
        lr = config["optimizer"]["max_lr"]
        for group in optimizer.param_groups:
            group["lr"] = lr

        logits = model(x)
        loss = adapters.cross_entropy(logits.view(-1, config["model"]["vocab_size"]), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % config["training"]["log_interval"] == 0:
            dt = time.perf_counter() - t0
            steps = it - last_log_iter
            tok_per_sec = steps * config["training"]["batch_size"] * config["model"]["context_length"] / dt
            print(f"iter {it:7d} | loss {loss.item():.4f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s")
            t0 = time.perf_counter()
            last_log_iter = it


def load_from_config(
    config: dict[str, Any],
    tokenizer_path: str,
    special_tokens: list[str] | None = None,
) -> tuple[adapters.BPETokenizer, adapters.TransformerLM]:
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = adapters.BPETokenizer.from_files(
        vocab_filepath=os.path.join(tokenizer_path, "vocab.pkl"),
        merges_filepath=os.path.join(tokenizer_path, "merges.pkl"),
        special_tokens=special_tokens,
    )

    model = adapters.TransformerLM(
        vocal_size=config["model"]["vocab_size"],
        context_length=config["model"]["context_length"],
        d_model=config["model"]["d_model"],
        num_layers=config["model"]["num_layers"],
        num_heads=config["model"]["num_heads"],
        d_ff=config["model"]["d_ff"],
        rope_theta=config["model"]["rope_theta"],
    ).to(device)
    model_state, *_ = torch.load(
        f"{config["experiment"]["experiments_dir"]}/{config["experiment"]["name"]}/ckpt_final.pt"
    )
    model.load_state_dict(model_state)

    return tokenizer, model


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    sweep_group = parser.add_mutually_exclusive_group()
    sweep_group.add_argument("--sweep", help="Path to YAML sweep config file")
    sweep_group.add_argument("--sweep-id", help="Adds an agent to an existing sweep, otherwise a new sweep is created")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode with smaller dataset")
    args = parser.parse_args()

    with open(args.config) as f:
        config: dict[str, Any] = yaml.safe_load(f)

    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    if args.debug:
        config["training"]["max_iters"] = 500
        config["training"]["batch_size"] = 8
        config["training"]["log_interval"] = 50
        config["training"]["warmup_iters"] = 0
        config["optimizer"]["weight_decay"] = 0.0
        debug(config)
    elif args.sweep or args.sweep_id:
        if args.sweep_id is None:
            with open(args.sweep) as f:
                sweep_config = yaml.safe_load(f)
            sweep_id = wandb.sweep(sweep_config, project=config["wandb"]["project"])
            print(f"Sweep created with ID: {sweep_id}")
        else:
            sweep_id = args.sweep_id
            print(f"Using existing sweep with ID: {sweep_id}")


        def sweep_train():
            run_config: dict[str, Any] = dict(config)
            run_config["wandb"] = dict(config["wandb"])
            run_config["wandb"]["group"] = f"sweep-{sweep_id}"
            run_config["experiment"]["name"] = f"{sweep_id}-{wandb.util.generate_id()}"

            train(run_config)


        wandb.agent(
            sweep_id,
            function=sweep_train,
            project=config["wandb"]["project"],
        )
    else:
        train(config)
