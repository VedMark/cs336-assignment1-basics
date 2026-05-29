import argparse
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch
import wandb
import yaml

from tests import adapters


def load_memmap(path: str, dtype: str) -> np.ndarray:
    return np.memmap(path, dtype=np.dtype(dtype), mode="r")


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    val_data: np.ndarray,
    cfg: wandb.sdk.wandb_config.Config,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    for _ in range(cfg["training"]["val_iters"]):
        x, y = adapters.get_batch(
            val_data, cfg["training"]["batch_size"], cfg["model"]["context_length"], device
        )
        logits = model(x)
        loss = adapters.cross_entropy(
            logits.view(-1, cfg["model"]["vocab_size"]), y.view(-1)
        )
        total_loss += loss.item()
    model.train()
    return total_loss / cfg["training"]["val_iters"]


def train(config: dict[str, Any]) -> None:
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")

    with wandb.init(
            name=config["experiment"]["name"],
            notes=config["experiment"]["description"],
            project=config["wandb"]["project"],
            tags=config["wandb"].get("tags"),
            group=config["wandb"].get("group"),
            config=config,
    ) as run:
        # Read back from wandb.config so sweep overrides are respected
        cfg = run.config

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

        model.train()
        t0 = time.perf_counter()
        last_log_iter = start_iteration - 1

        for it in range(start_iteration, cfg["training"]["max_iters"] + 1):
            lr = adapters.lr_cosine_schedule(
                it,
                max_learning_rate=cfg["optimizer"]["max_lr"],
                min_learning_rate=cfg["optimizer"]["min_lr"],
                warmup_iters=cfg["training"]["warmup_iters"],
                cosine_cycle_iters=cfg["training"]["max_iters"],
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            x, y = adapters.get_batch(
                train_data, cfg["training"]["batch_size"], cfg["model"]["context_length"], device
            )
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
                print(f"iter {it:7d} | loss {loss.item():.4f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s")
                run.log({"train/loss": loss.item(), "train/lr": lr, "train/tokens_per_sec": tok_per_sec}, step=it)
                t0 = time.perf_counter()
                last_log_iter = it

            if it % cfg["training"]["val_interval"] == 0:
                val_loss = estimate_val_loss(model, val_data, cfg, device)
                print(f"iter {it:7d} | val_loss {val_loss:.4f}")
                run.log({"val/loss": val_loss}, step=it)

            if it % cfg["training"]["checkpoint_interval"] == 0:
                ckpt_path = checkpoint_dir / f"ckpt_{it:07d}.pt"
                adapters.save_checkpoint(model, optimizer, it, ckpt_path)
                print(f"Checkpoint saved at {ckpt_path}")

        final_path = checkpoint_dir / "ckpt_final.pt"
        adapters.save_checkpoint(model, optimizer, cfg["training"]["max_iters"], final_path)
        print(f"Training complete. Final checkpoint at {final_path}")

        artifact = wandb.Artifact("checkpoint-final", type="model")
        artifact.add_file(final_path.as_posix())
        run.log_artifact(artifact)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    if config.get("sweep", {}).get("parameters"):
        sweep_config = config["sweep"]
        sweep_id = wandb.sweep(sweep_config, project=config["wandb"]["project"])
        print(f"Sweep created with ID: {sweep_id}")
        wandb.agent(sweep_id, function=lambda: train(config))
    else:
        train(config)
