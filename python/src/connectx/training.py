import time

import torch
import torch.nn.functional as F

from .config import TrainConfig


def compute_loss(logits, value, target_pi, target_z):
    logp = F.log_softmax(logits, dim=1)
    policy_loss = -(target_pi * logp).sum(dim=1).mean()
    value_loss = F.mse_loss(value, target_z)
    return policy_loss + value_loss, policy_loss, value_loss


def policy_entropy(logits) -> torch.Tensor:
    """Mean entropy H = -sum p log p of the predicted policy (nats)."""
    logp = F.log_softmax(logits, dim=1)
    p = logp.exp()
    return -(p * logp).sum(dim=1).mean()


def explained_variance(target_z, value) -> float:
    """1 - Var(z - v) / Var(z): value-head quality in [-inf, 1] (1 = perfect)."""
    z = target_z.detach().float()
    v = value.detach().float()
    var_z = torch.var(z)
    if var_z.item() == 0.0:
        return 0.0
    return float(1.0 - torch.var(z - v) / var_z)


def make_optimizer(model, cfg: TrainConfig):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.steps_per_gen), eta_min=cfg.lr_min
    )
    return opt, sched


def resolve_amp(use_amp: bool, device: str):
    """Pick the AMP dtype and whether a GradScaler is needed.

    bf16 has fp32's exponent range -> no overflow, no scaler. fp16 needs a
    GradScaler to avoid gradient underflow/overflow.
    """
    if not (use_amp and device == "cuda"):
        return None, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def train_step(model, optimizer, scaler, batch, device, amp_dtype) -> dict:
    states, pis, zs = batch
    x = torch.from_numpy(states).to(device)
    tpi = torch.from_numpy(pis).to(device)
    tz = torch.from_numpy(zs).to(device)

    optimizer.zero_grad(set_to_none=True)
    amp_on = amp_dtype is not None
    t0 = time.perf_counter()
    with torch.autocast(device_type="cuda" if amp_on else "cpu",
                        dtype=amp_dtype or torch.bfloat16, enabled=amp_on):
        logits, value = model(x)
        loss, pl, vl = compute_loss(logits, value, tpi, tz)

    with torch.no_grad():
        entropy = policy_entropy(logits)
        ev = explained_variance(tz, value)

    if scaler is not None:
        # fp16 path: GradScaler skips the step internally on inf/nan gradients.
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        skipped = not torch.isfinite(grad_norm).item()
    else:
        # bf16 / fp32 path: no scaler, so guard the step ourselves. A non-finite
        # gradient (exploding grads, bad batch) would otherwise poison the weights.
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(grad_norm).item():
            optimizer.step()
            skipped = False
        else:
            skipped = True  # skip: leave weights unchanged this step

    if device == "cuda":
        torch.cuda.synchronize()  # make the step-time measurement accurate
    step_time = time.perf_counter() - t0

    return {
        "loss": float(loss.item()),
        "pg": float(pl.item()),           # policy-gradient / policy loss
        "vf": float(vl.item()),           # value-function loss
        "entropy": float(entropy.item()),
        "ev": ev,                          # explained variance of the value head
        "grad_norm": float(grad_norm),
        "skipped": skipped,                # True if the optimizer step was skipped
        "step_time": step_time,
    }


def train_generation(model, buffer, cfg: TrainConfig, device, rng,
                     log_fn=None, global_step_start: int = 0):
    """Run `steps_per_gen` optimizer steps. If `log_fn(step, metrics)` is given,
    it is called every step with the full training-signal dict (loss, pg, vf,
    entropy, ev, grad_norm, lr, step_time)."""
    model.train()
    opt, sched = make_optimizer(model, cfg)
    amp_dtype, use_scaler = resolve_amp(cfg.use_amp, device)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    logs = []
    for i in range(cfg.steps_per_gen):
        batch = buffer.sample(cfg.batch_size, rng, augment=True)
        metrics = train_step(model, opt, scaler, batch, device, amp_dtype)
        metrics["lr"] = float(opt.param_groups[0]["lr"])
        sched.step()
        logs.append(metrics)
        if log_fn is not None:
            log_fn(global_step_start + i, metrics)
    return logs


def save_checkpoint(path, model, optimizer, generation: int):
    torch.save(
        {"model": model.state_dict(),
         "optimizer": optimizer.state_dict() if optimizer is not None else None,
         "generation": generation},
        path,
    )


def load_checkpoint(path, model, optimizer=None) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["generation"])
