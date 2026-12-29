"""Validation and sample evaluation for the trainer."""
import os

import torch
import torch.distributed as dist

from evaluation import avg_repetition, eval_loss_deterministic, generate_samples


def reduce_mean(val, device, world):
    if val is None:
        return None
    t = torch.tensor([float(val)], device=device, dtype=torch.float32)
    if world > 1:
        dist.all_reduce(t)
        t /= world
    return float(t.item())


def load_eval_tokenizer():
    """Return (tokenizer, fingerprint) or (None, None) if unavailable."""
    try:
        from tokenizer import ConversationalTokenizer
        tok = ConversationalTokenizer()
        return tok, tok.fingerprint()
    except Exception:
        return None, None


def run_eval(
    model,
    data_plan,
    CFG,
    stage,
    loss_mode,
    device,
    world,
    use_cuda,
    amp_dtype,
    eval_tok,
    eval_samples_enabled,
    eval_samples_limit,
    seed,
    step,
    max_steps,
    eval_samples_interval,
    is_main,
):
    """Return (metrics_updates, samples, samples_fresh, avg_repetition)."""
    vl = eval_loss_deterministic(
        model, data_plan.val_batches, device,
        use_cuda=use_cuda, loss_mode=loss_mode, amp_dtype=amp_dtype,
    )
    val_loss = reduce_mean(vl, device, world)
    updates = {"val_loss": val_loss}
    main_val_dir = os.path.abspath(CFG.get("val_cache_dir", ""))
    dom_dirs = CFG.get("val_cache_dirs") or {}
    for dom_name, dom_batches in data_plan.domain_val_batches.items():
        ddir = dom_dirs.get(dom_name)
        if ddir and os.path.abspath(ddir) == main_val_dir:
            # Same cache/loss mode as the main validation set: reuse.
            updates[f"val_loss_{dom_name}"] = val_loss
            continue
        dom_mode = "assistant_only" if (dom_name == "chat" and stage == "sft") else "all_tokens"
        dvl = eval_loss_deterministic(
            model, dom_batches, device,
            use_cuda=use_cuda, loss_mode=dom_mode, amp_dtype=amp_dtype,
        )
        updates[f"val_loss_{dom_name}"] = reduce_mean(dvl, device, world)

    samples = None
    avg_rep = None
    should_sample = (
        is_main
        and eval_samples_enabled
        and eval_tok is not None
        and (step % eval_samples_interval == 0 or step == max_steps)
    )
    if should_sample:
        samples = generate_samples(
            model,
            eval_tok,
            device=device,
            max_new_tokens=int(CFG.get("eval_max_new_tokens", 128)),
            temperature=float(CFG.get("eval_temperature", 0.8)),
            top_k=int(CFG.get("eval_top_k", 50)),
            top_p=float(CFG.get("eval_top_p", 0.95)),
            min_p=float(CFG.get("eval_min_p", 0.05)),
            repetition_penalty=float(CFG.get("eval_repetition_penalty", 1.1)),
            limit=int(eval_samples_limit) if eval_samples_limit else None,
            seed=seed + step,
        )
        avg_rep = round(avg_repetition(samples), 4)
    return updates, samples, should_sample, avg_rep
