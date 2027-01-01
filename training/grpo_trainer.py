"""V23 verifiable-reward GRPO trainer for Ticker.

This is intentionally a single-process pilot trainer. The 114M model fits with
one T4, and generation is batch-size-one because the shared model generator
supports stop tokens only for batch size one. Prompts are grouped (G=4 by
default), scored by deterministic verifiers plus the required repetition
penalty, and updated with clipped PPO/GRPO advantages and a frozen-reference KL
term. Kaggle T4x2 DDP can be added after the 100-step pilot is stable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "core", ROOT / "data", ROOT / "training", ROOT / "benchmarks", ROOT / "scripts"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from script_utils import ensure_repo_on_path
    ensure_repo_on_path()
except Exception:
    pass

import config as cfg  # noqa: E402
from checkpoint_store import build_checkpoint, stripped_state, to_cpu  # noqa: E402
from chat_inference import ChatSession  # noqa: E402
from grpo_losses import approximate_kl, clipped_policy_loss, sequence_token_logprobs  # noqa: E402
from model import GPT  # noqa: E402
from rl_prompts import build_rl_prompt_bank, sample_prompts  # noqa: E402
from rl_rewards import compute_repetition_metrics, group_advantages, shape_reward  # noqa: E402
from targeted_verify import score_example  # noqa: E402
from telemetry import sanitize_json, write_json_atomic  # noqa: E402
from tokenizer import ConversationalTokenizer  # noqa: E402


def parse_args():
    default_work = "/kaggle/working" if Path("/kaggle/working").exists() else str(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=default_work)
    ap.add_argument("--init-checkpoint", default=getattr(cfg, "RL_INIT_FILE", "Ticker_V22b_best.pt"))
    ap.add_argument("--reference-checkpoint", default=getattr(cfg, "RL_REFERENCE_FILE", "Ticker_V22b_best.pt"))
    ap.add_argument("--latest-file", default="Ticker_V23_latest.pt")
    ap.add_argument("--best-file", default="Ticker_V23_best.pt")
    ap.add_argument("--final-file", default="Ticker_V23_final.pt")
    ap.add_argument("--steps", type=int, default=getattr(cfg, "RL_MAX_STEPS", 1500))
    ap.add_argument("--pilot", action="store_true", help="cap the run at the configured 100-step pilot")
    ap.add_argument("--group-size", type=int, default=getattr(cfg, "RL_GROUP_SIZE", 4))
    ap.add_argument("--prompts-per-step", type=int, default=getattr(cfg, "RL_PROMPTS_PER_STEP", 4))
    ap.add_argument("--prompt-per-category", type=int, default=getattr(cfg, "RL_PROMPT_BANK_PER_CATEGORY", 2000))
    ap.add_argument("--lr", type=float, default=getattr(cfg, "RL_LEARNING_RATE", 2e-5))
    ap.add_argument("--min-lr", type=float, default=getattr(cfg, "RL_MIN_LR", 2e-6))
    ap.add_argument("--warmup-steps", type=int, default=getattr(cfg, "RL_WARMUP_STEPS", 50))
    ap.add_argument("--kl-coef", type=float, default=getattr(cfg, "RL_KL_COEF", 0.04))
    ap.add_argument("--kl-guard", type=float, default=0.5, help="skip a group update when its mean sampled-token KL exceeds this")
    ap.add_argument("--clip", type=float, default=getattr(cfg, "RL_PPO_CLIP", 0.2))
    ap.add_argument("--grad-clip", type=float, default=getattr(cfg, "RL_GRAD_CLIP", 1.0))
    ap.add_argument("--temperature", type=float, default=getattr(cfg, "RL_ROLLOUT_TEMPERATURE", 0.85))
    ap.add_argument("--top-p", type=float, default=getattr(cfg, "RL_ROLLOUT_TOP_P", 0.95))
    ap.add_argument("--sampling-rep-penalty", type=float, default=getattr(cfg, "RL_ROLLOUT_REPETITION_PENALTY", 1.03))
    ap.add_argument("--eval-interval", type=int, default=getattr(cfg, "RL_EVAL_INTERVAL", 100))
    ap.add_argument("--save-interval", type=int, default=getattr(cfg, "RL_SAVE_INTERVAL", 200))
    ap.add_argument("--eval-limit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing V23 latest checkpoint")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="disable checkpoint writes (smoke tests)")
    return ap.parse_args()


def resolve_checkpoint(value: str, work_dir: str) -> str:
    p = Path(value)
    candidates = [
        p if p.is_absolute() else Path(work_dir) / p,
        ROOT / value,
        ROOT / "checkpoints" / value,
        ROOT / "checkpoints" / "kaggle_v22b_output" / value,
        ROOT / "downloads" / value,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"checkpoint not found: {value}; tried {[str(c) for c in candidates]}")


def load_model(checkpoint_path: str, device: torch.device):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = GPT(**ck["config"])
    model.load_state_dict(stripped_state(ck))
    model.to(device)
    return model, ck


def make_session(model, tokenizer, device):
    session = ChatSession(model, tokenizer, device, True)
    return session


@torch.no_grad()
def generate_completion(model, session, prompt, device, args, max_new_tokens):
    messages = prompt["messages"]
    prompt_ids = session.prompt_ids(messages=messages)
    if len(prompt_ids) + max_new_tokens > model.max_seq:
        return None

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for token in model.generate_stream(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            top_k=0,
            top_p=args.top_p,
            min_p=0.0,
            repetition_penalty=args.sampling_rep_penalty,
            stop_token_ids=session.stop_ids,
            vocab_mask_max=session.padded_vocab_max,
        ):
            generated.append(int(token.item()))
            if len(generated) >= max_new_tokens:
                break

    text = session.tokenizer.decode(generated).strip()
    truncated = len(generated) >= max_new_tokens
    return prompt_ids, generated, text, truncated


@torch.no_grad()
def completion_logprobs(model, prompt_ids, generated_ids, device):
    full_ids = list(prompt_ids) + list(generated_ids)
    x = torch.tensor([full_ids], dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits, _loss, _caches = model(x)
    token_logprobs = sequence_token_logprobs(logits, x)
    start = len(prompt_ids) - 1
    end = start + len(generated_ids)
    if end > token_logprobs.size(1):
        end = token_logprobs.size(1)
    return token_logprobs[0, start:end].float().cpu()


def score_completion(prompt, text, truncated):
    conv = list(prompt["messages"]) + [{"role": "assistant", "content": text}]
    verifier_score = score_example(prompt["category"], conv, prompt.get("meta") or {})
    metrics = compute_repetition_metrics(text, prompt["category"], truncated=truncated)
    shaped = shape_reward(verifier_score, metrics)
    return verifier_score, metrics, shaped


def lr_for_step(step, base_lr, min_lr, warmup, total_steps):
    if step <= warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_checkpoint(path, model, ck_config, args, step, optimizer, scaler, history, last_metric, best_pass):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_checkpoint(
        model,
        ck_config,
        model_name="Ticker_V23",
        model_version=cfg.RL_VERSION,
        stage="rl_grpo",
        step=step,
        best_val=best_pass,
        tokenizer_version=getattr(cfg, "TOKENIZER_VERSION", "1.1.0"),
        loss_mode="grpo_verifiable_reward",
        checkpoint_version=getattr(cfg, "CHECKPOINT_VERSION", "3.0.0"),
        optimizer_state=to_cpu(optimizer.state_dict()),
        scaler_state=scaler.state_dict(),
        history=history[-1000:],
        last_metric=sanitize_json(last_metric),
        rl_recipe=cfg.RL_RECIPE,
        group_size=args.group_size,
        prompts_per_step=args.prompts_per_step,
    )
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def evaluate(model, session, eval_prompts, args, device):
    model.eval()
    scores, rewards, penalties, reps = [], [], [], []
    truncations = 0
    evaluated = 0
    for prompt in eval_prompts[: args.eval_limit]:
        max_new = int(prompt.get("max_new_tokens") or cfg.RL_MAX_NEW_TOKENS_SHORT)
        out = generate_completion(model, session, prompt, device, args, max_new)
        if out is None:
            continue
        _ids, _gen, text, truncated = out
        verifier_score, metrics, shaped = score_completion(prompt, text, truncated)
        evaluated += 1
        scores.append(verifier_score)
        rewards.append(shaped["reward_total"])
        penalties.append(shaped["rep_penalty"])
        reps.append(metrics["rep4"])
        truncations += int(truncated)
    model.train()
    if not evaluated:
        return {"eval_n": 0}
    return {
        "eval_n": evaluated,
        "eval_pass_rate": sum(1 for s in scores if s >= 1.0) / evaluated,
        "eval_verifier_mean": sum(scores) / evaluated,
        "eval_reward_mean": sum(rewards) / evaluated,
        "eval_penalty_mean": sum(penalties) / evaluated,
        "eval_rep4_mean": sum(reps) / evaluated,
        "eval_truncation_rate": truncations / evaluated,
    }


def main():
    args = parse_args()
    if args.pilot:
        args.steps = min(args.steps, int(getattr(cfg, "RL_PILOT_STEPS", 100)))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    init_path = resolve_checkpoint(args.init_checkpoint, str(work_dir))
    ref_path = resolve_checkpoint(args.reference_checkpoint, str(work_dir))
    latest_path = work_dir / args.latest_file
    best_path = work_dir / args.best_file
    final_path = work_dir / args.final_file
    metrics_path = work_dir / "rl_metrics.json"

    print(f"[rl] device={device} init={init_path} ref={ref_path} work={work_dir}", flush=True)
    tokenizer = ConversationalTokenizer()

    policy, init_ck = load_model(init_path, device)
    ck_config = init_ck["config"]
    reference, _ref_ck = load_model(ref_path, device)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    if use_cuda:
        reference.half()

    session = make_session(policy, tokenizer, device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    start_step = 1
    history: list[dict] = []
    best_eval_pass = -1.0
    if latest_path.exists() and not args.fresh:
        try:
            resume_ck = torch.load(latest_path, map_location="cpu", weights_only=False)
            policy.load_state_dict(stripped_state(resume_ck))
            if resume_ck.get("optimizer_state"):
                optimizer.load_state_dict(resume_ck["optimizer_state"])
            if resume_ck.get("scaler_state"):
                scaler.load_state_dict(resume_ck["scaler_state"])
            start_step = int(resume_ck.get("step", 0)) + 1
            history = list(resume_ck.get("history") or [])
            best_eval_pass = float(resume_ck.get("best_eval_pass", -1.0))
            print(f"[rl] resumed from {latest_path} at step {start_step}", flush=True)
        except Exception as exc:
            print(f"[rl] could not resume latest: {type(exc).__name__}: {exc}", flush=True)

    print("[rl] building prompt bank...", flush=True)
    bank = build_rl_prompt_bank(seed=args.seed, per_category=args.prompt_per_category)
    train_bank = [p for p in bank if p["split"] == "train"]
    eval_bank = [p for p in bank if p["split"] == "eval"]
    print(f"[rl] prompts={len(bank)} train={len(train_bank)} eval={len(eval_bank)}", flush=True)
    print("LIVE_STATUS " + json.dumps({
        "status": "data_ready", "model": "Ticker_V23", "model_version": "V23",
        "stage": "rl_grpo", "prompt_count": len(bank),
    }, separators=(",", ":")), flush=True)

    rng = random.Random(args.seed + 7919)
    last_metric: dict = {}
    run_started = time.time()

    for step in range(start_step, args.steps + 1):
        lr = lr_for_step(step, args.lr, args.min_lr, args.warmup_steps, args.steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        policy.train()
        optimizer.zero_grad(set_to_none=True)

        step_rewards, step_verify, step_penalty = [], [], []
        step_rep4, step_trunc, step_pass = [], [], []
        step_kl, step_losses = [], []
        step_sample_pool = []
        groups_used = 0
        groups_skipped = 0
        step_t0 = time.time()

        prompts = sample_prompts(train_bank, args.prompts_per_step, split="train", rng=rng)
        for prompt in prompts:
            max_new = int(prompt.get("max_new_tokens") or cfg.RL_MAX_NEW_TOKENS_SHORT)
            prompt_text = next(
                (m.get("content", "") for m in reversed(prompt.get("messages") or []) if m.get("role") == "user"),
                "",
            )
            completions = []
            rewards = []

            for _g in range(args.group_size):
                generated = generate_completion(policy, session, prompt, device, args, max_new)
                if generated is None:
                    continue
                prompt_ids, gen_ids, text, truncated = generated
                verifier_score, metrics, shaped = score_completion(prompt, text, truncated)
                reward = float(shaped["reward_total"])

                old_logp = completion_logprobs(policy, prompt_ids, gen_ids, device)
                ref_logp = completion_logprobs(reference, prompt_ids, gen_ids, device)

                sample = {
                    "prompt": prompt_text[:1000],
                    "response": text[:2200],
                    "category": prompt.get("category"),
                    "family": prompt.get("family"),
                    "reward": reward,
                    "verifier_score": verifier_score,
                    "penalty": shaped["rep_penalty"],
                    "rep4": metrics.get("rep4"),
                    "truncated": bool(truncated),
                }
                completions.append({
                    "prompt_ids": prompt_ids,
                    "gen_ids": gen_ids,
                    "old_logp": old_logp,
                    "ref_logp": ref_logp,
                    "reward": reward,
                    "verifier_score": verifier_score,
                    "penalty": shaped["rep_penalty"],
                    "metrics": metrics,
                    "sample": sample,
                })
                step_sample_pool.append(sample)
                rewards.append(reward)
                step_rewards.append(reward)
                step_verify.append(verifier_score)
                step_penalty.append(shaped["rep_penalty"])
                step_rep4.append(metrics["rep4"])
                step_trunc.append(1.0 if truncated else 0.0)
                step_pass.append(1.0 if verifier_score >= 1.0 else 0.0)

            advantages = group_advantages(rewards)
            if advantages is None or len(completions) != len(rewards):
                groups_skipped += 1
                continue

            group_loss = torch.zeros((), device=device)
            group_kl_values = []
            for comp, advantage in zip(completions, advantages):
                comp["sample"]["advantage"] = float(advantage)
                full_ids = list(comp["prompt_ids"]) + list(comp["gen_ids"])
                x = torch.tensor([full_ids], dtype=torch.long, device=device)
                start = len(comp["prompt_ids"]) - 1
                gen_len = len(comp["gen_ids"])
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                    logits, _loss, _caches = policy(x)
                    token_logp = sequence_token_logprobs(logits, x)
                    new_logp = token_logp[0, start:start + gen_len].float().unsqueeze(0)

                token_mask = torch.ones((1, gen_len), dtype=torch.float32, device=device)
                old_logp = comp["old_logp"].to(device).unsqueeze(0)
                ref_logp = comp["ref_logp"].to(device).unsqueeze(0)
                adv_t = torch.tensor([advantage], dtype=torch.float32, device=device)

                ppo_loss = clipped_policy_loss(
                    new_logp, old_logp, adv_t, token_mask, clip=args.clip
                )
                kl = approximate_kl(new_logp, ref_logp, token_mask)
                token_loss = ppo_loss + args.kl_coef * kl
                group_loss = group_loss + token_loss / max(1, args.group_size)
                kl_value = float(kl.detach().cpu())
                step_kl.append(kl_value)
                group_kl_values.append(kl_value)
                step_losses.append(float(token_loss.detach().cpu()))

            group_kl = sum(group_kl_values) / len(group_kl_values) if group_kl_values else 0.0
            if not math.isfinite(group_kl) or group_kl > args.kl_guard:
                groups_skipped += 1
                print(f"[rl] skip unstable group kl={group_kl:.3f} > {args.kl_guard:.3f}", flush=True)
                continue

            if float(group_loss.detach().cpu()) != 0.0:
                scaler.scale(group_loss / max(1, args.prompts_per_step)).backward()
                groups_used += 1

        grad_norm = None
        if groups_used:
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip).cpu())
            scaler.step(optimizer)
            scaler.update()
        optimizer.zero_grad(set_to_none=True)

        def mean_or_zero(values):
            return sum(values) / len(values) if values else 0.0

        last_metric = sanitize_json({
            "step": step,
            "stage": "rl_grpo",
            "model_version": cfg.RL_VERSION,
            "lr": lr,
            "reward_mean": mean_or_zero(step_rewards),
            "reward_verify_mean": mean_or_zero(step_verify),
            "rep_penalty_mean": mean_or_zero(step_penalty),
            "rep4_mean": mean_or_zero(step_rep4),
            "pass_rate": mean_or_zero(step_pass),
            "truncation_rate": mean_or_zero(step_trunc),
            "kl": mean_or_zero(step_kl),
            "loss": mean_or_zero(step_losses),
            "grad_norm": grad_norm,
            "groups_used": groups_used,
            "groups_skipped": groups_skipped,
            "group_size": args.group_size,
            "prompts_per_step": args.prompts_per_step,
            "step_seconds": time.time() - step_t0,
            "elapsed_seconds": time.time() - run_started,
        })
        if step == 1 or step % 5 == 0 or step == args.steps:
            diverse_samples = []
            by_category: dict[str, list[dict]] = {}
            for sample in step_sample_pool:
                by_category.setdefault(str(sample.get("category")), []).append(sample)
            for category in sorted(by_category):
                diverse_samples.append(by_category[category][0])
            for sample in step_sample_pool:
                if len(diverse_samples) >= 6:
                    break
                if sample not in diverse_samples:
                    diverse_samples.append(sample)
            last_metric["rl_samples"] = sanitize_json(diverse_samples[:6])

        history.append(last_metric)
        print("LIVE_METRIC " + json.dumps(last_metric, separators=(",", ":")), flush=True)
        if step % 10 == 0 or step == args.steps:
            write_json_atomic(str(metrics_path), sanitize_json({
                "status": "running",
                "model": "Ticker_V23",
                "model_version": "V23",
                "stage": "rl_grpo",
                "step": step,
                "total_steps": args.steps,
                "latest": last_metric,
                "history": history[-1000:],
            }))

        if not args.no_eval and args.eval_interval > 0 and (step % args.eval_interval == 0 or step == args.steps):
            eval_metrics = evaluate(policy, session, eval_bank, args, device)
            last_metric.update(eval_metrics)
            print("LIVE_EVAL " + json.dumps(eval_metrics, separators=(",", ":")), flush=True)
            if eval_metrics.get("eval_pass_rate", -1) > best_eval_pass:
                best_eval_pass = float(eval_metrics["eval_pass_rate"])
                if not args.no_save:
                    save_checkpoint(best_path, policy, ck_config, args, step, optimizer, scaler, history, last_metric, best_eval_pass)
                    print(f"[rl] saved new best eval pass={best_eval_pass:.3f} -> {best_path}", flush=True)

        if not args.no_save and args.save_interval > 0 and (step % args.save_interval == 0 or step == args.steps):
            save_checkpoint(latest_path, policy, ck_config, args, step, optimizer, scaler, history, last_metric, best_eval_pass)
            print(f"[rl] saved latest step={step} -> {latest_path}", flush=True)

    if not args.no_save:
        save_checkpoint(final_path, policy, ck_config, args, args.steps, optimizer, scaler, history, last_metric, best_eval_pass)
        save_checkpoint(latest_path, policy, ck_config, args, args.steps, optimizer, scaler, history, last_metric, best_eval_pass)
    done_payload = sanitize_json({
        "status": "done",
        "model": "Ticker_V23",
        "model_version": "V23",
        "stage": "rl_grpo",
        "step": args.steps,
        "total_steps": args.steps,
        "best_eval_pass": best_eval_pass if best_eval_pass >= 0 else None,
        "latest": last_metric,
        "history": history[-1000:],
    })
    write_json_atomic(str(metrics_path), done_payload)
    print("LIVE_DONE " + json.dumps(done_payload, separators=(",", ":")), flush=True)
    print(f"[rl] complete: {final_path}", flush=True)


if __name__ == "__main__":
    main()
