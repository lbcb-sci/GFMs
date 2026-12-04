import time
import torch
import wandb
from collections import defaultdict
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments


class ThroughputCallback(TrainerCallback):
    def __init__(self, max_length: int):
        self.max_length = max_length
        self._t0 = None
        self._steps0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._t0 = time.time()
        self._steps0 = state.global_step

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        elapsed = time.time() - self._t0
        steps = state.global_step - self._steps0
        tokens_per_sec = steps * args.per_device_train_batch_size * self.max_length / elapsed
        wandb.log({'throughput/tokens_per_second': tokens_per_sec, 'train/global_step': state.global_step})
        self._t0 = time.time()
        self._steps0 = state.global_step


class FisherCallback(TrainerCallback):
    def __init__(
        self,
        keys: list[str],
        batch_size: int,
        num_samples: int | None = 4096,
        every_n_steps: int = 1000,
    ):
        super().__init__()
        self.keys = sorted(keys, key=len, reverse=True)
        # Fisher is computed at evaluations whose step is a multiple of every_n_steps (evaluation itself runs every
        # eval_steps = 1,000; every_n_steps should be a multiple of it). Default: every evaluation, because the
        # Fisher curves have transitions lasting ~3-8k steps that a 5k interval would miss.
        # Noise of the estimate (measured on a v1 CDS model, std of the cls-group share over 500 subsets):
        # 2,048 seqs 0.0070, 4,096 seqs 0.0045, 8,192 seqs 0.0029; curves differ by 0.01-0.08.
        self.every_n_steps = every_n_steps
        # Fisher is estimated on the first num_samples validation sequences (the eval loader is not shuffled, so it is
        # the same subset at every evaluation; ~6% extra training time at 4,096). None = the whole validation split,
        # which in v1 cost about as much as the 1,000 training steps between evaluations.
        self.num_samples = num_samples
        self.batch_size = batch_size

    def _assign_group(self, param_name: str) -> str:
        for key in self.keys:
            if param_name.startswith(key): return key
        return "__other__"

    def _compute_fisher(
        self,
        args: TrainingArguments,
        model,
        eval_dataloader,
    ) -> dict[str, float]:
        model.eval()

        fisher_accum: dict[str, torch.Tensor] = {}
        n_samples = 0

        for batch in eval_dataloader:
            if self.num_samples is not None and n_samples >= self.num_samples:
                break

            batch = {
                k: v.to(args.device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            batch_size = next(iter(batch.values())).shape[0]

            model.zero_grad()
            # same precision as training: the Trainer's autocast does not cover this manual forward pass
            with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(args.bf16)):
                outputs = model(**batch)
            outputs.loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    sq = param.grad.detach().pow(2).mul_(batch_size)
                    fisher_accum[name] = fisher_accum.get(name, torch.zeros_like(sq)).add_(sq)

            n_samples += batch_size

        model.zero_grad()

        if n_samples == 0: return {}

        group_values: dict[str, list[float]] = defaultdict(list)
        for name, accum in fisher_accum.items():
            fisher_val = accum.div_(n_samples).sum().item()
            group_values[self._assign_group(name)].append(fisher_val)

        return {key: sum(vals) for key, vals in group_values.items()}

    def _log_to_wandb(self, group_fisher: dict[str, float], step: int):
        data = {f"fisher/{key}": val for key, val in group_fisher.items()}
        wandb.log({**data, 'train/global_step': step})

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        eval_dataloader=None,
        **kwargs,
    ):
        out = super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.every_n_steps != 0:
            return out
        group_fisher = self._compute_fisher(args, model, eval_dataloader)
        self._log_to_wandb(group_fisher, step=state.global_step)
        self._print_summary(group_fisher, state.global_step)
        return out

    def _print_summary(self, group_fisher: dict, step: int):
        label = f"step {step}"
        print(f"\n[FisherCallback] {label} — total empirical Fisher per group")
        print(f"  {'Group':<40} {'Fisher (sum)':>15}")
        print(f"  {'-'*40} {'-'*15}")
        for key in self.keys + (["__other__"] if "__other__" in group_fisher else []):
            if key in group_fisher: print(f"  {key:<40} {group_fisher[key]:>15.6e}")
        print()