"""Test whether a causal LM was likely trained on a dataset.

Compares a *suspect* set against a *control* set (same source/style, known
unseen: e.g. published after the model's cutoff) with:

- per-sample membership scores: loss, zlib ratio, Min-K% Prob, Min-K%++
- verbatim completion: greedy continuation of a prefix vs the real text
- optional fine-tune deviation (FSD): fine-tune briefly on held-out control
  texts; unseen texts get a large loss drop, seen texts a small one

then aggregates per metric with a one-sided Mann-Whitney U test (dataset
inference). Every score is oriented so that higher = more member-like.
"""

import argparse
import json
import zlib
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def load_texts(path: Path) -> list[str]:
    """Read one text per line (.txt) or a "text" field per line (.jsonl)."""
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if path.suffix == ".jsonl":
        return [json.loads(ln)["text"] for ln in lines]
    return lines


def token_scores(logits: torch.Tensor, ids: torch.Tensor, k: float = 0.2) -> dict[str, float]:
    """Membership scores from next-token logits [T, V] and target ids [T]."""
    logp = F.log_softmax(logits.float(), dim=-1)
    tok = logp.gather(-1, ids[:, None]).squeeze(-1)
    # Min-K%++: standardize each token's log-prob by the model's own distribution at that step
    p = logp.exp()
    mu = (p * logp).sum(-1)
    sigma = ((p * logp.square()).sum(-1) - mu.square()).clamp_min(1e-12).sqrt()
    n = max(1, int(len(tok) * k))
    return {
        "loss": tok.mean().item(),  # -loss
        "min_k": tok.topk(n, largest=False).values.mean().item(),
        "min_k_pp": ((tok - mu) / sigma).topk(n, largest=False).values.mean().item(),
    }


class Scorer:
    def __init__(self, model: PreTrainedModel, tok: PreTrainedTokenizerBase, max_len: int) -> None:
        self.model, self.tok, self.max_len = model, tok, max_len

    def _ids(self, text: str) -> torch.Tensor:
        return self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).input_ids[0].to(self.model.device)

    @torch.no_grad()
    def score(self, text: str, k: float) -> dict[str, float] | None:
        ids = self._ids(text)
        if len(ids) < 2:
            return None
        logits = self.model(ids[None]).logits[0, :-1]
        s = token_scores(logits, ids[1:], k)
        # zlib ratio (Carlini et al. 2021): log-perplexity normalized by how compressible the text is
        s["zlib"] = s["loss"] / len(zlib.compress(text.encode("utf-8")))
        return s

    @torch.no_grad()
    def verbatim(self, text: str, prefix: int, suffix: int) -> float | None:
        """Fraction of the true suffix tokens reproduced by greedy decoding."""
        ids = self._ids(text)
        if len(ids) < prefix + suffix:
            return None
        out = self.model.generate(
            ids[None, :prefix], max_new_tokens=suffix, do_sample=False, pad_token_id=self.tok.eos_token_id
        )[0, prefix : prefix + suffix]
        target = ids[prefix : prefix + suffix]
        return (out[: len(target)] == target[: len(out)]).float().sum().item() / suffix

    def finetune(self, texts: list[str], steps: int, lr: float) -> None:
        """Brief LoRA fine-tune in place (FSD). Uses only texts outside the eval sets."""
        from peft import LoraConfig, get_peft_model

        self.model = get_peft_model(self.model, LoraConfig(r=8, lora_alpha=16, target_modules="all-linear"))
        opt = torch.optim.AdamW((p for p in self.model.parameters() if p.requires_grad), lr=lr)
        self.model.train()
        for step in range(steps):
            ids = self._ids(texts[step % len(texts)])[None]
            self.model(ids, labels=ids).loss.backward()
            opt.step()
            opt.zero_grad()
        self.model.eval()


def compare(suspect: list[float], control: list[float]) -> dict[str, float]:
    """AUC = P(suspect score > control score); p-value for 'suspect is more member-like'."""
    u, p = mannwhitneyu(suspect, control, alternative="greater")
    return {"auc": u / (len(suspect) * len(control)), "p_value": p, "n_suspect": len(suspect), "n_control": len(control)}


def collect(texts: list[str], fn: Callable[[str], dict[str, float] | float | None]) -> list:
    return [r for r in map(fn, texts) if r is not None]


def run(args: argparse.Namespace) -> dict[str, dict[str, float]]:
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto").to(args.device).eval()
    sc = Scorer(model, tok, args.max_len)

    suspect = load_texts(args.suspect)[: args.limit]
    control = load_texts(args.control)
    if args.finetune_steps:
        # Split control: first half is the fine-tune calibration set, never scored
        half = len(control) // 2
        calib, control = control[:half], control[half:]
    control = control[: args.limit]

    s_scores = collect(suspect, lambda t: sc.score(t, args.k))
    c_scores = collect(control, lambda t: sc.score(t, args.k))
    results = {m: compare([s[m] for s in s_scores], [c[m] for c in c_scores]) for m in ("loss", "zlib", "min_k", "min_k_pp")}

    v = lambda t: sc.verbatim(t, args.prefix, args.suffix)
    s_v, c_v = collect(suspect, v), collect(control, v)
    if s_v and c_v:
        # Mostly-zero scores make the rank test weak; full reproductions are the strong signal
        results["verbatim"] = compare(s_v, c_v) | {
            "suspect_exact": sum(x == 1 for x in s_v) / len(s_v),
            "control_exact": sum(x == 1 for x in c_v) / len(c_v),
        }

    if args.finetune_steps:
        sc.finetune(calib, args.finetune_steps, args.lr)
        # Score = -(loss drop) = after - before in log-prob space: seen texts drop less
        s_after = collect(suspect, lambda t: sc.score(t, args.k))
        c_after = collect(control, lambda t: sc.score(t, args.k))
        results["fsd"] = compare(
            [b["loss"] - a["loss"] for b, a in zip(s_scores, s_after)],
            [b["loss"] - a["loss"] for b, a in zip(c_scores, c_after)],
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id or local path (causal LM)")
    ap.add_argument("--suspect", type=Path, required=True, help=".txt (one per line) or .jsonl with 'text'")
    ap.add_argument("--control", type=Path, required=True, help="same format; known NOT in training data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=500, help="max samples per set")
    ap.add_argument("--k", type=float, default=0.2, help="fraction for Min-K%% / Min-K%%++")
    ap.add_argument("--prefix", type=int, default=32, help="verbatim test prefix tokens")
    ap.add_argument("--suffix", type=int, default=32, help="verbatim test suffix tokens")
    ap.add_argument("--finetune-steps", type=int, default=0, help=">0 enables FSD (needs peft); uses half of control")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, help="write results JSON here")
    args = ap.parse_args()

    results = run(args)
    print(f"{'metric':<10} {'AUC':>6} {'p-value':>10}")
    for m, r in results.items():
        print(f"{m:<10} {r['auc']:>6.3f} {r['p_value']:>10.2e}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
