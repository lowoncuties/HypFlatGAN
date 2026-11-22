"""Stuck starts across all training runs (post hoc, from the trainers' own training_log.jsonl).

Definition: a run is stuck at its start if, at some logged update after the first within the reconstruction-only
warm-up (updates 2-5000), the reconstruction (L1) loss is at least 0.1 while the generator gradient norm is below 10:
a large error with no learning signal. (A first version used the gradient norm alone; it also flagged Euclidean runs
whose loss was already low, because Euclidean gradient norms are smaller in scale, so the loss condition was added.)
It recovers at the first later logged update whose L1 loss is below 0.06. Initialization class from the run id: "_ee_" runs use the
Euclidean initialization, "_he_" runs the calibrated hyperbolic one (flat and reduced forms included), except arms
A3/A4 (a3kaiming, a4euclidend), which use Kaiming initialization and are listed separately.
Only runs whose log reaches update 5000 are counted; *_interrupted_* directories are skipped.

Usage (on the server): python3 scan_saturated_starts.py <training_log.jsonl> ... > saturated_starts.csv
"""
import csv
import json
import sys

WARMUP, GRAD_DEAD, L1_STUCK, L1_RECOVERED = 5000, 10.0, 0.1, 0.06


def init_class(run):
    if "a3kaiming" in run or "a4euclidend" in run:
        return "kaiming"
    return "euclidean" if "_ee_" in run else "hyperbolic_calibrated"


def scan(path):
    run = path.split("/")[-3]
    if "_interrupted_" in run:
        return None
    rows = [json.loads(line) for line in open(path)]
    if max(r["step"] for r in rows) < WARMUP:
        return None
    warm = [r for r in rows if r["step"] <= WARMUP]
    dead = [r["step"] for r in warm if r["step"] > 1 and r["generator_gradient_norm"] < GRAD_DEAD
            and r["reconstruction_loss"] >= L1_STUCK]
    first_dead = dead[0] if dead else None
    recovered = None
    if first_dead is not None:
        recovered = next((r["step"] for r in rows if r["step"] > first_dead
                          and r["reconstruction_loss"] < L1_RECOVERED), None)
    return {"run": run, "init": init_class(run), "step1_grad_norm": round(rows[0]["generator_gradient_norm"], 1),
            "min_warmup_grad_norm": round(min(r["generator_gradient_norm"] for r in warm), 4),
            "stuck_start": first_dead is not None, "first_dead_step": first_dead,
            "recovered_step": recovered, "final_step": rows[-1]["step"],
            "final_l1": round(rows[-1]["reconstruction_loss"], 4)}


def main():
    out = [r for r in (scan(p) for p in sys.argv[1:]) if r]
    w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(sorted(out, key=lambda r: r["run"]))
    for cls in ("hyperbolic_calibrated", "euclidean", "kaiming"):
        g = [r for r in out if r["init"] == cls]
        n_sat = sum(r["stuck_start"] for r in g)
        n_never = sum(r["stuck_start"] and r["recovered_step"] is None for r in g)
        print(f"# {cls}: {n_sat}/{len(g)} stuck starts, {n_never} never recovered", file=sys.stderr)


if __name__ == "__main__":
    main()
