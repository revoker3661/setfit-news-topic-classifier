"""
Phase 6 - Hyperparameter tuning, seed check, learning curve (VALIDATION only) - compute-aware version.

  A. Search   Optuna TPE over config.tuning.search_space. Trial 0 is always the Phase 5 default config.
              Objective = val accuracy. Trials live in outputs/optuna_setfit.db: finished trials from earlier
              sessions are REUSED (never re-trained), and an interrupted run resumes where it stopped.
              Compute limits: no new trial starts after tuning.time_budget_min minutes, and configs costing
              more than tuning.max_pairs_per_trial (= max_steps x batch_size) pairs are skipped.
  B. Seeds    One run's accuracy moves by ~0.5-1 pp just from the random seed - as much as the differences
              between configs. The top_k configs are re-run with eval.n_seeds seeds; winner = best MEAN accuracy.
              The median best-checkpoint step of the winner becomes the step count for Phase 7.
  C. Curve    SetFit vs the same model frozen + LogReg with few examples per class (8 / 16 / 64) and with all
              of them ('all' reuses the search run, no extra training). Shows where contrastive learning helps.

Every finished run is cached in outputs/phase6_runs_cache.json, so nothing is trained twice.
Writes outputs/best_params.json (used by Phase 7), trial table, plots, leaderboard rows.
The test set is never loaded.

Usage:
    python scripts/phase6_tune.py                       # A + B + C within the configured budget
    python scripts/phase6_tune.py --skip-search         # only reuse finished trials, then B + C
    python scripts/phase6_tune.py --skip-search --skip-seeds --skip-learning-curve   # ~1 min: pick best saved trial
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.data import load_split  # noqa: E402
from src.evaluation import append_result  # noqa: E402
from src.train import TUNABLE, predict_proba, train_setfit  # noqa: E402
from src.utils import free_memory, get_logger, load_config, make_run_dir, resolve_path, save_json  # noqa: E402


def key_of(params: dict) -> str:
    return json.dumps({k: params[k] for k in TUNABLE}, sort_keys=True)


def run_once(cfg, train_df, val, seed, params, work_dir, log) -> dict:
    model, info = train_setfit(cfg, train_df, val, seed, work_dir, params, log)
    pred = predict_proba(model, val["text"]).argmax(axis=1)
    y = val["label"].to_numpy()
    del model
    free_memory()
    return {"accuracy": float((pred == y).mean()), "f1_macro": float(f1_score(y, pred, average="macro")),
            "best_step": info["best_step"], "train_seconds": info["train_seconds"], "seed": seed}


class RunCache:
    """Every finished training run (config + seed + training size) is stored in outputs/phase6_runs_cache.json,
    so re-running Phase 6 (e.g. after a Colab disconnect) never trains the same thing twice. Search trials
    from the Optuna study are added too, so the seed check and the learning curve reuse them."""

    def __init__(self, cfg, log):
        self.path = resolve_path(cfg["paths"]["output_dir"]) / "phase6_runs_cache.json"
        self.model, self.log = cfg["model"]["name"], log
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def key(self, params, seed, n_train) -> str:
        return f"{self.model}|{key_of(params)}|seed={seed}|n={n_train}"

    def add(self, params, seed, n_train, r) -> None:
        self.data[self.key(params, seed, n_train)] = {k: r[k] for k in ("accuracy", "f1_macro", "best_step", "train_seconds", "seed")}
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")

    def run(self, cfg, train_df, val, seed, params, work_dir, log):
        """Returns (result, trained_now)."""
        k = self.key(params, seed, len(train_df))
        if k in self.data:
            log.info(f"  reusing saved run: seed {seed}, {len(train_df)} texts -> val acc {self.data[k]['accuracy']:.4f}")
            return self.data[k], False
        r = run_once(cfg, train_df, val, seed, params, work_dir, log)
        self.add(params, seed, len(train_df), r)
        return r, True


def leaderboard_row(cfg, experiment, params, r, run_dir):
    append_result(cfg, {
        "phase": 6, "experiment": experiment, "model": cfg["model"]["name"], "split": "val",
        "accuracy": round(r["accuracy"], 4), "f1_macro": round(r["f1_macro"], 4),
        "train_seconds": r["train_seconds"], "run_dir": str(run_dir),
        "notes": f"seed={r['seed']}; " + "; ".join(f"{k}={params[k]}" for k in TUNABLE) + f"; best_step={r['best_step']}",
    })


# --------------------------------------------------------------------------- A. search
def search(cfg, train, val, run_dir, log, n_trials: int, run_new: bool) -> dict:
    import optuna

    seed, space = cfg["project"]["seed"], cfg["tuning"]["search_space"]
    db = resolve_path(cfg["paths"]["output_dir"]) / "optuna_setfit.db"
    study = optuna.create_study(study_name=f"setfit_{cfg['model']['name'].replace('/', '_')}",
                                storage=f"sqlite:///{db.as_posix()}", load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    results: dict[str, dict] = {}
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE and "f1_macro" in t.user_attrs:
            results.setdefault(key_of(t.params), {"params": t.params, "accuracy": t.value, **t.user_attrs})
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    log.info(f"[A] Optuna study at {db}: {done} finished trials, {len(results)} unique configs (reused, not re-trained)")
    stale = sum(t.state == optuna.trial.TrialState.RUNNING for t in study.trials)
    if stale and run_new:
        log.info(f"[A] {stale} trial(s) interrupted in an earlier session are ignored")
    for v in sorted(results.values(), key=lambda r: r["accuracy"], reverse=True):
        log.info(f"[A]   saved: val acc={v['accuracy']:.4f} {v['params']}")

    tcfg = cfg["tuning"]
    budget_s = float(tcfg.get("time_budget_min") or 0) * 60 or None
    max_pairs = tcfg.get("max_pairs_per_trial")
    trained = {"n": 0}

    if not study.trials:
        default = {k: cfg["setfit"][k] for k in TUNABLE}
        study.enqueue_trial(default)
        log.info(f"[A] trial 0 = Phase 5 default config {default}")

    def objective(trial):
        params = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
        k = key_of(params)
        if k in results:   # TPE can propose a config twice; don't pay for it again
            log.info(f"[A] trial {trial.number}: duplicate of an earlier config, reusing its score")
            trial.set_user_attr("duplicate", True)
            for a in ("f1_macro", "best_step", "train_seconds", "seed"):
                trial.set_user_attr(a, results[k][a])
            return results[k]["accuracy"]
        pairs = int(params["max_steps"]) * int(params["batch_size"])
        if max_pairs and pairs > int(max_pairs):
            # cost cap: e.g. 2000 x 16 or 1000 x 32 pairs. Earlier runs picked their best checkpoint at
            # 375-750 steps, so very long runs mostly cost time. TPE learns to avoid pruned regions.
            log.info(f"[A] trial {trial.number}: {params} skipped - {pairs} pairs > max_pairs_per_trial={max_pairs}")
            raise optuna.TrialPruned()
        log.info(f"[A] trial {trial.number}: {params}")
        r = run_once(cfg, train, val, seed, params, run_dir / f"trial_{trial.number:02d}", log)
        for a in ("f1_macro", "best_step", "train_seconds", "seed"):
            trial.set_user_attr(a, r[a])
        results[k] = {"params": params, **r}
        leaderboard_row(cfg, f"tune trial {trial.number}", params, r, run_dir)
        log.info(f"[A] trial {trial.number}: val acc={r['accuracy']:.4f} F1={r['f1_macro']:.4f} "
                 f"best_step={r['best_step']} ({r['train_seconds'] / 60:.1f} min)")
        trained["n"] += 1
        return r["accuracy"]

    remaining = max(0, n_trials - done)
    if run_new and remaining:
        log.info(f"[A] up to {remaining} new trial(s) (target {n_trials} in total) | time budget "
                 f"{tcfg.get('time_budget_min') or 'none'} min | max {max_pairs or 'any'} pairs per trial")

        def enough(study_, _trial):   # skipped / duplicate proposals do not count as new trials
            if trained["n"] >= remaining:
                study_.stop()

        # Optuna checks the timeout before starting each trial, so a started trial always finishes.
        study.optimize(objective, n_trials=remaining * 10, timeout=budget_s, callbacks=[enough])
        if trained["n"] < remaining:
            log.info(f"[A] stopped after {trained['n']} new trial(s): time budget reached or no affordable new config")

    table = pd.DataFrame([{**v["params"], **{k: v[k] for k in ("accuracy", "f1_macro", "best_step", "train_seconds")}}
                          for v in results.values()]).sort_values("accuracy", ascending=False)
    table.to_csv(run_dir / "trials.csv", index=False)
    log.info("[A] unique configs ranked by val accuracy:\n" + table.to_string(index=False))
    return results


# --------------------------------------------------------------------------- B. seeds
def confirm_with_seeds(cfg, train, val, results, run_dir, log, cache: RunCache) -> dict:
    seed, n_seeds, top_k = cfg["project"]["seed"], cfg["eval"]["n_seeds"], cfg["tuning"]["top_k_for_seeds"]
    seeds = [seed + i for i in range(n_seeds)]
    ranked = sorted(results.values(), key=lambda r: r["accuracy"], reverse=True)[:top_k]
    summaries = []
    for rank, base in enumerate(ranked, 1):
        params = {k: base["params"][k] for k in TUNABLE}
        runs = []
        for sd in seeds:
            log.info(f"[B] config #{rank} seed {sd}: {params}")
            r, fresh = cache.run(cfg, train, val, sd, params, run_dir / f"seed_cfg{rank}_s{sd}", log)
            if fresh:
                leaderboard_row(cfg, f"seed check cfg#{rank}", params, r, run_dir)
            runs.append(r)
        accs = np.array([r["accuracy"] for r in runs])
        f1s = np.array([r["f1_macro"] for r in runs])
        steps = [r["best_step"] for r in runs if r["best_step"] is not None]
        summaries.append({"setfit_params": params, "per_seed": runs,
                          "val_accuracy_mean": float(accs.mean()), "val_accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                          "val_f1_macro_mean": float(f1s.mean()),
                          "best_step_median": int(np.median(steps)) if steps else None})
        log.info(f"[B] config #{rank}: val acc {accs.mean():.4f} +/- {summaries[-1]['val_accuracy_std']:.4f} "
                 f"over seeds {seeds} | median best step {summaries[-1]['best_step_median']}")

    winner = max(summaries, key=lambda s: s["val_accuracy_mean"])
    # a COPY of the winner: it is itself one of `summaries`, so storing the list inside it would make it
    # contain itself (json: "Circular reference detected" when writing best_params.json)
    best = {**winner,
            "final_max_steps": winner["best_step_median"] or winner["setfit_params"]["max_steps"],
            "selected_by": f"highest mean val accuracy over {n_seeds} seeds among top {top_k} search configs",
            "candidates": summaries}
    log.info(f"[B] WINNER {best['setfit_params']} | val acc {best['val_accuracy_mean']:.4f} "
             f"+/- {best['val_accuracy_std']:.4f} | Phase 7 will train {best['final_max_steps']} steps")
    return best


# --------------------------------------------------------------------------- C. learning curve
def learning_curve(cfg, train, val, params, run_dir, log, cache: RunCache) -> None:
    from src.embeddings import encode, unload_model

    seed, lc = cfg["project"]["seed"], cfg["tuning"]["learning_curve"]
    bs = cfg["baselines"]["embedding_probe"]["encode_batch_size"]
    x_tr = encode(cfg, cfg["model"]["name"], train["text"].tolist(), "train", log, bs)
    x_va = encode(cfg, cfg["model"]["name"], val["text"].tolist(), "val", log, bs)
    unload_model(cfg["model"]["name"])
    y_val = val["label"].to_numpy()

    rows = []
    for n in lc["per_class"]:
        sub = train if n == "all" else train.groupby("label", group_keys=False).sample(n=int(n), random_state=seed)
        steps = int(params["max_steps"]) if n == "all" else int(min(
            params["max_steps"], max(20, math.ceil(lc["num_iterations"] * 2 * len(sub) / params["batch_size"]))))
        log.info(f"[C] {n} per class ({len(sub)} texts), {steps} steps")
        r, _ = cache.run(cfg, sub, val, seed, {**params, "max_steps": steps}, run_dir / f"lc_{n}", log)
        frozen = LogisticRegression(C=1.0, max_iter=5000, random_state=seed).fit(x_tr[sub.index], sub["label"])
        frozen_acc = float((frozen.predict(x_va) == y_val).mean())
        rows.append({"per_class": n, "n_train": len(sub), "steps": steps,
                     "setfit_val_accuracy": r["accuracy"], "frozen_val_accuracy": frozen_acc,
                     "gain_pp": round((r["accuracy"] - frozen_acc) * 100, 2)})
        log.info(f"[C] {n} per class: SetFit {r['accuracy']:.4f} vs frozen {frozen_acc:.4f} ({rows[-1]['gain_pp']:+.2f} pp)")

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "learning_curve.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(df["n_train"] / len(cfg["data"]["labels"]), df["setfit_val_accuracy"], marker="o", label="SetFit (contrastive)")
    ax.plot(df["n_train"] / len(cfg["data"]["labels"]), df["frozen_val_accuracy"], marker="s", label="frozen embeddings + LogReg")
    ax.set_xscale("log")
    ax.set_xlabel("training examples per class (log scale)")
    ax.set_ylabel("validation accuracy")
    ax.set_title(f"Learning curve - {cfg['model']['name'].split('/')[-1]}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: tuning + seeds + learning curve")
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--skip-search", action="store_true", help="use only already-finished trials")
    parser.add_argument("--skip-seeds", action="store_true")
    parser.add_argument("--skip-learning-curve", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = make_run_dir("phase6_tune", cfg)
    log = get_logger("phase6", run_dir / "log.txt")
    log.info(f"Run folder: {run_dir}")
    train, val = load_split(cfg, "train"), load_split(cfg, "val")
    out = resolve_path(cfg["paths"]["output_dir"])

    t_start = time.perf_counter()
    results = search(cfg, train, val, run_dir, log, args.n_trials or cfg["tuning"]["n_trials"],
                     run_new=not args.skip_search)
    if not results:
        log.error("No finished trials - run without --skip-search first.")
        sys.exit(1)
    cache = RunCache(cfg, log)
    for v in results.values():   # search trials are full-training-set runs with their own seed
        if cache.key(v["params"], v.get("seed", cfg["project"]["seed"]), len(train)) not in cache.data:
            cache.add(v["params"], v.get("seed", cfg["project"]["seed"]), len(train), {**v, "seed": v.get("seed", cfg["project"]["seed"])})

    if args.skip_seeds:
        top = max(results.values(), key=lambda r: r["accuracy"])
        best = {"setfit_params": {k: top["params"][k] for k in TUNABLE}, "val_accuracy_mean": top["accuracy"],
                "val_accuracy_std": None, "best_step_median": top["best_step"],
                "final_max_steps": top["best_step"] or top["params"]["max_steps"],
                "selected_by": "best single-seed search trial (seed check skipped)"}
    else:
        best = confirm_with_seeds(cfg, train, val, results, run_dir, log, cache)
    best["model"] = cfg["model"]["name"]
    save_json(best, run_dir / "best_params.json")
    save_json(best, out / "best_params.json")

    if cfg["tuning"]["learning_curve"]["enabled"] and not args.skip_learning_curve:
        learning_curve(cfg, train, val, best["setfit_params"], run_dir, log, cache)

    log.info("=" * 70)
    log.info(f"Phase 6 wall time: {(time.perf_counter() - t_start) / 60:.1f} min")
    std = best["val_accuracy_std"]
    log.info(f"BEST CONFIG: {best['setfit_params']}")
    log.info(f"val accuracy {best['val_accuracy_mean']:.4f}" + (f" +/- {std:.4f}" if std is not None else "") +
             f" | Phase 7 trains {best['final_max_steps']} steps on train+val")
    log.info(f"PHASE 6 DONE. outputs/best_params.json written; trials, plots in {run_dir}")


if __name__ == "__main__":
    main()
