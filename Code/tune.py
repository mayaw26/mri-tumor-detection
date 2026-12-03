# hyperparameter tuning for convnext-tiny with optuna (tpe sampler = bayesian optimization)
# trials are scored on the validation set, then the best settings get retrained
# with 3 seeds and tested once on the test set

import argparse
import json
from pathlib import Path

import optuna
from optuna.trial import TrialState

from train import MODEL_NAME, build_parser, load_data, summarize, train_one

TUNE_EPOCHS = 15  # shorter runs while tuning, the final run uses --epochs (30)
TUNE_SEED = 0


def sample_params(trial):
    # the 4 settings we're tuning and the range each one can come from
    return {
        "lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True),
        "wd": trial.suggest_float("wd", 1e-3, 1e-1, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        "drop_path": trial.suggest_float("drop_path", 0.0, 0.3),
        "batch_size": 32,
    }


def get_args():
    # same arguments as train.py plus a few for tuning
    parser = argparse.ArgumentParser(parents=[build_parser()], add_help=False, conflict_handler="resolve")
    parser.add_argument("--n_trials", type=int, default=10)
    parser.add_argument("--n_startup", type=int, default=3)  # random trials before tpe kicks in
    parser.add_argument("--tune_epochs", type=int, default=TUNE_EPOCHS)
    parser.add_argument("--no_prune", action="store_true")
    parser.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--redo_final", action="store_true")
    return parser.parse_args()


def tune(args, splits):
    tune_dir = Path(args.out) / "tuning" / MODEL_NAME
    tune_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=args.n_startup, multivariate=True)
    if args.no_prune:
        pruner = optuna.pruners.NopPruner()
    else:
        # after 6 epochs, stop a trial if it's doing worse than the median of earlier trials
        pruner = optuna.pruners.MedianPruner(n_startup_trials=args.n_startup, n_warmup_steps=6)

    # the study is saved to a sqlite file, that's what lets us resume
    db_path = (tune_dir / "optuna.db").resolve()
    study = optuna.create_study(study_name=MODEL_NAME, direction="maximize", load_if_exists=True,
                                storage=f"sqlite:///{db_path}", sampler=sampler, pruner=pruner)

    def objective(trial):
        params = sample_params(trial)

        def report(step, val_f1):
            trial.report(val_f1, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        # copy the args and swap in this trial's settings
        trial_args = argparse.Namespace(**vars(args))
        for key, value in params.items():
            setattr(trial_args, key, value)
        trial_args.epochs = args.tune_epochs
        trial_args.no_test = True
        trial_args.keep_ckpt = False
        trial_args.report = report

        trial_dir = tune_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(exist_ok=True)
        print(f"\n[{MODEL_NAME}] trial {trial.number + 1}/{args.n_trials}: "
              f"lr={params['lr']:.3g}, wd={params['wd']:.3g}, "
              f"label_smoothing={params['label_smoothing']:.3g}, drop_path={params['drop_path']:.3g}")
        result = train_one(trial_args, splits, TUNE_SEED, trial_dir)
        return result["best_val_macroF1"]

    # count trials already done (from a previous run) so we only run the rest
    finished = [t for t in study.trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    remaining = max(0, args.n_trials - len(finished))
    print(f"\n=== {MODEL_NAME}: {len(finished)} trials done, {remaining} to go ===")
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    trials.to_csv(tune_dir / "trials.csv", index=False)
    print(trials.sort_values("value", ascending=False).head(10).to_string(index=False))
    return study


def main():
    args = get_args()
    splits = load_data(args)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    out_dir = Path(args.out) / MODEL_NAME
    if (out_dir / "results.json").exists() and not args.redo_final:
        print(f"skipping, {MODEL_NAME} is already finished ({out_dir / 'results.json'})")
        return

    study = tune(args, splits)
    best = dict(study.best_params)
    best["batch_size"] = 32
    print(f"\nBest on val: {best}  (val macro-F1 {study.best_value:.4f})")

    # retrain the best settings with 3 seeds, this time with a test evaluation at the end
    final_args = argparse.Namespace(**vars(args))
    for key, value in best.items():
        setattr(final_args, key, value)
    final_args.no_test = False

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.final_seeds:
        results.append(train_one(final_args, splits, seed, out_dir))

    summary = summarize(results)
    print(f"\n{MODEL_NAME} FINAL: " + "  ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()))

    with open(out_dir / "results.json", "w") as f:
        json.dump({"best_config": best, "best_val_macroF1": study.best_value,
                   "n_trials": len(study.trials), "search": "Optuna TPE + MedianPruner",
                   "args": vars(final_args), "summary": summary, "runs": results},
                  f, indent=2, default=str)


if __name__ == "__main__":
    main()
