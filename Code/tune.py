import argparse
import json
from pathlib import Path

import optuna
from optuna.trial import TrialState

from train import build_parser, load_splits, summarize, train_one

TUNE_EPOCHS = 15
TUNE_SEED = 0


def sample_params(trial, model_name):
    # transformers usually need a lower learning rate
    is_transformer = "swin" in model_name or "deit" in model_name or "vit" in model_name
    if is_transformer:
        lr = trial.suggest_float("lr", 5e-6, 2e-4, log=True)
    else:
        lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)

    return {
        "lr": lr,
        "wd": trial.suggest_float("wd", 1e-3, 1e-1, log=True),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        "drop_path": trial.suggest_float("drop_path", 0.0, 0.3),
        "batch_size": 32,
        "img_size": 224,
    }


def get_args():
    parser = argparse.ArgumentParser(parents=[build_parser()], add_help=False, conflict_handler="resolve")
    parser.add_argument("--models", nargs="+",
                        default=["convnext_tiny.fb_in22k_ft_in1k", "efficientnet_b0.ra_in1k"])
    parser.add_argument("--n_trials", type=int, default=15)
    parser.add_argument("--n_startup", type=int, default=5, help="random trials before TPE starts")
    parser.add_argument("--tune_epochs", type=int, default=TUNE_EPOCHS)
    parser.add_argument("--no_prune", action="store_true")
    parser.add_argument("--final_seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--redo_final", action="store_true")
    return parser.parse_args()


def tune_model(args, df, model_name):
    tune_dir = Path(args.out) / "tuning" / model_name
    tune_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=args.n_startup, multivariate=True)
    if args.no_prune:
        pruner = optuna.pruners.NopPruner()
    else:
        # stop a trial if it's below the median of earlier trials after 6 epochs
        pruner = optuna.pruners.MedianPruner(n_startup_trials=args.n_startup, n_warmup_steps=6)

    # saving the study to sqlite is what lets us resume
    db_path = (tune_dir / "optuna.db").resolve()
    study = optuna.create_study(study_name=model_name, direction="maximize", load_if_exists=True,
                                storage=f"sqlite:///{db_path}", sampler=sampler, pruner=pruner)

    def objective(trial):
        params = sample_params(trial, model_name)

        def report(step, val_f1):
            trial.report(val_f1, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial_args = argparse.Namespace(**vars(args))
        for key, value in params.items():
            setattr(trial_args, key, value)
        trial_args.model = model_name
        trial_args.epochs = args.tune_epochs
        trial_args.no_test = True
        trial_args.keep_ckpt = False
        trial_args.report = report

        trial_dir = tune_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(exist_ok=True)
        print(f"\n[{model_name}] trial {trial.number + 1}/{args.n_trials}: "
              f"lr={params['lr']:.3g}, wd={params['wd']:.3g}, "
              f"label_smoothing={params['label_smoothing']:.3g}, drop_path={params['drop_path']:.3g}")
        result = train_one(trial_args, df, TUNE_SEED, trial_dir)
        return result["best_val_macroF1"]

    finished = [t for t in study.trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    remaining = max(0, args.n_trials - len(finished))
    print(f"\n=== {model_name}: {len(finished)} trials done, {remaining} to go ===")
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    trials = study.trials_dataframe(attrs=("number", "value", "params", "state"))
    trials.to_csv(tune_dir / "trials.csv", index=False)
    print(trials.sort_values("value", ascending=False).head(10).to_string(index=False))
    return study


def main():
    args = get_args()
    df = load_splits(args)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for model_name in args.models:
        out_dir = Path(args.out) / model_name
        if (out_dir / "results.json").exists() and not args.redo_final:
            print(f"skipping {model_name}, already finished")
            continue

        study = tune_model(args, df, model_name)
        best = dict(study.best_params)
        best["batch_size"] = 32
        best["img_size"] = 224
        print(f"\nBest on val: {best}  (val macro-F1 {study.best_value:.4f})")

        # retrain the best settings with 3 seeds and evaluate on the test set
        final_args = argparse.Namespace(**vars(args))
        for key, value in best.items():
            setattr(final_args, key, value)
        final_args.model = model_name
        final_args.no_test = False

        out_dir.mkdir(parents=True, exist_ok=True)
        results = [train_one(final_args, df, seed, out_dir) for seed in args.final_seeds]
        summary = summarize(results)
        print(f"\n{model_name} FINAL: " + "  ".join(f"{k} {m:.4f}±{s:.4f}" for k, (m, s) in summary.items()))

        with open(out_dir / "results.json", "w") as f:
            json.dump({"best_config": best, "best_val_macroF1": study.best_value,
                       "n_trials": len(study.trials), "search": "Optuna TPE + MedianPruner",
                       "args": vars(final_args), "summary": summary, "runs": results},
                      f, indent=2, default=str)


if __name__ == "__main__":
    main()
