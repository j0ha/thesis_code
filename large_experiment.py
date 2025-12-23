"""Run all experiments with the configured models and settings."""

from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping
from experiments import CoinToss, RealisticSalesRep, StatisticianSalesRep
from model_registry import EXPERIMENT_SETTINGS, GLOBAL_SETTINGS, MODEL_REGISTRY

"""Register existing experiment modules."""
EXPERIMENT_MODULES = {
    "coin_toss": CoinToss,
    "realistic_sales_rep": RealisticSalesRep,
    "statistician_sales_rep": StatisticianSalesRep,
}


def _ensure_output_dir() -> Path:
    """
    Ensure that the output directory exists.
    
    Returns:
        Path: The path to the output directory.
    """
    save_dir = Path(GLOBAL_SETTINGS["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def _build_init_kwargs(config: Mapping[str, object]) -> Dict[str, object]:
    """
    Build initialization keyword arguments for model initialization
    from the model configuration. Excludes keys that are not relevant.
    Args:
        config (Mapping[str, object]): The model configuration.
    Returns:
        Dict[str, object]: The initialization keyword arguments.
    """
    
    excluded_keys = {
        "slug",
        "vendor",
        "provider",
        "model",
        "temperature",
        "input_price_per_million",
        "output_price_per_million",
    }

    init_kwargs = {
        k: v
        for k, v in config.items()
        if k not in excluded_keys | {"api_key_env"}
    }

    api_key_env = config.get("api_key_env")
    if api_key_env:
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable '{api_key_env}' must be set for model "
                f"configuration '{config.get('slug', '<unknown>')}'."
            )
        init_kwargs.setdefault("api_key", api_key)

    return init_kwargs


def _build_output_path(base_dir: Path, experiment_slug: str) -> Path:
    """
    Build the output file path for the experiment results.

    Args:
        base_dir (Path): The base directory for output files.
        experiment_slug (str): The slug identifier for the experiment.

    Returns:
        Path: The full path to the output CSV file.
    """
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return base_dir / f"{experiment_slug}_{timestamp}.csv"


def _init_model_factory(module) -> Callable[[Mapping[str, object]], object]:
    """
    Create a factory function to initialize models for the given experiment module.
    Args:
        module: The experiment module with an `init_llm` function.
    Returns:
        Callable[[Mapping[str, object]], object]: A factory function that initializes models.
    """
    def _factory(config: Mapping[str, object]):
        init_kwargs = _build_init_kwargs(config)
        return module.init_llm(
            model=str(config["model"]),
            temperature=float(config["temperature"]),
            provider=config.get("provider") or None,
            **init_kwargs,
        )

    return _factory


def run_batch() -> List[Dict[str, object]]:
    """
    Run all experiments with all configured models and settings. 
    Returns:
        List[Dict[str, object]]: A list of summaries for each model and experiment run.
    """
    base_dir = _ensure_output_dir()
    run_seed = int(GLOBAL_SETTINGS["seed"])
    model_configs = MODEL_REGISTRY

    all_summaries: List[Dict[str, object]] = []

    for experiment_slug, settings in EXPERIMENT_SETTINGS.items():
        module = EXPERIMENT_MODULES[experiment_slug]
        output_path = _build_output_path(base_dir, experiment_slug)
        init_model = _init_model_factory(module)

        print(f"\n=== Running experiment: {experiment_slug} ===")

        for model_slug in settings["models"]:
            config = model_configs[model_slug]
            print("\n=== Running model:", config["slug"], "===")
            chat_model = init_model(config)
            summary = module.run_experiment(
                chat_model,
                model_name=str(config["model"]),
                temperature=float(config["temperature"]),
                n_trials=int(settings["n_trials"]),
                output_csv=str(output_path),
                seed=run_seed,
                **settings["run_kwargs"],
            )
            summary.update(
                {
                    "slug": config["slug"],
                    "experiment": experiment_slug,
                    "output_csv": str(output_path),
                }
            )
            all_summaries.append(summary)

    return all_summaries


def main() -> None:
    """
    Main entry point for running the batch of experiments.
    """
    summaries = run_batch()
    print("\n=== Batch experiment complete ===")
    for summary in summaries:
        print(
            f"Model {summary['slug']} → file {summary['output_csv']} (seed={summary['seed']}, "
            f"trials={summary['n_trials']})"
        )


if __name__ == "__main__":
    main()
