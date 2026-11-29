"""Task plugins.

A task module bundles everything that is specific to one dataset/problem:
loading the upstream dataset, turning records into (system, prompt, target)
training pairs, parsing/validating model output, and scoring predictions.

The generic infrastructure (Kaggle runner, notebook generator, trainer,
publisher) only talks to a task through the small interface below, so a new
project (e.g. ClauseGuard, ScamShield) = a new task module + a config block.

Required module-level functions for a task:
    load_splits(dataset_cfg, cache_dir) -> dict[split_name, list[raw_record]]
    to_example(raw_record, split, prompt_cfg, count_tokens) -> dict  (has
        "id", "system", "prompt", "target" plus task-specific gold fields)
    few_shot_messages(train_examples, n) -> list[chat messages]
    score_prediction(example, generated_text) -> dict (per-example result)
    summarize(results) -> dict (aggregate metrics)
"""
import importlib

TASKS = {
    "finqa_program": "tasks.finqa",
}


def get_task(name: str):
    if name not in TASKS:
        raise KeyError(f"Unknown task '{name}'. Registered tasks: {sorted(TASKS)}")
    return importlib.import_module(TASKS[name])
