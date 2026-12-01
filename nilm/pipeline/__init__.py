"""Lazy public API for isolated single-user and pooled pipelines.

Importing one pipeline does not eagerly load the other pipeline's orchestrator
or configuration implementation.
"""

_SINGLE_USER_EXPORTS = {"run_user_train", "run_user_infer"}
_POOLED_EXPORTS = {"run_pooled_train", "run_pooled_infer", "latest_universal_dir"}
_BATCH_EXPORTS = {"run_batch"}
_CONFIG_EXPORTS = {"load_time_filter_config", "list_user_keys", "resolve_user_config"}


def __getattr__(name: str):
    if name in _SINGLE_USER_EXPORTS:
        from nilm.pipeline import user_task
        return getattr(user_task, name)
    if name in _POOLED_EXPORTS:
        from nilm.pipeline import pooled_task
        return getattr(pooled_task, name)
    if name in _BATCH_EXPORTS:
        from nilm.pipeline import batch
        return getattr(batch, name)
    if name in _CONFIG_EXPORTS:
        from nilm.pipeline import user_config
        return getattr(user_config, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_SINGLE_USER_EXPORTS | _POOLED_EXPORTS | _BATCH_EXPORTS | _CONFIG_EXPORTS)
