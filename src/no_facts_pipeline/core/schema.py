"""
core/schema.py

Structural check of the JSON returned by the LLM, before it is saved.
An output that parses but does not have the expected structure (e.g. `{}`)
is a failed call, not an empty article.
"""

BODY_LISTS = ("proposedNSMethods", "proposedKGEModels", "mentionedNSMethods", "mentionedKGEModels")
TRAINING_KEYS = ("learningRate", "epochs", "batchSize", "embeddingDimension", "nsRatio",
                 "optimizers", "lossFunctions", "hardware")
CONFIG_KEYS = ("sourceTable", "Task", "Dataset", "Metric", "KGEModel", "NSMethod", "result")


def _is_list_of(x, types) -> bool:
    return isinstance(x, list) and all(isinstance(v, types) for v in x)


def check_body(data) -> list[str]:
    if not isinstance(data, dict):
        return ["top level is not an object"]
    errors = [f"'{k}' missing or not a list of strings" for k in BODY_LISTS
              if not _is_list_of(data.get(k), str)]
    ts = data.get("trainingSettings")
    if not isinstance(ts, dict):
        errors.append("'trainingSettings' missing or not an object")
    else:
        errors += [f"'trainingSettings.{k}' missing or not a list" for k in TRAINING_KEYS
                   if not _is_list_of(ts.get(k), (str, int, float))]
    repos = data.get("codeRepositories")
    if not isinstance(repos, list) or not all(isinstance(r, dict) and isinstance(r.get("url"), str)
                                              for r in repos):
        errors.append("'codeRepositories' missing or not a list of {url, context}")
    return errors


def check_tables(data) -> list[str]:
    if not isinstance(data, dict):
        return ["top level is not an object"]
    configs = data.get("Configurations")
    if not isinstance(configs, list):
        return ["'Configurations' missing or not a list"]
    errors = []
    for i, c in enumerate(configs):
        if not isinstance(c, dict):
            errors.append(f"Configurations[{i}] is not an object")
            continue
        missing = [k for k in CONFIG_KEYS if k not in c]
        if missing:
            errors.append(f"Configurations[{i}] lacks {', '.join(missing)}")
    return errors


CHECKS = {"body": check_body, "tables": check_tables}
