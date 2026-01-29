from __future__ import annotations
import json
from typing import Any, Dict, Tuple
from pathlib import Path


def deep_merge(template: Dict[str, Any], overrides: Dict[str, Any]):
    """
    Recursively merge two dictionaries, with values from 'overrides' taking precedence.
    """
    result = template.copy()
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result

def merge_template_with_overrides(template_path: str | Path, overrides: Dict[str, Any]) -> Tuple[Dict[str, Any], str, str]:
    """
    Load a JSON template from the given path and merge it with the provided overrides.
    """
    with open(template_path, 'r', encoding='utf-8') as f:
        template_dict = json.load(f)

    merged_config = deep_merge(template_dict, overrides)
    merged_json = json.dumps(merged_config)
    return merged_config, merged_json, json.dumps(template_dict)
