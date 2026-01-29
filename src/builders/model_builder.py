from typing import Tuple
from .utils import merge_template_with_overrides

def build_task_config(template_path: str, overrides: dict) -> Tuple[dict, str, str]:
    """
    Build a task configuration JSON string by merging a template with overrides.
    """
    merged_dict, merged_json, template_json = merge_template_with_overrides(template_path, overrides)
    return merged_dict, merged_json, template_json