"""Task-agnostic comparison of two models' predictions (the `basediff compare` command).

No torch, no numpy: only the standard library. The payments study in basediff/eval
uses its own task-specific grader; this package works on any JSONL predictions.
"""
from basediff.core.compare import compare_files
from basediff.core.io import BasediffError

__all__ = ["compare_files", "BasediffError"]
