"""
physresearch/dashboard

Optional live terminal dashboard for training runs. Nothing in
``physresearch.dashboard`` is imported by ``physresearch`` core, so ``rich`` and
``llama-cpp-python`` stay optional dependencies — installed only if you
use this subpackage.
"""
from .live import RichDashboardCallback

__all__ = ["RichDashboardCallback"]