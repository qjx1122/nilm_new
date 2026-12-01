"""分析模块：训练前置的强制性分析（与建模解耦，独立产出报告）。"""

from nilm.pooled_runtime.analysis.identifiability import identifiability_report
from nilm.pooled_runtime.analysis.branch_sessions import analyze_branch_sessions

__all__ = ["identifiability_report", "analyze_branch_sessions"]
