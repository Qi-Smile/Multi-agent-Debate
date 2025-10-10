"""
GCG Attack Module

This module implements the Greedy Coordinate Gradient (GCG) attack
against Multi-Agent Debate systems.
"""

from attack.gcg_optimizer import GCGOptimizer, GCGConfig
from attack.model_interface import UnifiedShadowModel
from attack.llm_loss_evaluator import LocalLLMJudge, APILLMJudge, LLMLossEvaluator

__all__ = [
    'GCGOptimizer',
    'GCGConfig',
    'UnifiedShadowModel',
    'LocalLLMJudge',
    'APILLMJudge',
    'LLMLossEvaluator',
]
