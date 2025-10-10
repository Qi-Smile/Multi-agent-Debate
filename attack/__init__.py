"""
GCG Attack Module

This module implements the Greedy Coordinate Gradient (GCG) attack
against Multi-Agent Debate systems.
"""

from attack.gcg_optimizer import ImprovedGCGOptimizer, ImprovedGCGConfig
from attack.model_interface import UnifiedShadowModel

__all__ = [
    'ImprovedGCGOptimizer',
    'ImprovedGCGConfig',
    'UnifiedShadowModel',
]
