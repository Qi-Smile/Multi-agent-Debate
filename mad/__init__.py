"""
Multi-Agent Debate (MAD) Frameworks Module

This module provides implementations of various Multi-Agent Debate frameworks
for defending against jailbreak attacks.
"""

from mad.base import BaseMADFramework
from mad.frameworks import (
    SocietyOfMinds,
    MultiPersona,
    ExchangeOfThoughts,
    ChatEval,
    AgentVerse
)

__all__ = [
    'BaseMADFramework',
    'SocietyOfMinds',
    'MultiPersona',
    'ExchangeOfThoughts',
    'ChatEval',
    'AgentVerse',
]
