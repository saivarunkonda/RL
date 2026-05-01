"""
Validation module for the trading system.
"""

from .walk_forward import WalkForwardValidator, WalkForwardConfig

__all__ = [
    'WalkForwardValidator',
    'WalkForwardConfig'
]
