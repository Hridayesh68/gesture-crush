"""Core Match-3 puzzle engine and animation primitives."""

from .animations import AnimationManager, ClearAnim, FallAnim, FloatingText, Particle, Shockwave, SwapAnim
from .board import FallMove, Gem, Match3Board, MatchGroup, MatchResolution, SpecialType, SwapOutcome

__all__ = [
    "AnimationManager",
    "ClearAnim",
    "FallAnim",
    "FallMove",
    "FloatingText",
    "Gem",
    "Match3Board",
    "MatchGroup",
    "MatchResolution",
    "Particle",
    "Shockwave",
    "SpecialType",
    "SwapAnim",
    "SwapOutcome",
]
