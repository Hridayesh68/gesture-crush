"""Core Match-3 bubble puzzle engine and animation primitives."""

from .animations import (
    AnimationManager,
    BubblePopRing,
    ClearAnim,
    FallAnim,
    FloatingText,
    Particle,
    Shockwave,
    SwapAnim,
)
from .board import FallMove, Gem, Match3Board, MatchGroup, MatchResolution, SpecialType, SwapOutcome

__all__ = [
    "AnimationManager",
    "BubblePopRing",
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
