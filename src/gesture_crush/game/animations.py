"""Smooth tweening animations, particles, and visual effects for GestureCrush."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .board import Gem


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_out_bounce(t: float) -> float:
    t = max(0.0, min(1.0, t))
    if t < 1.0 / 2.75:
        return 7.5625 * t * t
    if t < 2.0 / 2.75:
        t -= 1.5 / 2.75
        return 7.5625 * t * t + 0.75
    if t < 2.5 / 2.75:
        t -= 2.25 / 2.75
        return 7.5625 * t * t + 0.9375
    t -= 2.625 / 2.75
    return 7.5625 * t * t + 0.984375


@dataclass
class SwapAnim:
    """Animates two gems trading positions (with optional bounce-back if invalid)."""

    pos_a: tuple[int, int]
    pos_b: tuple[int, int]
    gem_a: Gem
    gem_b: Gem
    duration: float
    revert: bool = False
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.duration

    @property
    def progress(self) -> float:
        t = min(1.0, self.elapsed / max(1e-5, self.duration))
        if self.revert:
            # Move halfway and bounce back
            return math.sin(t * math.pi) * 0.55
        return ease_out_cubic(t)


@dataclass
class FallAnim:
    """Animates a single gem dropping from `from_row` to `to_row`."""

    col: int
    from_row: float
    to_row: int
    gem: Gem
    duration: float
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.duration

    @property
    def current_row(self) -> float:
        t = min(1.0, self.elapsed / max(1e-5, self.duration))
        return self.from_row + (self.to_row - self.from_row) * ease_out_bounce(t)


@dataclass
class ClearAnim:
    """Animates a matched gem popping and shrinking."""

    row: int
    col: int
    gem: Gem
    duration: float
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.duration

    @property
    def scale(self) -> float:
        t = min(1.0, self.elapsed / max(1e-5, self.duration))
        if t < 0.25:
            return 1.0 + 0.25 * (t / 0.25)
        return max(0.0, 1.25 * (1.0 - (t - 0.25) / 0.75))


@dataclass
class Particle:
    """Sparkle burst particle emitted when gems pop."""

    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    radius: float
    lifetime: float
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


@dataclass
class FloatingText:
    """Rising score or power-up callout text."""

    text: str
    x: float
    y: float
    color: tuple[int, int, int]
    lifetime: float = 0.9
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


@dataclass
class Shockwave:
    """Expanding neon ring for power-ups and special blasts."""

    x: float
    y: float
    max_radius: float
    color: tuple[int, int, int]
    lifetime: float = 0.45
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def radius(self) -> float:
        t = ease_out_cubic(min(1.0, self.elapsed / max(1e-5, self.lifetime)))
        return 12.0 + (self.max_radius - 12.0) * t

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


class AnimationManager:
    """Tracks blocking board animations and non-blocking visual effects."""

    def __init__(self) -> None:
        self.swap: SwapAnim | None = None
        self.falls: list[FallAnim] = []
        self.clears: list[ClearAnim] = []
        self.particles: list[Particle] = []
        self.floating_texts: list[FloatingText] = []
        self.shockwaves: list[Shockwave] = []

    @property
    def is_blocking(self) -> bool:
        return self.swap is not None or bool(self.falls) or bool(self.clears)

    def clear_all(self) -> None:
        self.swap = None
        self.falls.clear()
        self.clears.clear()
        self.particles.clear()
        self.floating_texts.clear()
        self.shockwaves.clear()

    def spawn_burst(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        count: int = 10,
    ) -> None:
        for _ in range(count):
            angle = random.uniform(0.0, math.tau)
            speed = random.uniform(70.0, 230.0)
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 40.0,
                    color=color,
                    radius=random.uniform(2.5, 5.5),
                    lifetime=random.uniform(0.35, 0.65),
                )
            )

    def spawn_text(
        self,
        text: str,
        x: float,
        y: float,
        color: tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        self.floating_texts.append(FloatingText(text=text, x=x, y=y, color=color))

    def spawn_shockwave(
        self,
        x: float,
        y: float,
        max_radius: float,
        color: tuple[int, int, int],
    ) -> None:
        self.shockwaves.append(Shockwave(x=x, y=y, max_radius=max_radius, color=color))

    def update(self, dt: float) -> None:
        if self.swap is not None:
            self.swap.elapsed += dt
            if self.swap.done:
                self.swap = None

        for anim in self.falls:
            anim.elapsed += dt
        self.falls = [a for a in self.falls if not a.done]

        for anim in self.clears:
            anim.elapsed += dt
        self.clears = [a for a in self.clears if not a.done]

        for p in self.particles:
            p.elapsed += dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 420.0 * dt
        self.particles = [p for p in self.particles if not p.done]

        for ft in self.floating_texts:
            ft.elapsed += dt
            ft.y -= 48.0 * dt
        self.floating_texts = [ft for ft in self.floating_texts if not ft.done]

        for sw in self.shockwaves:
            sw.elapsed += dt
        self.shockwaves = [sw for sw in self.shockwaves if not sw.done]
