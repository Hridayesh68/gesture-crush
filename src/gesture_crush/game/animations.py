"""Smooth bubble tweening animations, pop rings, droplet splashes, and visual effects."""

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
    """Animates two bubbles trading positions (with optional bounce-back if invalid)."""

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
            return math.sin(t * math.pi) * 0.55
        return ease_out_cubic(t)


@dataclass
class FallAnim:
    """Animates a single bubble dropping from `from_row` to `to_row`."""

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
    """Animates a matched bubble inflating, flashing, and bursting open."""

    row: int
    col: int
    gem: Gem
    duration: float
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.duration

    @property
    def progress(self) -> float:
        return min(1.0, self.elapsed / max(1e-5, self.duration))

    @property
    def scale(self) -> float:
        t = self.progress
        # Inflate to 1.32x over the first 40%, then snap-pop to 0
        if t < 0.40:
            return 1.0 + 0.32 * ease_out_cubic(t / 0.40)
        return max(0.0, 1.32 * (1.0 - ((t - 0.40) / 0.60) ** 1.6))

    @property
    def burst_flash(self) -> float:
        t = self.progress
        if 0.25 <= t <= 0.60:
            return math.sin(((t - 0.25) / 0.35) * math.pi)
        return 0.0


@dataclass
class BubblePopRing:
    """Crisp hollow bubble-pop splash ring that expands right as a bubble bursts."""

    x: float
    y: float
    start_radius: float
    end_radius: float
    color: tuple[int, int, int]
    lifetime: float = 0.32
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def radius(self) -> float:
        t = ease_out_cubic(min(1.0, self.elapsed / max(1e-5, self.lifetime)))
        return self.start_radius + (self.end_radius - self.start_radius) * t

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


@dataclass
class Particle:
    """Liquid droplet or sparkle emitted when a bubble bursts."""

    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    radius: float
    lifetime: float
    elapsed: float = 0.0
    is_droplet: bool = True

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


@dataclass
class FloatingText:
    """Rising score, combo, or level callout text."""

    text: str
    x: float
    y: float
    color: tuple[int, int, int]
    lifetime: float = 0.95
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


@dataclass
class Shockwave:
    """Expanding neon ring for power-ups, level-ups, and special blasts."""

    x: float
    y: float
    max_radius: float
    color: tuple[int, int, int]
    lifetime: float = 0.48
    elapsed: float = 0.0

    @property
    def done(self) -> bool:
        return self.elapsed >= self.lifetime

    @property
    def radius(self) -> float:
        t = ease_out_cubic(min(1.0, self.elapsed / max(1e-5, self.lifetime)))
        return 14.0 + (self.max_radius - 14.0) * t

    @property
    def alpha(self) -> float:
        return max(0.0, 1.0 - self.elapsed / max(1e-5, self.lifetime))


class AnimationManager:
    """Tracks blocking board animations and non-blocking bubble-pop visual effects."""

    def __init__(self) -> None:
        self.swap: SwapAnim | None = None
        self.falls: list[FallAnim] = []
        self.clears: list[ClearAnim] = []
        self.pop_rings: list[BubblePopRing] = []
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
        self.pop_rings.clear()
        self.particles.clear()
        self.floating_texts.clear()
        self.shockwaves.clear()

    def spawn_bubble_pop(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        base_radius: float = 24.0,
        count: int = 14,
    ) -> None:
        """Emit a bubble-pop expansion ring + ring of glossy flying bubble droplets."""
        self.pop_rings.append(
            BubblePopRing(
                x=x,
                y=y,
                start_radius=base_radius * 0.75,
                end_radius=base_radius * 1.95,
                color=color,
                lifetime=0.30,
            )
        )
        self.pop_rings.append(
            BubblePopRing(
                x=x,
                y=y,
                start_radius=base_radius * 0.45,
                end_radius=base_radius * 1.45,
                color=(255, 255, 255),
                lifetime=0.22,
            )
        )
        for i in range(count):
            # Spread droplets evenly around the rim with slight randomness
            angle = (i / count) * math.tau + random.uniform(-0.22, 0.22)
            speed = random.uniform(95.0, 260.0)
            drop_col = (240, 250, 255) if i % 4 == 0 else color
            self.particles.append(
                Particle(
                    x=x + math.cos(angle) * base_radius * 0.5,
                    y=y + math.sin(angle) * base_radius * 0.5,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 35.0,
                    color=drop_col,
                    radius=random.uniform(3.2, 6.8),
                    lifetime=random.uniform(0.32, 0.62),
                    is_droplet=True,
                )
            )

    def spawn_burst(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        count: int = 12,
    ) -> None:
        self.spawn_bubble_pop(x, y, color, count=count)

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

        for ring in self.pop_rings:
            ring.elapsed += dt
        self.pop_rings = [r for r in self.pop_rings if not r.done]

        for p in self.particles:
            p.elapsed += dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 380.0 * dt
            p.vx *= max(0.0, 1.0 - 1.8 * dt)
        self.particles = [p for p in self.particles if not p.done]

        for ft in self.floating_texts:
            ft.elapsed += dt
            ft.y -= 48.0 * dt
        self.floating_texts = [ft for ft in self.floating_texts if not ft.done]

        for sw in self.shockwaves:
            sw.elapsed += dt
        self.shockwaves = [sw for sw in self.shockwaves if not sw.done]
