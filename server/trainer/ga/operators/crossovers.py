from __future__ import annotations
from abc import ABC, abstractmethod
import random
from typing import Tuple

import numpy as np
from evogym import get_full_connectivity, is_connected, has_actuator

from server.trainer.ga.base import Individual, normalize_controller_params


class BaseCrossover(ABC):
    @abstractmethod
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        ...


class NoCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2


class HybridCrossover(BaseCrossover):
    def __init__(
        self,
        p_uniform: float = 0.1,
        p_stair: float = 0.55,
        min_swap_ratio: float = 0.15,
        max_tries: int = 12,
    ):
        self.p_uniform = p_uniform
        self.p_stair = p_stair
        self.min_swap_ratio = float(min_swap_ratio)
        self.max_tries = int(max_tries)

    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        # Retry until children satisfy EvoGym constraints and at least one is stair-friendly.
        for _ in range(self.max_tries):
            r = random.random()
            if r < self.p_uniform:
                c1, c2 = self.uniform_crossover(p1, p2)
            elif r < (self.p_uniform + self.p_stair):
                c1, c2 = self.stair_crossover(p1, p2)
            else:
                c1, c2 = self.block_crossover(p1, p2)
            if (
                self._is_valid_body(c1.body)
                and self._is_valid_body(c2.body)
                and (self._is_stair_promising(c1.body) or self._is_stair_promising(c2.body))
            ):
                return c1, c2
        # Fallback: keep parents unchanged if crossover keeps yielding invalid bodies.
        return NoCrossover()(p1, p2)

    def uniform_crossover(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        h, w = p1.body.shape
        mask = self._build_uniform_mask(h, w)
        return self._apply_mask(p1, p2, mask)

    def block_crossover(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        h, w = p1.body.shape
        mask = self._build_block_mask(h, w)
        return self._apply_mask(p1, p2, mask)

    def stair_crossover(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        h, w = p1.body.shape
        mask = self._build_stair_mask(h, w)
        return self._apply_mask(p1, p2, mask)

    def _apply_mask(self, p1: Individual, p2: Individual, mask: np.ndarray) -> Tuple[Individual, Individual]:
        c1_body = np.where(mask, p1.body, p2.body)
        c2_body = np.where(mask, p2.body, p1.body)

        # controller_params を要素ごとに交叉（旧3要素も6要素へ補完）
        p1p = np.asarray(normalize_controller_params(p1.controller_params), dtype=np.float32)
        p2p = np.asarray(normalize_controller_params(p2.controller_params), dtype=np.float32)
        pmask = np.random.randint(0, 2, size=(p1p.size,)).astype(bool)
        c1_params = tuple(np.where(pmask, p1p, p2p).tolist())
        c2_params = tuple(np.where(pmask, p2p, p1p).tolist())

        c1 = Individual(c1_body, get_full_connectivity(c1_body), p1.label, c1_params)
        c2 = Individual(c2_body, get_full_connectivity(c2_body), p2.label, c2_params)
        return c1, c2

    def _build_uniform_mask(self, h: int, w: int) -> np.ndarray:
        total = h * w
        min_swap = max(1, min(total - 1, int(round(total * self.min_swap_ratio))))
        n_true = random.randint(min_swap, total - min_swap)
        mask = np.zeros(total, dtype=bool)
        pick = np.random.choice(total, size=n_true, replace=False)
        mask[pick] = True
        return mask.reshape(h, w)

    def _build_block_mask(self, h: int, w: int) -> np.ndarray:
        total = h * w
        min_swap = max(1, min(total - 1, int(round(total * self.min_swap_ratio))))
        mask = np.zeros((h, w), dtype=bool)
        for _ in range(20):
            x1, x2 = sorted(random.sample(range(h + 1), 2))
            y1, y2 = sorted(random.sample(range(w + 1), 2))
            if x1 == x2 or y1 == y2:
                continue
            mask.fill(False)
            mask[x1:x2, y1:y2] = True
            n_true = int(mask.sum())
            if min_swap <= n_true <= (total - min_swap):
                return mask
        return self._build_uniform_mask(h, w)

    def _build_stair_mask(self, h: int, w: int) -> np.ndarray:
        # Keep a stable "support" zone from one parent and mix upper/front region from the other.
        mask = np.zeros((h, w), dtype=bool)

        # Support slab near one edge (avoid single-thin leg offspring).
        support_thickness = 2 if h >= 4 else 1
        if random.random() < 0.5:
            mask[:support_thickness, :] = True
        else:
            mask[h - support_thickness :, :] = True

        # Preserve rear half from same parent and mix front half from the other.
        split = random.randint(max(1, w // 3), max(1, (2 * w) // 3))
        if random.random() < 0.5:
            mask[:, :split] = True
        else:
            mask[:, split:] = True

        # Make sure we actually exchange enough cells.
        total = h * w
        n_true = int(mask.sum())
        min_swap = max(1, min(total - 1, int(round(total * self.min_swap_ratio))))
        if n_true < min_swap or n_true > (total - min_swap):
            return self._build_uniform_mask(h, w)
        return mask

    @staticmethod
    def _is_valid_body(body: np.ndarray) -> bool:
        try:
            return bool(is_connected(body) and has_actuator(body))
        except Exception:
            return False

    @staticmethod
    def _is_stair_promising(body: np.ndarray) -> bool:
        # Simple morphology prior for stair-like obstacles:
        # more than one ground contact, enough vertical span, and multiple actuators.
        filled = body > 0
        if int(filled.sum()) < 5:
            return False

        rows = np.where(np.any(filled, axis=1))[0]
        if rows.size == 0:
            return False
        vertical_span = int(rows.max() - rows.min() + 1)
        if vertical_span < 2:
            return False

        edge_contacts = max(int(np.sum(filled[0, :])), int(np.sum(filled[-1, :])))
        if edge_contacts < 2:
            return False

        actuator_count = int(np.sum((body == 3) | (body == 4)))
        return actuator_count >= 2
