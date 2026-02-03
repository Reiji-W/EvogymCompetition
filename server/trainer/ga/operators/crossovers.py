from __future__ import annotations
import random
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple
from server.trainer.ga.base import Individual
# ↓ 1. evogymからこの関数をインポートするように追加
from evogym import get_full_connectivity, is_connected

class BaseCrossover(ABC):
    @abstractmethod
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        """親2体 -> 子2体"""
        ...

class SinglePointCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        b1, b2 = p1.body.copy(), p2.body.copy()
        num_rows = b1.shape[0]
        
        if num_rows < 2:
            return self._copy_individuals(p1, p2)
            
        point = random.randint(1, num_rows - 1)
        
        new_b1 = np.vstack((b1[:point], b2[point:]))
        new_b2 = np.vstack((b2[:point], b1[point:]))

        # --- ここから追加：連結チェックガード ---
        # 体がバラバラ（False）なら、失敗として親を返す
        if not is_connected(new_b1) or not is_connected(new_b2):
            return self._copy_individuals(p1, p2)
        # --- ここまで ---

        new_c1 = get_full_connectivity(new_b1)
        new_c2 = get_full_connectivity(new_b2)

        c1 = Individual(new_b1, new_c1, p1.label, p1.controller_params)
        c2 = Individual(new_b2, new_c2, p2.label, p2.controller_params)
        
        return c1, c2

    def _copy_individuals(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        # 親のコピーを返す（安全策）
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2
        
class NoCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        return self._copy_individuals(p1, p2)

    def _copy_individuals(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2