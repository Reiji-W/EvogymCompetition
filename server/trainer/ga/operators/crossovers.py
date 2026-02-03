from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
from server.trainer.ga.base import Individual
from evogym import is_connected, has_actuator, get_full_connectivity
class BaseCrossover(ABC):
    @abstractmethod
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        """親2体 -> 子2体"""
        ...

class NoCrossover(BaseCrossover):
    """交叉を行わずコピーするだけ。"""
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2

class CenterSplitCrossover(BaseCrossover):
    """
    中央（index 2と3の間）で垂直に分割して入れ替える一点交叉
    """
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        # 5x5の場合、index 3から右を入れ替えると、左3列 vs 右2列になる
        # index 2から右を入れ替えると、左2列 vs 右3列になる（画像に近い方を選択）
        split_idx = 2 

        def create_child(left_part, right_part, parent_ref):
            new_body = np.hstack([left_part, right_part])
            # ロボットとしての妥当性チェック
            if is_connected(new_body) and has_actuator(new_body):
                return Individual(new_body, get_full_connectivity(new_body), 
                                  parent_ref.label, parent_ref.controller_params)
            # 失敗したら親のコピーを返す
            return Individual(parent_ref.body.copy(), parent_ref.connections.copy(), 
                              parent_ref.label, parent_ref.controller_params)

        # 子1: 親1の左(0-1列) + 親2の右(2-4列)
        child1 = create_child(p1.body[:, :split_idx], p2.body[:, split_idx:], p1)
        # 子2: 親2の左(0-1列) + 親1の右(2-4列)
        child2 = create_child(p2.body[:, :split_idx], p1.body[:, split_idx:], p2)

        return child1, child2