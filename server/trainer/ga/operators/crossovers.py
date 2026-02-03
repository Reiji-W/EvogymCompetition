from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple
from server.trainer.ga.base import Individual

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

class TwoPointCrossover(BaseCrossover):
    """二点交叉：body, connections, controller を2点で切って中間部分を交換"""

    def __call__(self, p1: Individual, p2: Individual):
        import numpy as np

        # --- body の二点交叉 ---
        flat1 = p1.body.flatten()
        flat2 = p2.body.flatten()
        n = len(flat1)

        # ランダムに2点を選ぶ
        i, j = sorted(np.random.choice(n, 2, replace=False))

        child1_body = flat1.copy()
        child2_body = flat2.copy()

        # 中間部分を交換
        child1_body[i:j] = flat2[i:j]
        child2_body[i:j] = flat1[i:j]

        # 元の形状に戻す
        child1_body = child1_body.reshape(p1.body.shape)
        child2_body = child2_body.reshape(p1.body.shape)

        # --- connections の二点交叉 ---
        cflat1 = p1.connections.flatten()
        cflat2 = p2.connections.flatten()
        nc = len(cflat1)

        i2, j2 = sorted(np.random.choice(nc, 2, replace=False))

        child1_conn = cflat1.copy()
        child2_conn = cflat2.copy()

        child1_conn[i2:j2] = cflat2[i2:j2]
        child2_conn[i2:j2] = cflat1[i2:j2]

        child1_conn = child1_conn.reshape(p1.connections.shape)
        child2_conn = child2_conn.reshape(p1.connections.shape)

        # --- controller_params の二点交叉 ---
        cp1 = np.array(p1.controller_params)
        cp2 = np.array(p2.controller_params)
        m = len(cp1)

        i3, j3 = sorted(np.random.choice(m, 2, replace=False))

        child1_cp = cp1.copy()
        child2_cp = cp2.copy()

        child1_cp[i3:j3] = cp2[i3:j3]
        child2_cp[i3:j3] = cp1[i3:j3]

        # Individual を生成
        c1 = Individual(child1_body, child1_conn, p1.label, child1_cp.tolist())
        c2 = Individual(child2_body, child2_conn, p2.label, child2_cp.tolist())
        return c1, c2
        