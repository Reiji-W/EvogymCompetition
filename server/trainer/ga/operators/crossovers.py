from __future__ import annotations
import random
import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple
from server.trainer.ga.base import Individual
from evogym import is_connected

from evogym import is_connected, get_full_connectivity

class BaseCrossover(ABC):
    @abstractmethod
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        """親2体 -> 子2体"""
        ...

class NoCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2
        
class TwoPointCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        b1, b2 = p1.body.copy(), p2.body.copy()
        flat_size = b1.size
        # 50回試行して連結個体を作る（ここが重要）
        for _ in range(50):
            cp1, cp2 = random.randint(0, flat_size - 1), random.randint(0, flat_size - 1)
            start, end = min(cp1, cp2), max(cp1, cp2)
            tmp1, tmp2 = b1.flatten(), b2.flatten()
            tmp1[start:end], tmp2[start:end] = tmp2[start:end].copy(), tmp1[start:end].copy()
            c1_body, c2_body = tmp1.reshape(b1.shape), tmp2.reshape(b2.shape)
            if is_connected(c1_body) and is_connected(c2_body):
                c1 = Individual(c1_body, p1.connections.copy(), p1.label, p1.controller_params)
                c2 = Individual(c2_body, p2.connections.copy(), p2.label, p2.controller_params)
                return c1, c2
        return NoCrossover().__call__(p1, p2)
    
class FastHybridCrossover(BaseCrossover):
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        # 1. ボディの交叉
        c1_body, c2_body = p1.body.copy(), p2.body.copy()
        flat_size = c1_body.size
        success = False  # ここで確実に定義
        
        for _ in range(15):
            cp1, cp2 = random.randint(0, flat_size - 1), random.randint(0, flat_size - 1)
            start, end = min(cp1, cp2), max(cp1, cp2)
            
            t1, t2 = c1_body.ravel(), c2_body.ravel()
            # 一時的に入れ替え
            orig_t1_segment = t1[start:end].copy()
            t1[start:end], t2[start:end] = t2[start:end].copy(), orig_t1_segment
            
            # 連結性チェック
            if is_connected(c1_body) and is_connected(c2_body):
                success = True
                break
            else:
                # 失敗したら親のボディに戻して再試行
                c1_body, c2_body = p1.body.copy(), p2.body.copy()

        if not success:
            # 15回試行してダメなら親をそのままコピーして返す
            return NoCrossover().__call__(p1, p2)

        # 2. 接続情報の再生成（ここが重要！）
        c1_conn = get_full_connectivity(c1_body)
        c2_conn = get_full_connectivity(c2_body)

        # 3. 制御パラメータの交叉（算術交叉）
        def blend_params(params1, params2):
            new_params = []
            alpha = random.random()
            for v1, v2 in zip(params1, params2):
                if isinstance(v1, (int, float, np.number)):
                    new_params.append(alpha * v1 + (1 - alpha) * v2)
                else:
                    new_params.append(v1 if random.random() < 0.5 else v2)
            return tuple(new_params)

        c1_ctrl = blend_params(p1.controller_params, p2.controller_params)
        c2_ctrl = blend_params(p2.controller_params, p1.controller_params)

        return (
            Individual(c1_body, c1_conn, p1.label, c1_ctrl),
            Individual(c2_body, c2_conn, p2.label, c2_ctrl)
        )