from __future__ import annotations
from abc import ABC, abstractmethod
import random
from typing import Optional
import numpy as np
from server.trainer.ga.base import Individual
from server.trainer.utils.algo_utils import (
    get_uniform, 
    draw, 
    is_connected, 
    has_actuator, 
    get_full_connectivity
)

class BaseMutation(ABC):
    @abstractmethod
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        """
        親1体 -> 子1体（失敗時 None）
        """
        ...

def my_custom_mutate(parent_body: np.ndarray, mutation_rate: float, num_attempts: int = 50):
    """
    指定された変異率でボディを書き換える。
    """
    # 0..4: EMPTY, RIGID, SOFT, ACT_H, ACT_V
    pd = get_uniform(5)
    pd[0] = 0.5   # EMPTY (空間を確保)
    pd[1] = 0.05  # RIGID
    pd[2] = 0.05  # SOFT
    pd[3] = 0.2   # ACT_H
    pd[4] = 0.2   # ACT_V

    for _ in range(num_attempts):
        current_child = parent_body.copy()

        for i in range(current_child.shape[0]):
            for j in range(current_child.shape[1]):
                # 指定された mutation_rate の確率で変異を実行
                if draw([mutation_rate, 1 - mutation_rate]) == 0:
                    current_child[i, j] = draw(pd)

        # 妥当性チェック
        if is_connected(current_child) and has_actuator(current_child):
            return current_child, get_full_connectivity(current_child)
    
    return None

class DefaultMutation(BaseMutation):
    """
    標準的な突然変異（変異率 1% = 0.01）。
    """
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        # mutation_rate=0.01 を指定
        res = my_custom_mutate(parent.body, mutation_rate=0.01, num_attempts=50)
        if res is None:
            return None
        body_c, conn_c = res

        # 制御パラメータの微調整
        f, a, p = parent.controller_params
        if random.random() < 0.2:
            f = max(0.001, min(f * random.uniform(0.6, 1.4), 0.2))
        if random.random() < 0.3:
            a = max(0.2,  min(a * random.uniform(0.6, 1.4), 2.0))
        if random.random() < 0.3:
            p += random.uniform(-0.5, 0.5)

        return Individual(body_c, conn_c, new_label, (f, a, p))

class StrongMutation(BaseMutation):
    """
    強い突然変異（変異率 10% = 0.1）。
    ご提案の通り、高い変異率で探索の停滞を打破します。
    """
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        # ご希望の通り mutation_rate=0.1 を指定
        res = my_custom_mutate(parent.body, mutation_rate=0.1, num_attempts=50)
        if res is None:
            return None
        body_c, conn_c = res

        # 強い変異の際は、制御パラメータも少し大胆に変える（オプション）
        # ここでは構造の変化に合わせて動きも適応しやすくするため、変化幅を Default より広げています
       # 制御パラメータの微調整
        f, a, p = parent.controller_params
        if random.random() < 0.2:
            f = max(0.001, min(f * random.uniform(0.6, 1.4), 0.2))
        if random.random() < 0.3:
            a = max(0.2,  min(a * random.uniform(0.6, 1.4), 2.0))
        if random.random() < 0.3:
            p += random.uniform(-0.5, 0.5)

        return Individual(body_c, conn_c, new_label, (f, a, p))