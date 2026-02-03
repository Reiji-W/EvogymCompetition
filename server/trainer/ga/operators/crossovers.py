# 説明: 遺伝的アルゴリズムにおける交叉操作の基底クラスと実装。
# ファイルパス: server/trainer/ga/operators/crossovers.py

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple, Optional
from server.trainer.ga.base import Individual
import random
import numpy as np
from evogym import is_connected, has_actuator # 連結性とアクチュエータ確認用

# 交叉オペレーターの基底クラス
# 親2体 -> 子2体
class BaseCrossover(ABC):
    @abstractmethod
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Optional[Individual], Optional[Individual]]:
        """親2体 -> 子2体（失敗時はNone）"""
        ...

class PatchAndUniformCrossover(BaseCrossover):
    def __init__(self, patch_size: int = 2):
        self.patch_size = patch_size

    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Optional[Individual], Optional[Optional[Individual]]]:
        # 1. Body の交叉 (2x2 Patch)
        child_body_1 = p1.body.copy()
        child_body_2 = p2.body.copy()

        # パッチを貼る左上座標をランダムに決定 (5x5格子、2x2パッチの場合 0~3)
        limit = 5 - self.patch_size
        x, y = random.randint(0, limit), random.randint(0, limit)

        # パッチ領域を入れ替え
        patch_1 = p1.body[x:x+self.patch_size, y:y+self.patch_size].copy()
        patch_2 = p2.body[x:x+self.patch_size, y:y+self.patch_size].copy()
        
        child_body_1[x:x+self.patch_size, y:y+self.patch_size] = patch_2
        child_body_2[x:x+self.patch_size, y:y+self.patch_size] = patch_1

        # 2. 制御パラメータの交叉 (一様交叉)
        def mix_params(params1, params2):
            new_params = []
            for v1, v2 in zip(params1, params2):
                new_params.append(random.choice([v1, v2]))
            return tuple(new_params)

        cp1 = mix_params(p1.controller_params, p2.controller_params)
        cp2 = mix_params(p1.controller_params, p2.controller_params)

        # 3. 生存チェック (連結性 + アクチュエータの存在)
        def validate(body):
            # 連結しているか、かつ、アクチュエータ(3or4)が含まれているか
            return is_connected(body) and has_actuator(body)

        # 4. 結果の生成
        # 親構造から生成できなかった場合は None を返す 
        res1 = Individual(child_body_1, None, -1, cp1) if validate(child_body_1) else None
        res2 = Individual(child_body_2, None, -1, cp2) if validate(child_body_2) else None

        return res1, res2

class ControlOnlyCrossover(BaseCrossover):
    """構造は親のままで、制御パラメータのみを混ぜる比較用クラス"""
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        def mix_params(params1, params2):
            return tuple(random.choice([v1, v2]) for v1, v2 in zip(params1, params2))

        # 構造はそのままコピー
        c1 = Individual(p1.body.copy(), p1.connections.copy(), -1, mix_params(p1.controller_params, p2.controller_params))
        c2 = Individual(p2.body.copy(), p2.connections.copy(), -1, mix_params(p1.controller_params, p2.controller_params))
        return c1, c2

# 交叉を行わずコピーするだけの実装
# 親2体 -> 子2体
class NoCrossover(BaseCrossover):
    """交叉を行わずコピーするだけ。"""
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        return c1, c2 