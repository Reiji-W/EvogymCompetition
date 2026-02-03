# 説明: 遺伝的アルゴリズムにおける突然変異操作の基底クラスと実装。
# ファイルパス: server/trainer/ga/operators/mutations.py
# 使い方: DefaultMutation() をインスタンス化して使用。
# 突然変異率や試行回数は固定値（mutation_rate=0.1, num_attempts=50）としている。
# 親1体 -> 子1体（失敗時 None）
# 突然変異オペレーターの基底クラスと実装。   

from __future__ import annotations
from abc import ABC, abstractmethod
import random
from typing import Optional
from server.trainer.ga.base import Individual
from server.trainer.utils.algo_utils import mutate as evogym_mutate

# 突然変異オペレーターの基底クラス
# 親1体 -> 子1体（失敗時 None）
class BaseMutation(ABC):
    @abstractmethod
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        """
        親1体 -> 子1体（失敗時 None）
        """
        ...

# デフォルトの突然変異オペレーター実装
# これまで MuLambdaES で使っていた突然変異ロジックをそのままクラス化。
class DefaultMutation(BaseMutation):
    """
    これまで MuLambdaES で使っていた突然変異ロジックをそのままクラス化。
    - 形状: evogym_mutate (mutation_rate=0.1, num_attempts=50)
    - コントローラ: f/a/p をそれぞれ確率的に摂動
    """
    # 親1体 -> 子1体（失敗時 None）

    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        child = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if child is None:
            return None
        body_c, conn_c = child

        f, a, p = parent.controller_params
        if random.random() < 0.2:
            f = max(0.001, min(f * random.uniform(0.8, 1.2), 0.2))
        if random.random() < 0.3:
            a = max(0.2,  min(a * random.uniform(0.8, 1.2), 2.0))
        if random.random() < 0.3:
            p += random.uniform(-0.5, 0.5)

        return Individual(body_c, conn_c, new_label, (f, a, p))