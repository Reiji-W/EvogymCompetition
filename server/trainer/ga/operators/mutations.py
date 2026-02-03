from __future__ import annotations
from abc import ABC, abstractmethod
import random
import math
from typing import Optional
import numpy as np
from server.trainer.ga.base import Individual
from server.trainer.utils.algo_utils import mutate as evogym_mutate


class BaseMutation(ABC):
    @abstractmethod
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        """
        親1体 -> 子1体（失敗時 None）
        """
        ...

def _actuator_cell_indices_rowmajor(body: np.ndarray) -> list[int]:
    actuator_vals = {3, 4}
    flat = body.flatten()
    return [i for i, v in enumerate(flat) if int(v) in actuator_vals]

class DefaultMutation(BaseMutation):
    """
    これまで MuLambdaES で使っていた突然変異ロジックをそのままクラス化。
    - 形状: evogym_mutate (mutation_rate=0.1, num_attempts=50)
    - コントローラ: f/a/p をそれぞれ確率的に摂動
    """
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        child = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if child is None:
            return None
        body_c, conn_c = child

        cp = np.asarray(parent.controller_params, dtype=np.float32)

        # ここは現状の互換を維持（(3,) が来たら (n_cells,3) に拡張）
        if cp.ndim == 1 and cp.shape == (3,):
            n_cells = int(body_c.size)
            cp = np.tile(cp.astype(np.float32), (n_cells, 1))
        elif cp.ndim == 2 and cp.shape[1] == 3:
            # OK
            pass
        else:
            # 想定外は拒否（静かに壊さない）
            raise ValueError(f"controller_params invalid shape: {cp.shape}")

        n_cells = int(body_c.size)
        if cp.shape[0] != n_cells:
            # 親と子でサイズが同じ前提（5x5固定なら通常ここには来ない）
            # 念のため合わせる
            cp = cp[:n_cells].copy()

        child_cp = cp.copy()

        # --- ここが本題: actuator 行だけセル単位で摂動 -------------------------
        act_idxs = _actuator_cell_indices_rowmajor(body_c)

        # actuator が 0 の個体は評価側で弾かれるので、ここではそのまま返してよい
        for idx in act_idxs:
            f, a, p = map(float, child_cp[idx].tolist())

            # f: multiplicative
            if random.random() < 0.2:
                f = max(0.001, min(f * random.uniform(0.8, 1.2), 0.2))
            # a: multiplicative
            if random.random() < 0.3:
                a = max(0.2,  min(a * random.uniform(0.8, 1.2), 2.0))
            # p: additive
            if random.random() < 0.3:
                p = p + random.uniform(-0.5, 0.5)

            child_cp[idx, 0] = np.float32(f)
            child_cp[idx, 1] = np.float32(a)
            child_cp[idx, 2] = np.float32(p)

        return Individual(body_c, conn_c, new_label, child_cp)

class DefaultMutationLogNormal(BaseMutation):
    """
    DefaultMutation と同じ構造変異を使い、
    controller だけ log-normal / normal に変更した版
    """
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        child = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if child is None:
            return None
        body_c, conn_c = child

        cp = np.asarray(parent.controller_params, dtype=np.float32)

        # --- ここは DefaultMutation と同じ互換処理 ---
        if cp.ndim == 1 and cp.shape == (3,):
            n_cells = int(body_c.size)
            cp = np.tile(cp.astype(np.float32), (n_cells, 1))
        elif cp.ndim == 2 and cp.shape[1] == 3:
            pass
        else:
            raise ValueError(f"controller_params invalid shape: {cp.shape}")

        n_cells = int(body_c.size)
        if cp.shape[0] != n_cells:
            cp = cp[:n_cells].copy()

        child_cp = cp.copy()

        # --- controller 変異だけ差分 ---
        act_idxs = _actuator_cell_indices_rowmajor(body_c)

        for idx in act_idxs:
            f, a, p = map(float, child_cp[idx].tolist())

            # f: multiplicative (log-normal)
            if random.random() < 0.2:
                f = f * math.exp(random.gauss(0.0, 0.08))
                f = max(0.001, min(f, 0.2))

            # a: multiplicative (log-normal)
            if random.random() < 0.3:
                a = a * math.exp(random.gauss(0.0, 0.10))
                a = max(0.2, min(a, 2.0))

            # p: additive (normal)
            if random.random() < 0.3:
                p = p + random.gauss(0.0, 0.25)

            child_cp[idx, 0] = np.float32(f)
            child_cp[idx, 1] = np.float32(a)
            child_cp[idx, 2] = np.float32(p)

        return Individual(body_c, conn_c, new_label, child_cp)