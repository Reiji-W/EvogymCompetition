from abc import ABC, abstractmethod
from typing import Tuple, Optional
import numpy as np
from evogym import is_connected, has_actuator, get_full_connectivity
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

class MaskCrossover(BaseCrossover):
    """セル単位のマスク交叉。妥当性チェックに通るまでリトライする。"""
    def __init__(self, p_take_from_p1: float = 0.5, num_attempts: int = 10):
        self.p_take_from_p1 = float(p_take_from_p1)
        self.num_attempts = int(num_attempts)
    
    def _make_child_body(self, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        # b1, b2 は同じ shape の np.ndarray を想定
        mask = (np.random.rand(*b1.shape) < self.p_take_from_p1)
        return np.where(mask, b1, b2).copy()
    
    def _try_make_child(self, p1: Individual, p2: Individual) -> Optional[tuple[np.ndarray, np.ndarray]]:
        for _ in range(self.num_attempts):
            body = self._make_child_body(p1.body, p2.body)
            if is_connected(body) and has_actuator(body):
                return body, get_full_connectivity(body)
        return None


    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        r1 = self._try_make_child(p1, p2)
        r2 = self._try_make_child(p2, p1)
        # 失敗したら親コピーにフォールバック（GA を止めない）
        if r1 is None:
            c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        else:
            body, conn = r1
            c1 = Individual(body, conn, p1.label, p1.controller_params)

        if r2 is None:
            c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        else:
            body, conn = r2
            c2 = Individual(body, conn, p2.label, p2.controller_params)

        return c1, c2

class MaskCrossoverWithController(BaseCrossover):
    """
    セル単位マスク交叉。
    body を混ぜるのと同じマスクで controller_params も混ぜる。
    これにより、構造と制御の対応が交叉で壊れにくくなる。
    """
    def __init__(self, p_take_from_p1: float = 0.5, num_attempts: int = 10):
        self.p_take_from_p1 = float(p_take_from_p1)
        self.num_attempts = int(num_attempts)

    def _make_mask(self, shape: tuple[int, int]) -> np.ndarray:
        # True のセルは p1 から、False は p2 から取る
        return (np.random.rand(*shape) < self.p_take_from_p1)

    def _make_child_body(self, b1: np.ndarray, b2: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return np.where(mask, b1, b2).copy()

    def _make_child_cp(self, cp1: np.ndarray, cp2: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # mask(2D) を row-major に flatten して、cp(25,3) の行マスクに対応させる
        m = mask.reshape(-1)
        out = cp1.copy()
        out[~m] = cp2[~m]
        return out

    def _normalize_cp(self, cp: np.ndarray, n_cells: int) -> np.ndarray:
        cp = np.asarray(cp, dtype=np.float32)
        if cp.shape == (3,):
            cp = np.tile(cp, (n_cells, 1))
        if cp.shape != (n_cells, 3):
            raise ValueError(f"controller_params shape invalid: {cp.shape}, expected ({n_cells},3)")
        return cp

    def _try_make_child(self, p1: Individual, p2: Individual) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        for _ in range(self.num_attempts):
            mask = self._make_mask(p1.body.shape)

            body = self._make_child_body(p1.body, p2.body, mask)
            if not (is_connected(body) and has_actuator(body)):
                continue

            conn = get_full_connectivity(body)

            n_cells = int(body.size)
            cp1 = self._normalize_cp(p1.controller_params, n_cells)
            cp2 = self._normalize_cp(p2.controller_params, n_cells)
            child_cp = self._make_child_cp(cp1, cp2, mask)

            return body, conn, child_cp

        return None

    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        r1 = self._try_make_child(p1, p2)
        r2 = self._try_make_child(p2, p1)

        if r1 is None:
            c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        else:
            body, conn, cp = r1
            c1 = Individual(body, conn, p1.label, cp)

        if r2 is None:
            c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        else:
            body, conn, cp = r2
            c2 = Individual(body, conn, p2.label, cp)

        return c1, c2

class OnePointCrossoverWithController(BaseCrossover):
    """
    1点交叉（row-major flatten）。
    body の切断点と同じ切断点で controller_params(25,3) も交叉する。
    """
    def __init__(self, num_attempts: int = 20):
        self.num_attempts = int(num_attempts)

    def _normalize_cp(self, cp, n_cells: int) -> np.ndarray:
        cp = np.asarray(cp, dtype=np.float32)
        if cp.shape == (3,):
            cp = np.tile(cp, (n_cells, 1))
        if cp.shape != (n_cells, 3):
            raise ValueError(f"controller_params shape invalid: {cp.shape}, expected ({n_cells},3)")
        return cp

    def _try_make_child(self, p1: Individual, p2: Individual) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        n_cells = int(p1.body.size)
        if n_cells != int(p2.body.size):
            return None

        b1 = p1.body.reshape(-1)
        b2 = p2.body.reshape(-1)

        cp1 = self._normalize_cp(p1.controller_params, n_cells)
        cp2 = self._normalize_cp(p2.controller_params, n_cells)

        for _ in range(self.num_attempts):
            k = np.random.randint(1, n_cells)  # 1..24

            child_flat = np.concatenate([b1[:k], b2[k:]], axis=0)
            child_body = child_flat.reshape(p1.body.shape).copy()

            if not (is_connected(child_body) and has_actuator(child_body)):
                continue

            child_conn = get_full_connectivity(child_body)

            child_cp = np.vstack([cp1[:k], cp2[k:]]).astype(np.float32, copy=False)

            return child_body, child_conn, child_cp

        return None

    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        r1 = self._try_make_child(p1, p2)
        r2 = self._try_make_child(p2, p1)

        if r1 is None:
            c1 = Individual(p1.body.copy(), p1.connections.copy(), p1.label, p1.controller_params)
        else:
            body, conn, cp = r1
            c1 = Individual(body, conn, p1.label, cp)

        if r2 is None:
            c2 = Individual(p2.body.copy(), p2.connections.copy(), p2.label, p2.controller_params)
        else:
            body, conn, cp = r2
            c2 = Individual(body, conn, p2.label, cp)

        return c1, c2