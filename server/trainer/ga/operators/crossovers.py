from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
import random
from server.trainer.ga.base import Individual, MultiPhaseIndividual
from evogym import is_connected, get_full_connectivity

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

class UniformCrossover(BaseCrossover):
    """ボディの各セルと制御パラメータをランダムに親から継承する一様交叉"""
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        
        def generate_valid_body():
            for _ in range(100):
                mask = np.random.randint(0, 2, size=(5, 5))
                new_body = np.where(mask == 1, p1.body, p2.body)
                if np.any(new_body > 0) and is_connected(new_body):
                    return new_body
            return p1.body.copy()
        
        # マスクに基づきボディを合成
        body1 = generate_valid_body()
        body2 = generate_valid_body()
        
        #bodyに適合する正しいconnectionsを生成
        conn1 = get_full_connectivity(body1)
        conn2 = get_full_connectivity(body2)

        # 制御パラメータ (f, a, p) の入れ替え
        # [cite: 20] に基づき(A, f, phi)を扱う
        if random.random() < 0.5:
            params1, params2 = p1.controller_params, p2.controller_params
        else:
            params1, params2 = p2.controller_params, p1.controller_params

        c1 = MultiPhaseIndividual(body1, conn1, p1.label, params1)
        c2 = MultiPhaseIndividual(body2, conn2, p2.label, params2)
        return c1, c2

class SpatialOnePointCrossover(BaseCrossover):
    """
    ボディを特定の列（垂直方向）で分割し、左右を入れ替える空間一点交叉。
    """
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        
        def generate_valid_body():
            for _ in range(100):
                # 分割する列（1〜3列目の間）をランダムに決定
                cut_point = random.randint(1, 4)
                
                # 親1の左側 + 親2の右側
                new_body = np.zeros((5, 5))
                new_body[:, :cut_point] = p1.body[:, :cut_point]
                new_body[:, cut_point:] = p2.body[:, cut_point:]
                
                if np.any(new_body > 0) and is_connected(new_body):
                    return new_body
            return p1.body.copy()

        body1 = generate_valid_body()
        body2 = generate_valid_body() # 左右を逆にしたパターンを作っても良い

        # 接続行列とパラメータの更新
        conn1 = get_full_connectivity(body1)
        conn2 = get_full_connectivity(body2)
        params1 = p1.controller_params
        params2 = p2.controller_params

        return MultiPhaseIndividual(body1, conn1, p1.label, params1), MultiPhaseIndividual(body2, conn2, p2.label, params2)

class SpatialTwoPointCrossover(BaseCrossover):
    """
    ボディを縦または横の2本の線で分割し、中央の帯状の部分を入れ替える空間二点交叉。
    """
    def __call__(self, p1: Individual, p2: Individual) -> Tuple[Individual, Individual]:
        
        def produce_children():
            for _ in range(100):
                mode = "vertical" if random.random() < 0.5 else "horizontal"
                # 2つの切断点をランダムに選択（0〜5の間から重複なしで2つ選んでソート）
                cuts = sorted(random.sample(range(6), 2))
                c_low, c_high = cuts[0], cuts[1]
                
                child_body1 = p1.body.copy()
                child_body2 = p2.body.copy()
                
                if mode == "vertical":
                    # 縦方向：特定の列の範囲(c_lowからc_highまで)を入れ替え
                    child_body1[:, c_low:c_high] = p2.body[:, c_low:c_high]
                    child_body2[:, c_low:c_high] = p1.body[:, c_low:c_high]
                else:
                    # 横方向：特定の行の範囲を入れ替え
                    child_body1[c_low:c_high, :] = p2.body[c_low:c_high, :]
                    child_body2[c_low:c_high, :] = p1.body[c_low:c_high, :]

                if (np.any(child_body1 > 0) and is_connected(child_body1) and
                    np.any(child_body2 > 0) and is_connected(child_body2)):
                    return child_body1, child_body2
            
            return p1.body.copy(), p2.body.copy()

        b1, b2 = produce_children()
        conn1 = get_full_connectivity(b1)
        conn2 = get_full_connectivity(b2)
        
        return (MultiPhaseIndividual(b1, conn1, p1.label, p1.controller_params), 
                MultiPhaseIndividual(b2, conn2, p2.label, p2.controller_params))