# server/trainer/ga/base.py
from __future__ import annotations
import math
import random
import numpy as np
from typing import Optional
from server.trainer.utils.algo_utils import Structure

# 1. 基本となる Individual クラス
class Individual(Structure):
    def __init__(
        self,
        body: np.ndarray,
        connections: np.ndarray,
        label: int,
        controller_params: Optional[tuple[float, float, float]] = None,
    ):
        # 構造（body, connections）の初期化
        super().__init__(body, connections, label)

        # コントローラパラメータの初期化
        if controller_params is None:
            # デフォルト：周波数, 振幅, 位相 をランダムに生成
            self.controller_params = (
                np.float32(random.uniform(0.01, 0.07)),        # frequency
                np.float32(random.uniform(0.5,  1.5)),         # amplitude
                np.float32(random.uniform(0.0,  2 * math.pi)), # phase
            )
        else:
            self.controller_params = controller_params

# 2. あなたが作成した「多位相（セルごとの制御）」対応クラス
class MultiPhaseIndividual(Individual):
    def __init__(self, body, connections, label, controller_params=None):
        # 親クラスの初期化
        super().__init__(body, connections, label, controller_params)
        
        # 筋肉（アクチュエータ）の数をカウント (3: 収縮, 4: 拡張)
        self_num_act = self.num_actuators
        
        f, a, p = self.controller_params
        
        # 位相配列(p)のサイズが筋肉数とズレている場合の調整ロジック
        if isinstance(p, np.ndarray):
            if p.size != self_num_act:
                if self_num_act > 0:
                    new_p = np.zeros(self_num_act, dtype=np.float32)
                    copy_len = min(p.size, self_num_act)
                    new_p[:copy_len] = p[:copy_len]
                    p = new_p
                else:
                    p = 0.0
            
            # 調整後のパラメータをセット
            self.controller_params = (f, a, p)
        
        # インスタンス変数として phases を保持
        self.phases = self.controller_params[2]

    def set_phases(self, new_phases: np.ndarray):
        """位相配列（controller_paramsの3番目）を更新する"""
        f, a, _ = self.controller_params
        self.controller_params = (f, a, new_phases)
        self.phases = new_phases

    @property
    def num_actuators(self):
        """現在の筋肉（アクチュエータ）の総数を返す"""
        return np.sum((self.body == 3) | (self.body == 4))