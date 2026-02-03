from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import random
from typing import Optional
from server.trainer.ga.base import Individual, MultiPhaseIndividual
from server.trainer.utils.algo_utils import mutate as evogym_mutate

class BaseMutation(ABC):
    @abstractmethod
    def __call__(self, parent: Individual, new_label: int) -> Optional[Individual]:
        """
        親1体 -> 子1体（失敗時 None）
        """
        ...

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

        f, a, p = parent.controller_params
        if random.random() < 0.2:
            f = max(0.001, min(f * random.uniform(0.8, 1.2), 0.2))
        if random.random() < 0.3:
            a = max(0.2,  min(a * random.uniform(0.8, 1.2), 2.0))
        if random.random() < 0.3:
            p += random.uniform(-0.5, 0.5)

        return Individual(body_c, conn_c, new_label, (f, a, p))

class MultiPhaseMutation: #セル毎に位相を変異,ランダムに1つのアクチュエータの位相を変異
    # MultiPhaseMutation の冒頭に加えると安全な処理
    def __call__(self, parent: Individual, label: int) -> MultiPhaseIndividual:
        # 1. 強制的に MultiPhaseIndividual に変換
        # もし parent が普通の Individual なら、ここで内部的に phases が配列化される
        if not isinstance(parent, MultiPhaseIndividual):
            parent = MultiPhaseIndividual(
                parent.body, 
                parent.connections, 
                label, 
                parent.controller_params
            )
            
        # 2. 子個体を作成（この時点で child.phases は必ず配列になっている）
        child = MultiPhaseIndividual(
            parent.body.copy(), 
            parent.connections.copy(), 
            label, 
            parent.controller_params
        )
        
        # 3. phases が正しく配列であることを念のため担保
        # (エラー防止: スカラー値だった場合に 1D 配列化する)
        if np.isscalar(child.phases) or child.phases.ndim == 0:
            child.phases = np.full((child.num_actuators,), float(child.phases), dtype=np.float32)

        num_actuators = child.num_actuators
        if num_actuators == 0:
            return child
            
        # 以降の処理
        target_idx = random.randint(0, num_actuators - 1)
        new_phases = child.phases.copy()
        
        # ここで IndexError が発生していた箇所
        new_phases[target_idx] = (new_phases[target_idx] + random.uniform(0, 0.5)) % 1.0
        
        child.set_phases(new_phases)
        return child

class SpatialWavexMutation:#横方向（x）に特化した波動変異
    def __call__(self, parent: Individual, label: int) -> MultiPhaseIndividual:
        # 1. まず「形」を突然変異させる
        mutated_structure = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if mutated_structure is None:
            return None
        body_c, conn_c = mutated_structure

        # 2. その新しい形（body_c）を元に、個体を作成
        child = MultiPhaseIndividual(body_c, conn_c, label, parent.controller_params)

        # 2. アクチュエータの座標を取得（x座標で波を作るため）
        actuator_coords = []
        for y in range(child.body.shape[1]):
            for x in range(child.body.shape[0]):
                if child.body[x, y] >= 3:
                    actuator_coords.append((x, y))

        if not actuator_coords:
            return child

        # --- 波のパラメータを変異させる ---
        # base_phase: 全体の開始タイミング
        # wave_speed: x座標1単位あたりの位相のズレ（これが「うねり」を作る）
        
        base_phase = random.uniform(0, 0.5)
        # -0.1 ~ 0.1 程度のズレ。これが大きいほど激しく波打つ
        wave_speed = random.uniform(-0.1, 0.1) 

        new_phases = np.zeros(child.num_actuators, dtype=np.float32)
        for i, (x, y) in enumerate(actuator_coords):
            # x座標に応じて位相をずらすことで「送り」の動きを作る
            new_phases[i] = (base_phase + x * wave_speed) % 1.0

        child.set_phases(new_phases)
        return child

class SpatialWavexyMutation:
    """横(x)と縦(y)の波動変異に、周波数(f)と振幅(a)の継承・変異を追加"""
    def __call__(self, parent: Individual, label: int, gen: int = 0) -> MultiPhaseIndividual:
        
        # --- 世代に応じてパラメータを減衰させる設定 ---
        # 0世代目は 0.2(20%)、100世代目には約 0.01(1%) になるように設定
        # 指数減衰の式: 初期値 * (減衰率 ^ 世代数)
        current_rate = max(0.01, 0.2 * (0.97 ** gen))
        
        # 周波数や振幅のノイズ幅も同様に小さくする（後半は微調整のみにする）
        current_noise_f = max(0.005, 0.03 * (0.98 ** gen))
        current_noise_a = max(0.01, 0.2 * (0.98 ** gen))

        # 1. 構造の変異（current_rate を使用）
        mutated_structure = evogym_mutate(parent.body.copy(), mutation_rate=current_rate, num_attempts=50)
        if mutated_structure is None:
            return None
        body_c, conn_c = mutated_structure

        # 2. 親のパラメータを継承し、減衰したノイズで微調整
        pf, pa, pp = parent.controller_params
        new_f = max(0.01, min(pf + random.gauss(0, current_noise_f), 0.2)) 
        new_a = max(0.2, min(pa + random.gauss(0, current_noise_a), 4.0))

        # 3. 新しい個体の作成
        child = MultiPhaseIndividual(body_c, conn_c, label, (new_f, new_a, 0.0))

        # 4. アクチュエータの座標を取得
        actuator_coords = [(x, y) for y in range(child.body.shape[1]) 
                           for x in range(child.body.shape[0]) if child.body[x, y] >= 3]

        if not actuator_coords:
            return None

        # 5. xy方向の波動パラメータを新しく生成（ここで新しい「動きのパターン」を試す）
        base_phase = random.uniform(0, 0.5)
        wave_speed_x = random.uniform(-0.1, 0.1) 
        wave_speed_y = random.uniform(-0.1, 0.1) 

        new_phases = np.zeros(child.num_actuators, dtype=np.float32)
        for i, (x, y) in enumerate(actuator_coords):
            # xとyの両方の座標に依存した位相を計算
            phase_val = base_phase + (x * wave_speed_x) + (y * wave_speed_y)
            new_phases[i] = phase_val % 1.0

        # 6. 位相配列をセット
        child.set_phases(new_phases)
        return child

class FixedSpatialWavexyMutation:
    """
    位相を「左上(0.0)から右下(0.5)」への固定グラデーションに設定する変異。
    形状と基本パラメータ(f, a)のみが進化し、リズムのパターンは固定される。
    """
    def __call__(self, parent: Individual, label: int, gen: int = 0) -> MultiPhaseIndividual:
        
        # 1. パラメータ減衰と構造変異（ここは共通）
        current_rate = max(0.01, 0.2 * (0.97 ** gen))
        current_noise_f = max(0.005, 0.03 * (0.98 ** gen))
        current_noise_a = max(0.01, 0.2 * (0.98 ** gen))

        mutated_structure = evogym_mutate(parent.body.copy(), mutation_rate=current_rate, num_attempts=50)
        if mutated_structure is None:
            return None
        body_c, conn_c = mutated_structure

        # 2. 周波数(f)と振幅(a)の継承
        pf, pa, pp = parent.controller_params
        new_f = max(0.01, min(pf + random.gauss(0, current_noise_f), 0.2)) 
        new_a = max(0.2, min(pa + random.gauss(0, current_noise_a), 4.0))

        child = MultiPhaseIndividual(body_c, conn_c, label, (new_f, new_a, 0.0))

        # 3. アクチュエータ座標取得
        actuator_coords = [(x, y) for y in range(child.body.shape[1]) 
                           for x in range(child.body.shape[0]) if child.body[x, y] >= 3]
        if not actuator_coords:
            return None

        # 4. 位相を「理想の型」に完全固定
        # 左上(0,0)が0.0、右下(4,4)が0.5になるような固定係数
        # 5マス（距離4）で 0.25 ずつズレるように設定
        fixed_speed_x = 0.0625  # 4 * 0.0625 = 0.25
        fixed_speed_y = 0.0625  # 4 * 0.0625 = 0.25
        
        new_phases = np.zeros(child.num_actuators, dtype=np.float32)
        for i, (x, y) in enumerate(actuator_coords):
            # 常に同じ勾配： 0.0 + x*0.0625 + y*0.0625
            # これにより (0,0)=0.0, (4,0)=0.25, (0,4)=0.25, (4,4)=0.5 となる
            phase_val = (x * fixed_speed_x) + (y * fixed_speed_y)
            new_phases[i] = phase_val % 1.0

        child.set_phases(new_phases)
        return child

class SpatialWaveMutation:
    def __call__(self, parent: Individual, label: int) -> MultiPhaseIndividual:
        # 1. 構造の変異（形を変える）
        mutated_structure = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if mutated_structure is None:
            return None
        body_c, conn_c = mutated_structure

        # 2. 親のパラメータ (f, a, p) を取得
        # p は配列の場合がありますが、f と a は数値であることを前提にします
        pf, pa, pp = parent.controller_params

        # 3. ロボット全体で共通の f と a を変異させる（ガウス変異）
        # 親の値に ±20% 程度のノイズを加えて微調整
        new_f = max(0.01, min(pf + random.gauss(0, 0.02), 0.2)) # 周波数
        new_a = max(0.2, min(pa + random.gauss(0, 0.1), 2.0))   # 振幅

        # 4. 新しい個体の作成（一旦新しい f, a で初期化）
        child = MultiPhaseIndividual(body_c, conn_c, label, (new_f, new_a, 0.0))

        # 5. アクチュエータの座標を取得して「うねり（位相）」を再計算
        actuator_coords = []
        for y in range(child.body.shape[1]):
            for x in range(child.body.shape[0]):
                if child.body[x, y] >= 3:
                    actuator_coords.append((x, y))

        if not actuator_coords:
            return child

        # 位相計算のパラメータも親から継承するか、新しく生成
        base_phase = random.uniform(0, 0.5)
        wave_speed_x = random.uniform(-0.1, 0.1)
        wave_speed_y = random.uniform(-0.1, 0.1)

        new_phases = np.zeros(child.num_actuators, dtype=np.float32)
        for i, (x, y) in enumerate(actuator_coords):
            # 全体で共通のタイミング(base_phase)と座標依存のズレ
            phase_val = base_phase + (x * wave_speed_x) + (y * wave_speed_y)
            new_phases[i] = phase_val % 1.0

        # 最終的なパラメータセットを反映
        child.set_phases(new_phases)
        return child

class SpatialJumpMutation:
    def __call__(self, parent: Individual, label: int) -> MultiPhaseIndividual:
        res = evogym_mutate(parent.body.copy(), mutation_rate=0.1, num_attempts=50)
        if res is None: return None
        body_c, conn_c = res

        pf, pa, pp = parent.controller_params
        
        # 1. パワー重視（a）
        if random.random() < 0.3:
            new_a = random.uniform(2.5, 4.0)
        else:
            new_a = max(0.5, min(pa + random.gauss(0, 0.2), 4.0))

        # 2. 溜め重視（f）
        new_f = max(0.01, min(pf + random.gauss(0, 0.01), 0.1))

        child = MultiPhaseIndividual(body_c, conn_c, label, (new_f, new_a, 0.0))
        actuator_coords = [(x, y) for y in range(child.body.shape[1]) 
                           for x in range(child.body.shape[0]) if child.body[x, y] >= 3]

        # 3. 同期重視（wave_speed）
        strategy = random.random()
        if strategy < 0.6: # 迷ったら全員で飛べ！
            ws_x, ws_y = 0.0, 0.0
        else:
            ws_x, ws_y = 0.0, random.uniform(-0.4, 0.4)

        base_phase = random.random()
        new_phases = np.zeros(child.num_actuators, dtype=np.float32)
        for i, (x, y) in enumerate(actuator_coords):
            new_phases[i] = (base_phase + x * ws_x + y * ws_y) % 1.0

        child.set_phases(new_phases)
        return child