# server/trainer/ga/operators/selections.py
from __future__ import annotations
from abc import ABC, abstractmethod
import math
import random
from typing import List, Tuple
from server.trainer.ga.base import Individual, MultiPhaseIndividual
from server.trainer.utils.algo_utils import get_percent_survival_evals


class BaseSelection(ABC):
    @abstractmethod
    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        """
        構成個体 `structures` は fitness で降順ソート済みである前提。
        戻り値: (survivors, lambda_count)
          - survivors: 次世代に生き残る個体（ラベルは 0..μ-1 に振り直す）
          - lambda_count: 生成すべき子個体数（λ）
        """
        ...


class TruncationSelection(BaseSelection):
    """
    しきい選択（上位 μ を残す）。μ は進捗率に応じて増加:
      μ = ceil(pop_size * get_percent_survival_evals(num_evals, max_evaluations))
      λ = pop_size - μ
    """
    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        # 進捗率に応じて μ を決定（下限 2）
        pct = get_percent_survival_evals(num_evals, max_evaluations)
        mu = max(2, math.ceil(pop_size * pct))
        lam = max(1, pop_size - mu)

        survivors = structures[:mu]
        # ラベル振り直し（既存コード踏襲）
        for idx, s in enumerate(survivors):
            s.is_survivor = True
            s.prev_gen_label = s.label
            s.label = idx

        return survivors, lam

class TournamentSelection(BaseSelection):
    """
    トーナメント選択。
    集団からランダムに数体(k)を選び、その中で最も優秀な個体を親として選出する。
    これを繰り返すことで、上位ではないが可能性のある個体にもチャンスを与える。
    """
    def __init__(self, k: int = 3):
        self.k = k

    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        
        # μ (生き残り数) と λ (生成数) の決定（既存ロジック踏襲）
        pct = get_percent_survival_evals(num_evals, max_evaluations)
        mu = max(2, math.ceil(pop_size * pct))
        lam = max(1, pop_size - mu)

        survivors = []
        # μ体選出されるまでトーナメントを繰り返す
        for i in range(mu):
            # 全個体からランダムにk体サンプリング
            participants = random.sample(structures, self.k)
            # その中で最も適応度が高い（fitnessが最大）個体を選ぶ
            winner = max(participants, key=lambda x: x.fitness)
            
            # --- ここを修正！ ---
            # winner をそのまま入れず、MultiPhaseIndividual としてコピーを作成する
            new_s = MultiPhaseIndividual(
                winner.body.copy(), 
                winner.connections.copy(), 
                winner.label, 
                winner.controller_params
            )
            # 適応度（fitness）も忘れずに引き継ぐ
            new_s.fitness = winner.fitness
            survivors.append(new_s)

        # ラベルの振り直し（既存コードの仕様に合わせる）
        for idx, s in enumerate(survivors):
            s.is_survivor = True
            s.prev_gen_label = s.label
            s.label = idx

        return survivors, lam

class RouletteWheelSelection(BaseSelection):
    """
    ルーレット選択。
    各個体の適応度を重みとして、確率的に親を選ぶ方式。
    適応度が高いほど選ばれやすいが、低い個体にもわずかなチャンスが残る。
    """
    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        
        pct = get_percent_survival_evals(num_evals, max_evaluations)
        mu = max(2, math.ceil(pop_size * pct))
        lam = max(1, pop_size - mu)

        # 全体の適応度の合計を計算
        # 負の値を防ぐため、最小値を基準に下駄を履かせるなどの処理が一般的ですが
        # 前進距離（正の値）であればそのまま使えます。
        fitness_scores = [max(0.0001, s.fitness) for s in structures]
        
        # random.choices を使って重み付きサンプリング（重複あり）
        survivors = random.choices(structures, weights=fitness_scores, k=mu)

        # ラベルの振り直し（既存ロジックに合わせる）
        for idx, s in enumerate(survivors):
            # 参照が重複するためコピーを作成して追加
            new_s = MultiPhaseIndividual(s.body.copy(), s.connections.copy(), idx, s.controller_params)
            new_s.fitness = s.fitness
            new_s.is_survivor = True
            new_s.prev_gen_label = s.label
            survivors[idx] = new_s

        return survivors, lam

class RankingSelection(BaseSelection):
    """
    ランキング選択。
    適応度の絶対値ではなく、集団内の「順位」に基づいて選択確率を決定する。
    これによって、少数のエリートによる過剰な支配（早期収束）を防ぐ。
    """
    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        
        pct = get_percent_survival_evals(num_evals, max_evaluations)
        mu = max(2, math.ceil(pop_size * pct))
        lam = max(1, pop_size - mu)

        # 1. 適応度で降順ソート（念のため再実行）
        sorted_structs = sorted(structures, key=lambda x: x.fitness, reverse=True)
        
        # 2. 順位に基づいた重み付け
        # 1位には mu、2位には mu-1、... 最下位には 1 の重みを与える
        weights = [len(sorted_structs) - i for i in range(len(sorted_structs))]
        
        # 3. 重み付きサンプリング
        selected = random.choices(sorted_structs, weights=weights, k=mu)

        survivors = []
        for idx, s in enumerate(selected):
            # 個体のコピーを作成
            new_s = MultiPhaseIndividual(s.body.copy(), s.connections.copy(), idx, s.controller_params)
            new_s.fitness = s.fitness
            new_s.is_survivor = True
            new_s.prev_gen_label = s.label
            survivors.append(new_s)

        return survivors, lam

__all__ = ["BaseSelection", "TruncationSelection", "TournamentSelection", "RouletteWheelSelection", "RankingSelection"]