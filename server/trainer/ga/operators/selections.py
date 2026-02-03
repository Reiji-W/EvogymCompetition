# server/trainer/ga/operators/selections.py
from __future__ import annotations
from abc import ABC, abstractmethod
import math
from typing import List, Tuple
from server.trainer.ga.base import Individual
from server.trainer.utils.algo_utils import get_percent_survival_evals
import numpy as np
from evogym import is_connected, has_actuator, get_full_connectivity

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
        mu = max(10, math.ceil(pop_size * pct))
        lam = max(1, pop_size - mu)

        survivors = structures[:mu]
        # ラベル振り直し（既存コード踏襲）
        for idx, s in enumerate(survivors):
            s.is_survivor = True
            s.prev_gen_label = s.label
            s.label = idx

        return survivors, lam

class HybridOppositionalSelection(BaseSelection):
    """
    エリート枠のうち 80% を上位から、20% を最下位層の反転個体から採用する
    """
    def __call__(
        self,
        structures: List[Individual],
        pop_size: int,
        num_evals: int,
        max_evaluations: int,
    ) -> Tuple[List[Individual], int]:
        
        # 全体の生存枠数(mu)を決定
        pct = get_percent_survival_evals(num_evals, max_evaluations)
        mu = max(10, math.ceil(pop_size * pct))
        lam = pop_size - mu

        # 内訳を計算 (8:2)
        mu_top = max(1, int(mu * 0.8))
        mu_bottom = mu - mu_top

        survivors = []

        # 1. 上位 80% をそのままキープ
        for i in range(mu_top):
            s = structures[i]
            s.is_survivor = True
            s.label = i # ラベル振り直し
            survivors.append(s)

        # 2. 下位 20% を反転させて採用
        # 成績が悪い順に後ろから取っていく
        bottom_candidates = structures[-mu_bottom:]
        for i, original in enumerate(bottom_candidates):
            # 左右反転 (Horizontal Flip)
            flipped_body = np.fliplr(original.body)
            
            # ロボットとして成立するかチェック
            if is_connected(flipped_body) and has_actuator(flipped_body):
                # 新しい個体として生成（コントローラはそのままでも、反転により意味が変わる）
                # --- 位相の反転を追加 ---
                f, a, p = original.controller_params
                new_p = (p + math.pi) % (2 * math.pi)  # 位相を180度ずらす
                new_params = (f, a, new_p)

                
                new_label = mu_top + i
                new_s = Individual(
                    flipped_body, 
                    get_full_connectivity(flipped_body), 
                    new_label, 
                    new_params
                )
                new_s.is_survivor = True
                survivors.append(new_s)
            else:
                # 反転して壊れた場合は、次点の優秀個体で埋めるなどのフォールバック
                fallback = structures[mu_top + i]
                fallback.is_survivor = True
                fallback.label = mu_top + i
                survivors.append(fallback)

        return survivors, lam
    
__all__ = ["BaseSelection", "TruncationSelection", "HybridOppositionalSelection"]