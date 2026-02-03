# server/trainer/GA/registry.py
from __future__ import annotations
from typing import Dict
from server.trainer.ga.operators.mutations import(
DefaultMutation,
MultiPhaseMutation,
SpatialWavexMutation,
SpatialWavexyMutation,
FixedSpatialWavexyMutation,
SpatialWaveMutation,
SpatialJumpMutation
)

from server.trainer.ga.operators.crossovers import(
    NoCrossover,
    UniformCrossover,
    SpatialOnePointCrossover,
    SpatialTwoPointCrossover
)
from server.trainer.ga.operators.selections import(
    TruncationSelection,
    TournamentSelection,
    RouletteWheelSelection,
    RankingSelection
)

_mutations: Dict[str, object] = {
    "default": DefaultMutation(),# 既存のデフォルト突然変異
    "multiphase": MultiPhaseMutation(),# セル毎に位相を変異
    "wavex": SpatialWavexMutation(),# 波打つような空間波動変異
    "wavexy": SpatialWavexyMutation(),# 横と縦両方に波打つ空間波動変異,位相を完全ランダムに変える
    "fixed_wavexy": FixedSpatialWavexyMutation(),# 固定された波動変異（左上から右下へのグラデーション）
    "wave": SpatialWaveMutation(),# 振幅や周波数も変えた一般的な空間波動変異
    "jump": SpatialJumpMutation()# ジャンプ用の空間波動変異
    }
_crossovers: Dict[str, object] = {
    "none": NoCrossover(),
    "uniform": UniformCrossover(),# 一様交叉
    "spatial_1p": SpatialOnePointCrossover(),# 空間一点交叉
    "spatial_2p": SpatialTwoPointCrossover()# 空間二点交叉
}
_selections: Dict[str, object] = {
    "truncation": TruncationSelection(),# しきい選択
    "tournament": TournamentSelection(),# トーナメント選択
    "roulette": RouletteWheelSelection(),# ルーレット選択
    "ranking": RankingSelection(),# ランキング選択
}

def get_mutation(name: str):  return _mutations[name]
def get_crossover(name: str): return _crossovers[name]
def get_selection(name: str): return _selections[name]