# 説明: 遺伝的アルゴリズムの各種オペレーター（突然変異、交叉、選択）を登録し、名前で取得できるようにするモジュール。
# server/trainer/GA/registry.py
from __future__ import annotations
from typing import Dict

# 各種オペレーターのインポート
from server.trainer.ga.operators.mutations import DefaultMutation
from server.trainer.ga.operators.crossovers import NoCrossover, PatchAndUniformCrossover, ControlOnlyCrossover
from server.trainer.ga.operators.selections import TruncationSelection # ← ここが漏れているはずです！ [cite: 13, 15]

_mutations: Dict[str, object] = { "default": DefaultMutation() }
_crossovers: Dict[str, object] = { 
    "none": NoCrossover(), 
    "patch": PatchAndUniformCrossover(patch_size=2),    # 2x2パッチ交叉
    "control_only": ControlOnlyCrossover()              # 制御パラメータのみ交叉
}
_selections: Dict[str, object] = { "truncation": TruncationSelection() }

def get_mutation(name: str):  return _mutations[name]
def get_crossover(name: str): return _crossovers[name]
def get_selection(name: str): return _selections[name]