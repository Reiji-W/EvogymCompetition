# server/trainer/GA/registry.py
from __future__ import annotations
from typing import Dict
from server.trainer.ga.operators.mutations import DefaultMutation, StrongMutation
from server.trainer.ga.operators.crossovers import NoCrossover
from server.trainer.ga.operators.selections import TruncationSelection, HybridOppositionalSelection
from server.trainer.ga.operators.crossovers import CenterSplitCrossover

_mutations: Dict[str, object] = { "default": DefaultMutation(),
                                    "strong": StrongMutation() }
_crossovers: Dict[str, object] = { "none": NoCrossover(),
                                    "center_split": CenterSplitCrossover() }
_selections: Dict[str, object] = { "truncation": TruncationSelection(),
                                    "hybrid": HybridOppositionalSelection() }

def get_mutation(name: str):  return _mutations[name]
def get_crossover(name: str): return _crossovers[name]
def get_selection(name: str): return _selections[name]