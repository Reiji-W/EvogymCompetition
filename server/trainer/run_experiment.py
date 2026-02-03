# server/trainer/run_experiment.py
from __future__ import annotations
import os, sys, shutil, argparse, math, random
from typing import List
import numpy as np
from evogym import sample_robot, hashable

from server.trainer.utils.mp_group import Group
from server.trainer.ga.base import Individual
from server.trainer.ga.engine import (
    resolve_env,
    copy_active_assets,
    copy_custom_env_snapshot,
)
from server.trainer.ga.evaluator import evaluate_structure                     # ← ここからインポート
from server.trainer.ga.registry import get_mutation, get_crossover, get_selection


def save_generation(home_path: str, generation: int, structures: List[Individual]) -> None:
    gen_dir = os.path.join(home_path, f"generation_{generation}")
    struct_dir = os.path.join(gen_dir, "structure")
    os.makedirs(struct_dir, exist_ok=True)
    with open(os.path.join(gen_dir, "output.txt"), "w") as fout:
        for s in structures:
            np.savez(
                os.path.join(struct_dir, f"{s.label}.npz"),
                s.body,
                s.connections,
                np.array(s.controller_params, dtype=np.float32),
            )
            f_str = ",".join(f"{v:.4f}" for v in s.controller_params)
            fout.write(f"{s.label}\t{s.fitness:.4f}\t{f_str}\n")

def get_parent_tournament(candidates: List[Individual], k: int = 3) -> Individual:
    """
    トーナメント選択: 候補の中からランダムにk体を選び、その中で最強の個体を返す。
    kが大きいほど、優秀な個体が選ばれやすくなる（選択圧が高まる）。
    """
    # 候補者がk体未満の場合は、候補者数に合わせる
    k = min(k, len(candidates))
    
    # 1. ランダムにk体を選出（重複なし）
    tournament_pool = random.sample(candidates, k)
    
    # 2. その中で最もfitnessが高い個体を抽出
    winner = max(tournament_pool, key=lambda x: x.fitness)
    
    return winner

def get_parent_ranking(candidates: List[Individual]) -> Individual:
    """ランキング選択: 順位に応じた確率で1体選ぶ"""
    mu = len(candidates)
    weights = list(range(mu, 0, -1)) # 1位にmu点、最下位に1点の重み
    return random.choices(candidates, weights=weights, k=1)[0]

def run_experiment(
    exp_name: str,
    env_name: str | None,
    pop_size: int,
    structure_shape: tuple[int, int],
    max_evaluations: int,
    num_cores: int,
    max_steps: int,
    max_episode_steps: int | None = None,
    mutation_name: str = "default",
    crossover_name: str = "none",
    selection_name: str = "truncation",
    use_custom_env: bool = True,
) -> None:
    env_id, is_custom = resolve_env(env_name, max_episode_steps, force_custom=use_custom_env)
    home_path = os.path.join("server/saved_data", exp_name)
    if os.path.exists(home_path):
        shutil.rmtree(home_path)
    os.makedirs(home_path, exist_ok=True)
    if is_custom:
        copy_active_assets(home_path, env_id)
        copy_custom_env_snapshot(home_path)

    # 実験メタデータを保存（ベース/カスタム共通で ENV 名を記録）
    metadata_path = os.path.join(home_path, "metadata.txt")
    with open(metadata_path, "w") as f:
        f.write("ALGO: GA\n")
        f.write(f"ENV: {env_id}\n")
        f.write(f"POP_SIZE: {pop_size}\n")
        f.write(f"STRUCTURE_SHAPE: {structure_shape[0]} {structure_shape[1]}\n")
        f.write(f"MAX_EVALUATIONS: {max_evaluations}\n")
        f.write(f"MAX_STEPS: {max_steps}\n")
        if max_episode_steps is not None:
            f.write(f"MAX_EPISODE_STEPS: {max_episode_steps}\n")
        try:
            import evogym, gymnasium, numpy as _np  # type: ignore

            f.write(
                f"VERSIONS: evogym={getattr(evogym, '__version__', 'unknown')}, "
                f"gymnasium={getattr(gymnasium, '__version__', 'unknown')}, "
                f"numpy={_np.__version__}\n"
            )
        except Exception:
            pass

    mutation = get_mutation(mutation_name)
    crossover = get_crossover(crossover_name)
    selection = get_selection(selection_name)

    # 初期集団
    structures: List[Individual] = []
    seen_hashes = set()
    num_evals, gen = 0, 0
    for i in range(pop_size):
        body, connections = sample_robot(structure_shape)
        while hashable(body) in seen_hashes:
            body, connections = sample_robot(structure_shape)
        structures.append(Individual(body, connections, i))
        seen_hashes.add(hashable(body))
        num_evals += 1

    # 進化ループ
    while num_evals <= max_evaluations:
        print(f"Generation {gen} | evals {num_evals}/{max_evaluations}")
        group = Group()
        for s in structures:
            group.add_job(
                evaluate_structure,
                (s.body, s.connections, s.controller_params, env_id, max_steps),
                callback=s.set_reward,
            )
        group.run_jobs(num_cores)

        structures.sort(key=lambda x: x.fitness, reverse=True)
        save_generation(home_path, gen, structures)

        if num_evals >= max_evaluations:
            break

        survivors, lam = selection(structures, pop_size, num_evals, max_evaluations)
        children: List[Individual] = []
        next_label = len(survivors)

        # --- 子個体生成ループ ---
        while len(children) < lam and num_evals < max_evaluations:
            rand_val = random.random()

            # --- パターンA: 90% トーナメント選択 + 交叉 + 通常変異 ---
            if rand_val < 0.95:
                # 既存のトーナメント選択を使用
                p1 = get_parent_tournament(survivors, k=3)
                p2 = get_parent_tournament(survivors, k=3)

                attempts = 0
                while p1.label == p2.label and attempts < 10 and len(survivors) > 1:
                    p2 = get_parent_tournament(survivors, k=3)
                    attempts += 1

                c1, c2 = crossover(p1, p2)
                for child_from_cross in (c1, c2):
                    if len(children) >= lam or num_evals >= max_evaluations: break
                    
                    final_child = child_from_cross
                    for i in range(25): # 重複回避試行
                        mutated = mutation(child_from_cross, next_label) # DefaultMutation(0.01)
                        candidate = mutated if mutated is not None else child_from_cross
                        candidate.label = next_label
                        if hashable(candidate.body) not in seen_hashes or i == 24:
                            final_child = candidate
                            break
                    children.append(final_child)
                    seen_hashes.add(hashable(final_child.body))
                    next_label += 1
                    num_evals += 1

            # --- パターンB: 10% ランキング選択 + 強い変異 ---
            else:
                # ランキング選択で「中堅〜上位」から親を拾う
                parent = get_parent_ranking(survivors)
                
                final_child = None
                strong_mutation = get_mutation("strong") #
                
                for i in range(25):
                    mutated = strong_mutation(parent, next_label) # StrongMutation(0.1)
                    if mutated is not None:
                        if hashable(mutated.body) not in seen_hashes or i == 24:
                            final_child = mutated
                            break
                
                if final_child:
                    children.append(final_child)
                    seen_hashes.add(hashable(final_child.body))
                    next_label += 1
                    num_evals += 1
        # --- 世代交代 ---
        structures = survivors + children
        gen += 1

    print("GA complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA for EvoGym")
    parser.add_argument("--exp_name", type=str, default="rigid_dansa")
    parser.add_argument("--env_name", type=str, default="Walker-v0")
    parser.add_argument("--pop_size", type=int, default=240)
    parser.add_argument("--structure_shape", type=int, nargs=2, default=[5, 5])
    parser.add_argument("--max_evaluations", type=int, default=12000)
    parser.add_argument("--num_cores", type=int, default=12)
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--max_episode_steps", type=int, default=None)
    parser.add_argument("--mutation", type=str, default="default")
    parser.add_argument("--crossover", type=str, default="center_split")
    parser.add_argument("--selection", type=str, default="hybrid")
    parser.add_argument(
        "--custom_env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="カスタム環境を使う（デフォルト False）。ベース環境に戻す場合は --no-custom_env。",
    )
    args = parser.parse_args()

    run_experiment(
        exp_name=args.exp_name,
        env_name=args.env_name,
        pop_size=args.pop_size,
        structure_shape=tuple(args.structure_shape),
        max_evaluations=args.max_evaluations,
        num_cores=args.num_cores,
        max_steps=args.max_steps,
        max_episode_steps=args.max_episode_steps,
        mutation_name=args.mutation,
        crossover_name=args.crossover,
        selection_name=args.selection,
        use_custom_env=args.custom_env,
    )
    
