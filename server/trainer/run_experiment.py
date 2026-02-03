# server/trainer/run_experiment.py
from __future__ import annotations
import os, sys, shutil, argparse, math, random
from typing import List
import numpy as np
from evogym import sample_robot, hashable

from server.trainer.utils.mp_group import Group
from server.trainer.ga.base import Individual
from server.trainer.ga.engine import resolve_env, copy_active_assets           # ← evaluate_structure を消す
from server.trainer.ga.evaluator import evaluate_structure                     # ← ここからインポート
from server.trainer.ga.registry import get_mutation, get_crossover, get_selection

############ 追加したとこ ここから ############
import re
import os

# 次の実験名を取得
def next_experiment_name(saved_root="server/saved_data", prefix="experiment_"):
    os.makedirs(saved_root, exist_ok=True)

    pat = re.compile(rf"^{prefix}(\d+)$")
    max_n = 0

    for name in os.listdir(saved_root):
        m = pat.match(name)
        if m:
            max_n = max(max_n, int(m.group(1)))

    return f"{prefix}{max_n + 1:03d}"

############# 追加したとこ ここまで ############




# 世代ごとの構造体と評価結果を保存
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


# 実験実行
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

        # ★ ここから追加 ★
        f.write(f"MUTATION: {mutation_name}\n")
        f.write(f"CROSSOVER: {crossover_name}\n")
        f.write(f"SELECTION: {selection_name}\n")
        f.write(f"CUSTOM_ENV: {use_custom_env}\n")
        # ★ ここまで ★

        try:
            import evogym, gymnasium, numpy as _np  # type: ignore

            f.write(
                f"VERSIONS: evogym={getattr(evogym, '__version__', 'unknown')}, "
                f"gymnasium={getattr(gymnasium, '__version__', 'unknown')}, "
                f"numpy={_np.__version__}\n"
            )
        except Exception:
            pass

# GA 用コンポーネントの取得
    mutation = get_mutation(mutation_name)
    crossover = get_crossover(crossover_name)
    selection = get_selection(selection_name)

    # 初期集団の生成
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
    # 評価、選択、交叉、突然変異を繰り返す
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

        # 世代の保存
        structures.sort(key=lambda x: x.fitness, reverse=True)
        save_generation(home_path, gen, structures)

        if num_evals >= max_evaluations:
            break

        # 選択
        # 生存個体の決定
        survivors, lam = selection(structures, pop_size, num_evals, max_evaluations)
        children: List[Individual] = []
        next_label = len(survivors)

        #  子孫の生成
        # 交叉と突然変異で λ 個体を生成
        while len(children) < lam and num_evals < max_evaluations:
            if random.random() < 0.5:
                p1, p2 = random.sample(survivors, 2)
                c1, c2 = crossover(p1, p2)
                # --- 修正: 交叉に失敗した場合の処理を追加 ---
                for child in (c1, c2):
                    if child is None:   # 交叉失敗時はスキップ
                        continue
                    if len(children) >= lam or num_evals >= max_evaluations:
                        break
                    child.label = next_label
                    children.append(child)
                    seen_hashes.add(hashable(child.body))
                    next_label += 1
                    num_evals += 1
                # --- ここまで ---
            else:
                # 突然変異
                parent = random.choice(survivors)
                child = mutation(parent, next_label)
                if child is None:
                    continue
                if hashable(child.body) in seen_hashes:
                    continue
                children.append(child)
                seen_hashes.add(hashable(child.body))
                next_label += 1
                num_evals += 1

        structures = survivors + children
        gen += 1

    # 最終世代の保存
    print("GA complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA for EvoGym")
    # parser.add_argument("--exp_name", type=str, default="experiment_002", help="実験名。")
    parser.add_argument("--exp_name", type=str, default="auto", help="実験名。デフォルトでは自動で連番が振られます。")
    parser.add_argument("--env_name", type=str, default="Walker-v0")    # ← デフォルト環境を指定
    parser.add_argument("--pop_size", type=int, default=200)    # ← デフォルト集団サイズを200に変更
    parser.add_argument("--structure_shape", type=int, nargs=2, default=[5, 5]) # ← デフォルト構造形状を5x5に変更
    parser.add_argument("--max_evaluations", type=int, default=1200)    # ← デフォルト評価回数を1200に変更
    parser.add_argument("--num_cores", type=int, default=12)    # ← デフォルトコア数を12に変更
    parser.add_argument("--max_steps", type=int, default=1000)  # ← デフォルト最大ステップ数を1000に変更
    parser.add_argument("--max_episode_steps", type=int, default=None)  # ← デフォルトエピソード最大ステップ数をNoneに変更
    parser.add_argument("--mutation", type=str, default="default")  # ← 突然変異オペレーター指定を追加
    parser.add_argument("--crossover", type=str, default="none")    # ← 交叉オペレーター指定を追加
    parser.add_argument("--selection", type=str, default="truncation")  # ← 選択オペレーター指定を追加
    parser.add_argument(
        "--custom_env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="カスタム環境を使う（デフォルト True）。ベース環境に戻す場合は実行時に --no-custom_env。",
    )
    args = parser.parse_args()
    # 実験名の自動設定
    if args.exp_name == "auto":
        args.exp_name = next_experiment_name()
    # 実験名の表示
    print(f"Experiment Name: {args.exp_name}")


    # 実験の実行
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


# python -m server.trainer.run_experiment
# → experiment_001 という名前で実験が保存される

# python -m server.trainer.run_experiment --exp_name auto   
# →連番で実験名が振られる

# python -m server.trainer.run_experiment --exp_name auto --no-custom_env
# →連番で実験名が振られ、ベース環境で実行される

# server/trainer/ga/operators/crossovers.py
# 説明: 遺伝的アルゴリズムにおける交叉操作の基底クラスと実装。
# ファイルパス: server/trainer/ga/operators/crossovers.py
# python -m server.trainer.run_experiment --exp_name auto --no-custom_env --crossover patch