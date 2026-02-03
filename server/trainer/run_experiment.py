# server/trainer/run_experiment.py
from __future__ import annotations
import os, sys, shutil, argparse, math, random
from typing import List
import numpy as np
from evogym import sample_robot, hashable, is_connected, has_actuator

from server.trainer.utils.mp_group import Group
from server.trainer.ga.base import Individual
from server.trainer.ga.engine import (
    resolve_env,
    copy_active_assets,
    copy_custom_env_snapshot,
)
from server.trainer.ga.evaluator import evaluate_structure                     # ← ここからインポート
from server.trainer.ga.registry import get_mutation, get_crossover, get_selection


def is_valid_robot_body(body: np.ndarray) -> bool:
    try:
        return bool(is_connected(body) and has_actuator(body))
    except Exception:
        return False


def individual_key(ind: Individual) -> tuple:
    # 形状に加えて controller もキー化し、同形状でも異なる歩容を共存させる。
    body_key = hashable(ind.body)
    ctrl_key = tuple(np.round(np.asarray(ind.controller_params, dtype=np.float32), 3).tolist())
    return (body_key, ctrl_key)


def body_distance_ratio(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(a != b))


def pick_diverse_parents(
    survivors: List[Individual],
    *,
    elite_frac: float = 0.35,
    min_body_diff: float = 0.20,
    tries: int = 8,
) -> tuple[Individual, Individual]:
    if len(survivors) < 2:
        raise ValueError("survivors must contain at least 2 individuals")
    elite_n = max(1, int(round(len(survivors) * elite_frac)))
    elite = survivors[:elite_n]
    p1 = random.choice(elite)
    p2 = random.choice(survivors)
    for _ in range(tries):
        if p1 is p2:
            p2 = random.choice(survivors)
            continue
        if body_distance_ratio(p1.body, p2.body) >= min_body_diff:
            break
        p2 = random.choice(survivors)
    if p1 is p2:
        p1, p2 = random.sample(survivors, 2)
    return p1, p2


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
    crossover_prob: float | None = None,
    step_tuned: bool = True,
    use_custom_env: bool = True,
) -> None:
    if crossover_prob is None:
        crossover_prob = 0.82 if step_tuned else 0.55
    crossover_prob = float(max(0.0, min(1.0, crossover_prob)))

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
        f.write(f"CROSSOVER_PROB: {crossover_prob:.3f}\n")
        f.write(f"STEP_TUNED: {step_tuned}\n")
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
    best_so_far = -float("inf")
    stagnation_gens = 0

    # 初期集団
    structures: List[Individual] = []
    seen_keys = set()
    seen_body_hashes = set()
    num_evals, gen = 0, 0
    for i in range(pop_size):
        body, connections = sample_robot(structure_shape)
        while hashable(body) in seen_body_hashes:
            body, connections = sample_robot(structure_shape)
        ind = Individual(body, connections, i)
        structures.append(ind)
        seen_body_hashes.add(hashable(body))
        seen_keys.add(individual_key(ind))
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
        best_now = float(structures[0].fitness)
        if best_now > (best_so_far + 1e-6):
            best_so_far = best_now
            stagnation_gens = 0
        else:
            stagnation_gens += 1

        save_generation(home_path, gen, structures)

        if num_evals >= max_evaluations:
            break

        survivors, lam = selection(structures, pop_size, num_evals, max_evaluations)
        children: List[Individual] = []
        next_label = len(survivors)
        attempts = 0
        max_attempts = max(100, lam * 30)
        crossover_accept = 0
        mutation_accept = 0
        random_fill = 0
        immigrants_replaced = 0
        effective_crossover_prob = crossover_prob
        if step_tuned and stagnation_gens > 0:
            # Plateau時は交叉比率を引き上げて形状探索を強める。
            effective_crossover_prob = min(0.92, crossover_prob + 0.04 * min(stagnation_gens, 5))

        while len(children) < lam and num_evals < max_evaluations and attempts < max_attempts:
            attempts += 1
            if random.random() < effective_crossover_prob:
                p1, p2 = pick_diverse_parents(survivors)
                c1, c2 = crossover(p1, p2)
                for child in (c1, c2):
                    if len(children) >= lam or num_evals >= max_evaluations:
                        break
                    if not is_valid_robot_body(child.body):
                        continue
                    k = individual_key(child)
                    if k in seen_keys:
                        continue
                    child.label = next_label
                    children.append(child)
                    seen_keys.add(k)
                    next_label += 1
                    num_evals += 1
                    crossover_accept += 1
            else:
                parent = random.choice(survivors)
                child = mutation(parent, next_label)
                if child is None:
                    continue
                if not is_valid_robot_body(child.body):
                    continue
                k = individual_key(child)
                if k in seen_keys:
                    continue
                children.append(child)
                seen_keys.add(k)
                next_label += 1
                num_evals += 1
                mutation_accept += 1

        # 交叉/突然変異で不足した場合は、ランダム新規個体で穴埋めする（予算内のみ）。
        while len(children) < lam and num_evals < max_evaluations:
            body, connections = sample_robot(structure_shape)
            if not is_valid_robot_body(body):
                continue
            child = Individual(body, connections, next_label)
            k = individual_key(child)
            if k in seen_keys:
                continue
            children.append(child)
            seen_keys.add(k)
            next_label += 1
            num_evals += 1
            random_fill += 1

        # Local optimum対策: step_tuned時は一部をランダム移民に置換して多様性を維持。
        if step_tuned and len(children) >= 8:
            immigrants_target = max(1, len(children) // 10)
            replaced = 0
            tries = 0
            max_tries_imm = immigrants_target * 20
            while replaced < immigrants_target and tries < max_tries_imm:
                tries += 1
                body, connections = sample_robot(structure_shape)
                if not is_valid_robot_body(body):
                    continue
                immigrant = Individual(body, connections, -1)
                k = individual_key(immigrant)
                if k in seen_keys:
                    continue
                # Replace from lower half to preserve elites from selection/crossover.
                idx = random.randint(len(children) // 2, len(children) - 1)
                old = children[idx]
                old_k = individual_key(old)
                seen_keys.discard(old_k)
                immigrant.label = old.label
                children[idx] = immigrant
                seen_keys.add(k)
                replaced += 1
            immigrants_replaced = replaced

        structures = survivors + children
        print(
            f"  children: crossover={crossover_accept}, mutation={mutation_accept}, "
            f"random_fill={random_fill}, immigrants={immigrants_replaced}, "
            f"attempts={attempts}/{max_attempts}, "
            f"p_xo={effective_crossover_prob:.2f}, stagnation={stagnation_gens}"
        )
        gen += 1

    print("GA complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA for EvoGym")
    parser.add_argument("--exp_name", type=str, default="default_experiment")
    parser.add_argument("--env_name", type=str, default="Walker-v0")
    parser.add_argument("--pop_size", type=int, default=120)
    parser.add_argument("--structure_shape", type=int, nargs=2, default=[5, 5])
    parser.add_argument("--max_evaluations", type=int, default=1800)
    parser.add_argument("--num_cores", type=int, default=12)
    parser.add_argument("--max_steps", type=int, default=1300)
    parser.add_argument("--max_episode_steps", type=int, default=None)
    parser.add_argument("--mutation", type=str, default="default")
    parser.add_argument("--crossover", type=str, default="hybrid")
    parser.add_argument("--selection", type=str, default="truncation")
    parser.add_argument("--crossover_prob", type=float, default=None)
    parser.add_argument(
        "--step_tuned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="step地形向けのデフォルト探索設定（ONで crossover_prob既定値を0.75にする）。",
    )
    parser.add_argument(
        "--custom_env",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="カスタム環境を使う（デフォルト True）。ベース環境に戻す場合は --no-custom_env。",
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
        crossover_prob=args.crossover_prob,
        step_tuned=args.step_tuned,
        use_custom_env=args.custom_env,
    )
