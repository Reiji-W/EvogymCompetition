import os
import re
import numpy as np
from tabulate import tabulate # インストールされていない場合は pip install tabulate

def aggregate_experiments(data_root="server/saved_data"):
    results = []

    # 1. 実験フォルダ（exp_...）をすべて取得
    if not os.path.exists(data_root):
        print(f"Error: Directory {data_root} not found.")
        return

    exp_dirs = [d for d in os.listdir(data_root) if d.startswith("exp_")]

    for exp_name in exp_dirs:
        exp_path = os.path.join(data_root, exp_name)
        
        # フォルダ名から設定を抽出 (例: exp_spatial_2p_tournament -> crossover=spatial_2p, selection=tournament)
        # 命名規則: exp_{crossover}_{selection}
        parts = exp_name.split('_')
        if len(parts) >= 3:
            # 最後の要素を選択方式、それ以外（exp_を除いた中間）を交叉方式とする
            selection = parts[-1]
            crossover = "_".join(parts[1:-1])
        else:
            crossover, selection = "unknown", "unknown"

        max_fitness = -float('inf')
        last_fitness = 0.0
        best_gen = -1

        # 2. 各世代の output.txt を読み込む
        gen_dirs = [d for d in os.listdir(exp_path) if d.startswith("generation_")]
        # 数値順にソート
        gen_dirs.sort(key=lambda x: int(x.split('_')[1]))

        for gen_dir in gen_dirs:
            gen_num = int(gen_dir.split('_')[1])
            output_path = os.path.join(exp_path, gen_dir, "output.txt")
            
            if os.path.exists(output_path):
                with open(output_path, 'r') as f:
                    # 各世代の最高フィットネス（1行目が最高スコアである前提）
                    line = f.readline()
                    if line:
                        try:
                            fitness = float(line.split('\t')[1])
                            if fitness > max_fitness:
                                max_fitness = fitness
                                best_gen = gen_num
                            last_fitness = fitness
                        except (IndexError, ValueError):
                            continue

        if max_fitness != -float('inf'):
            results.append({
                "Experiment": exp_name,
                "Crossover": crossover,
                "Selection": selection,
                "Best Fitness": max_fitness,
                "Final Fitness": last_fitness,
                "Best Gen": best_gen
            })

    # 3. 適応度順にランキング
    results.sort(key=lambda x: x["Best Fitness"], reverse=True)

    # 4. 表形式で出力
    if results:
        headers = results[0].keys()
        data = [r.values() for r in results]
        print("\n=== Evolutionary Strategy Performance Ranking ===")
        print(tabulate(data, headers=headers, tablefmt="grid", floatfmt=".4f"))
    else:
        print("No experimental data found.")

if __name__ == "__main__":
    aggregate_experiments()