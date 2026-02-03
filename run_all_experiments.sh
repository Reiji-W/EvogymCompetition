#!/bin/bash
# EvogymCompetition/run_all_experiments.sh

CROSSOVERS=("uniform" "spatial_1p" "spatial_2p")
SELECTIONS=("truncation" "tournament" "ranking" "roulette")



for cro in "${CROSSOVERS[@]}"; do
    for sel in "${SELECTIONS[@]}"; do
        # 手法の組み合わせを名前に含めることで上書きを避ける
        EXP_NAME="exp_${cro}_${sel}"
       
        echo "Running: $EXP_NAME"
    
        # --exp_name で保存先フォルダ名を指定
        python -m server.trainer.run_experiment \
            --exp_name "$EXP_NAME" \
            --crossover "$cro" \
            --selection "$sel" \
            --max_evaluations 12000
    done
done


echo "=== 全ての実験が完了しました！ ==="