#!/bin/bash

unset LD_LIBRARY_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"


run_commands(){
    eval template="$1"
    for ((i=1; i<=1; i++)); do
        run_param="${i}o1"
        eval "$template --run $run_param --train_frac 1.0"
    done
}

cd src/


# Original STraTS trained directly on mortality.
strats_template="python main.py --dataset mimic_iii_last_admission --model_type strats --hid_dim 64 --num_layers 2 --num_heads 16 --dropout 0.2 --attention_dropout 0.2 --lr 5e-4 --gpu_id 0"
run_commands "\${strats_template}"

# Pretrained STraTS: forecasting pretraining followed by mortality fine-tuning.
#pretrained_strats_template="python main.py --pretrain_then_finetune --dataset mimic_iii_last_admission --model_type strats --hid_dim 64 --num_layers 2 --num_heads 16 --dropout 0.2 --attention_dropout 0.2 --pretrain_lr 5e-4 --pretrain_max_epochs 30 --lr 5e-5 --gpu_id 0"
#run_commands "\${pretrained_strats_template}"

# TCN mimic_iii
#template="python main.py --dataset mimic_iii_last_admission --model_type tcn --num_layers 4 --hid_dim 128 --kernel_size 4 --dropout 0.2 --lr 5e-4 --max_hours 72 --gpu_id 0"
#run_commands "\${template}"

# GRU mimic_iii
#template="python main.py --dataset mimic_iii_last_admission --model_type gru --hid_dim 64 --dropout 0.2 --lr 5e-4 --max_hours 72 --gpu_id 0"
#run_commands "\${template}"

# SAND mimic_iii
#template="python main.py --dataset mimic_iii_last_admission --model_type sand --num_layers 4 --r 24 --M 12 --hid_dim 64 --dropout 0.2 --lr 5e-4 --max_hours 72 --gpu_id 0"
#run_commands "\${template}"

# Interpnet mimic_iii
#template="python main.py --dataset mimic_iii_last_admission --model_type interpnet --hid_dim 64 --ref_points 48 --hours_look_ahead 24 --dropout 0.2 --lr 5e-4 --train_batch_size 8 --eval_batch_size 16 --gpu_id 0"
#run_commands "\${template}"

# GRUD mimic_iii
#template="python main.py --dataset mimic_iii_last_admission --model_type grud --hid_dim 64 --dropout 0.2 --lr 5e-4 --gpu_id 0"
#run_commands "\${template}"



