#!/bin/bash
source env.sh
data=$(date +"%m%d")
batch=1
epochs=10
d=128
interval_scale=1.59 # 128 * 1.59 = 203.52, so the depth range stays 425–935 mm
lr=0.001
inverse_depth=False
image_scale=0.25
view_num=5
evidential=True

CUDA_VISIBLE_DEVICES=0 python train.py  \
        --dataset=dtu_yao \
        --batch_size=${batch} \
        --trainpath=$DTU_TESTING \
        --lr=${lr} \
        --epochs=${epochs} \
        --view_num=$view_num \
        --inverse_depth=${inverse_depth} \
        --image_scale=$image_scale \
        --trainlist=lists/dtu_emvs/train.txt \
        --vallist=lists/dtu_emvs/val.txt \
        --testlist=lists/dtu_emvs/test.txt \
        --numdepth=$d \
        --interval_scale=$interval_scale \
        --logdir=./checkpoints/$data \
        --evidential_method=der \
        --weight_reg=0.1 \
        --optimizer=adam \
        --early_stopping
