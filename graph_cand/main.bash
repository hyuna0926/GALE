export CUDA_VISIBLE_DEVICES=4,5,6,7 
torchrun \
  --nproc_per_node=4 \
  --master_port 2953 \
  train_encoder_ddp.py \
    --category Steam \
    --batch_size 512 \
    --n_epochs 100 \
    --lr 0.001 \
    --model LightGCN \
    --multi_gpu
    # --gpu 1 