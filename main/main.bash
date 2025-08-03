# finetune 
# export CUDA_VISIBLE_DEVICES=7
# torchrun --nproc_per_node=1 --master_port 29512 \
# main.py --mode finetune --epochs 10 --result llama2_all2_hit1 --hit_rate_count 1 \
# --model_name "meta-llama/Llama-2-7b-chat-hf" --model_tensor 4096 --negative_count 19 \
# --category LastFM --batch_size 1 --sample_y n --gate n --injection_layer 3

# recommend
export CUDA_VISIBLE_DEVICES=7
torchrun --nproc_per_node=1 --master_port 29532 \
main.py --mode recommend --result llama2_all2_hit1 --best_epoch 7 --hit_rate_count 1 \
--model_name "meta-llama/Llama-2-7b-chat-hf" --model_tensor 4096 --negative_count 19 \
--category LastFM --batch_size 1 --gate n --seed 99 --test_result test1 --injection_layer 3