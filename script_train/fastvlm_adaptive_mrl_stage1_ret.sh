# Recommended FastVLM Adaptive MRL Stage-1 config.
# CLS tasks are more memory-sensitive than VQA, so the default uses micro-batch 16
# with accumulation 2 to keep the previous effective batch size of 32. Override with
# PER_DEVICE_BATCH_SIZE=... GRAD_ACCUM_STEPS=... if your GPU has more headroom.
# Key changes vs baseline: lower LR + cosine decay, longer warmup, tuned projection weights,
# and slightly stronger spectrum regularization for more stable nested-dimension quality.
#
# Orthogonal map options for Stage-1 projections:
#   ORTHO_MAP=cayley      -> strict Cayley map
#   ORTHO_MAP=matrix_exp  -> matrix exponential map (common non-Cayley alternative)
#   ORTHO_MAP=cayley_safe -> internally routes to matrix_exp
#   ORTHO_MAP=""          -> disable re-parameterization (use explicit orthogonal_weight regularizer only)

ORTHO_MAP=""
ORTHO_WEIGHT=0.001
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"

# Compatibility mode for the previous non-Cayley orthogonal-loss setup.
# Usage: USE_PREVIOUS_ORTHO_LOSS=1 bash script_train/fastvlm_adaptive_mrl_stage1_vqa_best.sh
# This maps to: projection_orthogonal_map="" and orthogonal_weight=0.01
if [[ "${USE_PREVIOUS_ORTHO_LOSS:-0}" == "1" ]]; then
  ORTHO_MAP=""
  ORTHO_WEIGHT=0.01
fi

# Backward-compat alias (deprecated): USE_PREVIOUS_ORTHO=1 behaves the same as USE_PREVIOUS_ORTHO_LOSS=1.
if [[ "${USE_PREVIOUS_ORTHO:-0}" == "1" ]]; then
  ORTHO_MAP=""
  ORTHO_WEIGHT=0.01
fi

torchrun \
    --standalone \
    --nproc_per_node=1 \
    --master_port=29512 \
    train_ddp_one_model.py \
    --lora \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 \
    --model_name apple/FastVLM-0.5B \
    --model_backbone llava_qwen2 \
    --bf16 \
    --gradient_checkpointing \
    --pooling eos \
    --normalize True \
    --temperature 0.02 \
    --dataset_name TIGER-Lab/MMEB-train \
    --subset_name "VisDial" "CIRR" "VisualNews_i2t" "VisualNews_t2i" "MSCOCO_i2t" "MSCOCO_t2i" "NIGHTS" "WebQA" \
    --dataset_split original \
    --image_dir "./vlm2vec_train/MMEB-train" \
    --output_dir training/AdaptiveMRL_fastVLM_ret \
    --per_device_train_batch_size 32 \
    --gradient_accumulation_steps 1 \
    --learning_rate 3e-5 \
    --num_train_epochs 2 \
    --save_total_limit 5 \
    --logging_steps 1 \
    --save_strategy epoch \
    --seed 42 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --warmup_ratio 0.08 \
    --optimizer_name adamw \
    --image_resolution mid \
    --kd_loss_type adaptive_mrl_stage1 \
    --nested_dims 64 128 256 512 768 896 \
    --stage1_phase all \
    --stage1_projection_spec "896->768,768->512,512->256,256->128,128->64" \
    --align_l1_weight 1.0 \
    --full_dim_l1_weight 0.0 \
    --align_l1_weights "64:0.75,128:0.75,256:0.75,512:0.75,768:0.75" \
    --orthogonal_weight 0.001 \
    --projection_orthogonal_map "" \
    --spectrum_kl_weight 0.25 \
    --spectrum_loss_type laplacian_kl \
    --laplacian_tau 0.07 \
    --laplacian_k_eig 16 \
    --laplacian_top_k -1 \
    --spectrum_kl_pair_weights "896->768:0.8,768->512:1.0,512->256:1.2,256->128:1.0,128->64:0.8" \
    --laplacian_pair_weights "896->768:1.0,768->512:1.0,512->256:1.0,256->128:1.0,128->64:1.0"
