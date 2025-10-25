task=${1:-caption}
dataset=${2:-coco2017}
gpu_id=${3:-0}
lever_lm=${4:-query_img_icd_img_text}

# Map dataset config name to dataset name used in data files
if [ "${dataset}" == "vqav2_local" ]; then
    dataset_name="vqav2"
else
    dataset_name="${dataset}"
fi

run_train() {
    local data_file=$1
 
    local ex_name_prefix="main_${task}"

    if [ "${task}" == "vqa" ]; then
        echo "==========Begin: ${ex_name_prefix}-LeverLM: ${lever_lm}==========" 
        python train.py train="${lever_lm}" \
                        data_files="${data_file}" \
                        trainer_args.max_epochs=5 \
                        trainer_args.val_check_interval=0.5 \
                        batch_size=32 \
                        lr=1e-5 \
                        weight_decay=1e-1 \
                        +trainer_args.gradient_clip_val=1.0 \
                        ex_name="${ex_name_prefix}_${lever_lm}" \
                        trainer_args.devices="[${gpu_id}]" \
                        dataset=${dataset} \
                        task=${task}

    elif [ "${task}" == "caption" ]; then
        echo "==========Begin: ${ex_name_prefix}-LeverLM: ${lever_lm}==========" 
        python train.py train="${lever_lm}" \
                        data_files="${data_file}" \
                        trainer_args.max_epochs=5 \
                        trainer_args.val_check_interval=0.5 \
                        batch_size=32 \
                        lr=1e-5 \
                        weight_decay=1e-1 \
                        +trainer_args.gradient_clip_val=1.0 \
                        ex_name="${ex_name_prefix}_freeze_adapter_non_norm_${lever_lm}" \
                        trainer_args.devices="[${gpu_id}]" \
                        dataset=${dataset} \
                        task=${task} \
                        train.lever_lm.norm=false \
                        train.lever_lm.freeze_prefix_list="[img_model,sen_model]" \
                        train.lever_lm.adapter=true
    fi
}

run_train "${task}-${dataset_name}-flamingo_3B-RandSampler-scorer:infoscore-construct_order:left-beam_size:3-few_shot:6-candidate_num:32-sample_num:2000.json"
