task=${1:-caption}
dataset=${2:-coco2017}
gpu_ids=${3:-"[0]"}


python generate_data.py beam_size=3 \
                        cand_num=32 \
                        sample_num=5000 \
                        gpu_ids="${gpu_ids}" \
                        task=${task} \
                        dataset=${dataset} \
                        few_shot_num=6