# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name HalfCheetah-v3 --config.temp 0.2
# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name Humanoid-v3 --config.temp 0.02
# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name Ant-v3 --config.temp 0.05
# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name Walker2d-v3 --config.temp 0.01
# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name Hopper-v3 --config.temp 0.05
# XLA_PYTHON_CLIENT_MEM_FRACTION=.1 python3 train_score_matching_online.py --config configs/max_entropy_learner_config.py --env_name Swimmer-v3 --config.temp 0.01

use_gage=True
for task in Humanoid Ant Walker2d #HalfCheetah Hopper Swimmer
do
for seed in 26202127 26192416 1484620 72346654 32225970
do
for gage_init_std in 0.3 0.4 0.5 0.6
do
for scale_max_return in 1.0 1.5 2.0
do

run_name=$task\_g-$gage_init_std\_scale-$scale_max_return\_seed-$seed
XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 python3 train_score_matching_online.py --config configs/sac_config.py --seed=$seed \
    --env_name $task-v3 --run_name=$run_name --scale_max_return=$scale_max_return --gage_init_std=$gage_init_std --use_gage=$use_gage

done
done
done
done