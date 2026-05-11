## on server
MUJOCO_GL=egl    python train.py --algo sac --timesteps 500000   # 有 GPU
MUJOCO_GL=osmesa python train.py --algo sac --timesteps 500000   # 純 CPU

## resume
# 先跑 200k steps
python train.py --algo sac --timesteps 200000

# 之後從某個 checkpoint 繼續
python train.py --algo sac --timesteps 300000 \
  --resume models/sac_spin_xxx/ckpt_200000.zip

## training simultaneously
# terminal 1
python train.py --algo sac --timesteps 500000

# terminal 2（同時開）
python train.py --algo ppo --timesteps 1000000 --n_envs 4


#### test the model
## basic
python test.py --model models/sac_spin_xxx/best_model.zip --algo sac --episodes 20
## video saved on server
pip install opencv-python
python test.py --model models/sac_spin_xxx/best_model.zip --algo sac --save_video out.mp4
## for the reward graph
python test.py --model models/sac_spin_xxx/best_model.zip --algo sac --plot

#################### current strategy
python train.py --algo sac --timesteps 500000 --tag baseline
python train.py --algo tqc --timesteps 500000 --tag baseline

