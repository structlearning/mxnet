# model=SFE

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do

for dname in 'amazon_large' 'email';
do
# for mname in 'SFE' 'NSFE' 'ST' 'REINFORCE';
# do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m train_baselines dataset.name=$DATASET_NAME task.wandb_project='ICLR2025-MxNET-Baselines' task.wandb_project='ICLR2025-MxNET-Baselines' \
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=SFE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 model.EQ=True model.SUP=False &

CUDA_VISIBLE_DEVICES=1 python -m train_baselines dataset.name=$DATASET_NAME task.wandb_project='ICLR2025-MxNET-Baselines' \
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=NSFE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 model.EQ=True model.SUP=False &

CUDA_VISIBLE_DEVICES=2 python -m train_baselines dataset.name=$DATASET_NAME task.wandb_project='ICLR2025-MxNET-Baselines' \
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=ST training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 model.EQ=True model.SUP=False &

CUDA_VISIBLE_DEVICES=3 python -m train_baselines dataset.name=$DATASET_NAME task.wandb_project='ICLR2025-MxNET-Baselines' \
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=REINFORCE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 model.EQ=True model.SUP=False



done
done
