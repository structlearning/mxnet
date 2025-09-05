
export CUDA_DEVICE_ORDER=PCI_BUS_ID

seed=0

for dname in 'amazon-large';
do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m src.test_baselines dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=NSFE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 &

CUDA_VISIBLE_DEVICES=4 python -m src.test_baselines dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=SFE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 &

CUDA_VISIBLE_DEVICES=2 python -m src.test_baselines dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=ST training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 &

CUDA_VISIBLE_DEVICES=3 python -m src.test_baselines dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=REINFORCE training.overwrite=True \
                                  training.patience=200 model.depths=5 model.widths=10 &
done