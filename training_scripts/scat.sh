model=SCAT

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do

for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;

do

DATASET_NAME=$dname

CUDA_VISIBLE_DEVICES=2 python -m train_scattering dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$model training.overwrite=True \
                                  training.patience=200 model.SUP=True model.EQ=True 

CUDA_VISIBLE_DEVICES=4 python -m train_scattering dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$model training.overwrite=False \
                                  training.patience=200 model.SUP=False model.EQ=True 
done
done
