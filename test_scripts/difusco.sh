
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;
do
for mname in 'DIFUSCO_MCModel';
do
DATASET_NAME=$dname

for samples in 1 4 8;
do

CUDA_VISIBLE_DEVICES=4 python -m src.test_DIFUSCO dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$mname training.overwrite=True model.SUP=False\
                                  training.patience=200 model.diffusion_type=categorical model.EQ=True model.parallel_sampling=$samples &

CUDA_VISIBLE_DEVICES=5 python -m src.test_DIFUSCO dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$mname training.overwrite=True model.SUP=False\
                                  training.patience=200 model.diffusion_type=gaussian model.EQ=True model.parallel_sampling=$samples



done
done
done
done