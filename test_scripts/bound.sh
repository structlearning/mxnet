model=NNB

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;
# for dname in 'imdb_clean';
do
for bound in 'ub1' 'ub2' 'ub3' 'ub4' 'lb1' 'lb2';
do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m src.test_bounds dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$model training.overwrite=True \
                                  training.patience=200 model.bound_method=$bound


done
done
done