model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID

for seed in 0;
do
for es in 'FF' 'ISO' 'DUAL';
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;
do
for gamma in 0.25 0.75;
do
for lambda in 1 0.1;
do
CUDA_VISIBLE_DEVICES=0 python -m train_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=$gamma\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=$lambda model.ff_variant=HcHcT training.patience=200 training.es_type=$es

CUDA_VISIBLE_DEVICES=3 python -m train_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=$gamma\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=$lambda model.ff_variant=HcHcT training.patience=200 training.es_type=$es
done 
done
done
done
done