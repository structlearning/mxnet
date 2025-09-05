model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID
# DATASET_NAME ='gnp'
for seed in 0;
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;

DATASET_NAME=$dname


CUDA_VISIBLE_DEVICES=4 python -m train_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=0 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_mse_only'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type='FF'

CUDA_VISIBLE_DEVICES=6 python -m train_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=0 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_mse_only'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type='FF'

done
done