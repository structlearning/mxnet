model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;

do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m src.test_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF 

CUDA_VISIBLE_DEVICES=1 python -m src.test_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL 

CUDA_VISIBLE_DEVICES=5 python -m src.test_ff dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=ISO


done
done 