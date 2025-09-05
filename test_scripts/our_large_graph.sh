model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
CUDA_VISIBLE_DEVICES=0 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.75\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=0 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.75\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=1 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.25\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=1 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.25\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=2 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.75\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=2 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.75\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=4 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.25\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &

CUDA_VISIBLE_DEVICES=4 python -m src.test_ff_large_graphs dataset.name=email task.wandb_project='ICLR2025-MxNET-Test'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=2 model.gamma=0.25\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &



done 