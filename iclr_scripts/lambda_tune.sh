model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID

for seed in 0;
do

# CUDA_VISIBLE_DEVICES=0 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=1 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.25 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=0 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.5 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=1 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=2 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=1 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=5 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &


# CUDA_VISIBLE_DEVICES=2 python -m iclr_runs.train_ff_tune_lambda dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=10 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &



done 