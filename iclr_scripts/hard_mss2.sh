model=NANL_FF_clique_hard_MSS

export CUDA_DEVICE_ORDER=PCI_BUS_ID

for seed in 0;
do
# CUDA_VISIBLE_DEVICES=5 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=6 python -m iclr_runs.train_ff_hardmss dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.5 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=1 python -m iclr_runs.train_ff_hardmss dataset.name='dsjc-medium-relabeled' task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &


# CUDA_VISIBLE_DEVICES=3 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=4 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.01 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &


# CUDA_VISIBLE_DEVICES=5 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=6 python -m iclr_runs.train_ff_hardmss dataset.name=ptc_mm_mcis task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.5 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=0 python -m iclr_runs.train_ff_hardmss dataset.name='dsjc-medium-relabeled' task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF &


# CUDA_VISIBLE_DEVICES=1 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.25\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &

# CUDA_VISIBLE_DEVICES=2 python -m iclr_runs.train_ff_hardmss dataset.name=imdb_clean task.wandb_project='ICLR2025-ablation-clean'\
#                                   training.batch_size=10 training.seed=0 model.delta=1 model.LAMBDA=2 model.gamma=0.75\
#                                   model.name=NANL_FF_clique_hard_MSS model.mask_sinkhorn=True model.sinkhorn_temp=0.05 training.overwrite=True training.loss_fn='loss_ff_V3'\
#                                   model.LAMBDA2=0.1 model.ff_variant=HcHcT training.patience=200 training.es_type=DUAL &


done 