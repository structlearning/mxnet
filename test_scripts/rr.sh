model=NANL_FF_clique

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
# for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;
for dname in 'ptc_mm_mcis';
do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m src.test_ff_ckpt dataset.name=$DATASET_NAME task.wandb_project='My-Project'\
                                  training.batch_size=10 training.seed=$seed model.delta=1 model.LAMBDA=0 model.gamma=0\
                                  model.name=$model model.mask_sinkhorn=True model.sinkhorn_temp=0 training.overwrite=True training.loss_fn='loss_ff_V3'\
                                  model.LAMBDA2=1 model.ff_variant=HcHcT training.patience=200 training.es_type=FF checkpoint='NANL_FF_clique_ptc_mm_mcis_loss_V2_DUALSUP=True,EQ=False,Λ=2,δ=1,γ=0.75,Λ2=0.1,τ=0.05,ff_variant=HcHcT,heuristic=gflownet_20repeat_loss_V2_2024-11-20||15:49:35_ff' &



done
done 