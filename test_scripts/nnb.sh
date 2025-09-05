model=NNB

export CUDA_DEVICE_ORDER=PCI_BUS_ID
for seed in 0;
do
for dname in 'imdb_clean' 'rb_200_300' 'aids_mcis' 'brock-medium-relabeled' 'dsjc-medium-relabeled' 'ptc_mm_mcis' 'mutag_200_300' 'enzymes' ;
do
for decoder in 'erdos_nsfe' 'egn_orig_speed' 'gflownet' 'scattering';
do
for heuristic in 'node_degree' 'clustering_coeff' 'pagerank';
do
for samples in 1 4 8;
do
DATASET_NAME=$dname
CUDA_VISIBLE_DEVICES=0 python -m src.test_nnb dataset.name=$DATASET_NAME task.wandb_project=My-Project\
                                  training.batch_size=10 training.seed=$seed\
                                  model.name=$model training.overwrite=True \
                                  training.patience=200 model.SUP=False model.EQ=False model.decoder_steps=$samples\
                                  model.decoder_heuristic=$decoder model.hmap_heuristic=$heuristic


done
done
done
done
done