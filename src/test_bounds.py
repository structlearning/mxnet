import torch
import numpy as np
from loguru import logger
import time
from models.DIFUSCO_baselines import mc_decode_np
import wandb
from utils.data_utils import *
from omegaconf import OmegaConf
import datetime
from utils.utils import *
from functools import partial

class dotdict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def NNB_evaluate(all_pred, all_target):
    mse = torch.nn.functional.mse_loss(all_target, all_pred, reduction="mean").item()
    ratio = (torch.round(all_pred) / all_target).mean()
    std = (((all_target - all_pred) ** 2).std() / np.sqrt(len(all_target))).item()
    return std, mse, ratio

def upper_bound1(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    return (3 + np.sqrt(9 - 8 * (n-m))) // 2

def upper_bound2(G):
    A = nx.adjacency_matrix(G).todense()
    eigenvalues = np.linalg.eigvals(A)
    spectral_radius = max(abs(eigenvalues))

    return (spectral_radius + 1) // 1

def upper_bound3(G):
    A = nx.adjacency_matrix(G).todense()
    eigenvalues = np.linalg.eigvals(A)
    num_eigenvalues_less_than_minus_1 = sum(1 for x in eigenvalues if x <= -1)
    return (num_eigenvalues_less_than_minus_1 + 1) // 1

def upper_bound4(G):
    A = nx.adjacency_matrix(G).todense()
    A_complement = 1 - np.eye(A.shape[0]) - A
    rank = np.linalg.matrix_rank(A_complement)
    n = G.number_of_nodes()
    return (n - rank/2) // 1

def lower_bound1(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    delta = 2 * m / (n**2)
    return (1/(1-delta)) // 1 + 1

def lower_bound2(G):
    A = nx.adjacency_matrix(G).todense()
    val, vec = np.linalg.eig(A)
    max_idx = np.argmax(val)
    perron_root = val[max_idx]
    perron_ev = vec[:, max_idx]
    s_p = sum(perron_ev)
    return ((perron_root / (s_p**2 - perron_root)) + 1) // 1 + 1



def run():
    logger.info(conf)

    test_data = CliqueDataset(conf, "test", logger.info)
    test_data.data_type = "pyg"
    all_gt = test_data.ground_truth
    
    if conf.model.bound_method == "ub1":
        hmap_func = upper_bound1
    elif conf.model.bound_method == "ub2":
        hmap_func = upper_bound2
    elif conf.model.bound_method == "ub3":
        hmap_func = upper_bound3
    elif conf.model.bound_method == "ub4":
        hmap_func = upper_bound4
    elif conf.model.bound_method == "lb1":
        hmap_func = lower_bound1
    elif conf.model.bound_method == "lb2":
        hmap_func = lower_bound2
    else:
        raise NotImplementedError()
    
    start_time = time.time()

    all_op = []
    for gidx in range(len(test_data.corpus_graphs)):
        gr = test_data.corpus_graphs[gidx]
        op = hmap_func(gr)
        all_op.append(op)
        

    
    std, mse, ratio = NNB_evaluate(torch.tensor(all_op), torch.tensor(all_gt))
    logger.info(f"Test MSE: {mse}, Test Ratio: {ratio}, Test Std: {std}")
    logger.info(f"Time taken: {time.time() - start_time}")
    wandb.log({'test_mse_loss': mse, 'test_ratio': ratio, 'test_std': std})



if __name__ == "__main__":
    main_conf = OmegaConf.load("configs/config.yaml")
    cli_conf = OmegaConf.from_cli()
    data_conf = OmegaConf.load(f"configs/data_configs/{cli_conf.dataset.name}.yaml")
    model_conf = OmegaConf.load(f"configs/model_configs/{cli_conf.model.name}.yaml")
    conf = OmegaConf.merge(main_conf, data_conf, model_conf, cli_conf)
    conf = OmegaConf.merge(conf, cli_conf)
    run_time = "{date:%Y-%m-%d||%H:%M:%S}".format(date=datetime.datetime.now())
    print(OmegaConf.to_yaml(conf))
    
    task_name = ",".join("{}={}".format(*i) for i in conf.model.items() if (i[0] != 'classPath' and i[0] != 'name'))
    conf.log.dir = 'iclr_expt/bound_logs'
    import os
    os.makedirs(conf.log.dir, exist_ok=True)


    conf.task.name = f"{conf.model.name}_{conf.model.bound_method}_{conf.dataset.name}"

    print(OmegaConf.to_yaml(conf))

    open(f"{conf.log.dir}/{conf.task.name}.log", "w").close()  # Clear log file
    logger.add(f"{conf.log.dir}/{conf.task.name}.log")
    logger.info(OmegaConf.to_yaml(conf))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    wandb.init(
        project='ICLR2025-Bounds',
        name=conf.task.name,
        group=conf.task.name,
        config={

            'seed': conf.training.seed,

            'dataset_name': conf.dataset.name,
            'dataset_max_node_set_size': conf.dataset.max_node_set_size,
            'dataset_max_edge_set_size': conf.dataset.max_edge_set_size,
            'model_name': conf.model.name,

        }
    )


    set_seed(conf.training.seed, conf)
    run()