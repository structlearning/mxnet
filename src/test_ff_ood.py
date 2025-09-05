
import torch
from loguru import logger
import time
import datetime
from utils.utils import *
from utils.training_utils import *
from utils.model_utils import *
from utils.data_utils import *
import utils.loss_utils as lu
from omegaconf import OmegaConf
import wandb
from collections import defaultdict 


class CliqueDatasetOOD(object):
    def __init__(self, conf, mode='train', printer=None):
        self.dataset = conf.dataset.name
        self.path = conf.dataset.path
        self.mode = mode
        self.print = printer
        self.batch_size = conf.training.batch_size
        self.feature_type = conf.dataset.feature_type
        self.data_type = conf.dataset.data_type
        self.alignment_type = conf.dataset.alignment_type  
        self.max_node_set_size = conf.dataset.max_node_set_size
        self.max_edge_set_size = conf.dataset.max_edge_set_size
        self.device = conf.training.device
        self.load_graphs()
        
    def load_graphs(self):
        """
        self.corpus_graphs : list of nx graphs
        self.ground_truth : list of max_clique grount truth values
        self.query_graphs : list of complete nx graphs (fixed template)
        """
        # Load graphs and ground_truths
        if self.print:
            self.print(f'Loading graphs from {self.path}/{self.dataset}')
        self.corpus_graphs = pickle.load(open(f'{self.path}/{self.dataset}/graphs/{self.mode}.pkl', 'rb'))
        self.ground_truth = pickle.load(open(f'{self.path}/{self.dataset}/truth/{self.mode}.pkl', 'rb'))
        assert len(self.corpus_graphs) == len(self.ground_truth)
        print("Pkl load done")
        self.corpus_graph_node_sizes = [x.number_of_nodes() for x in self.corpus_graphs]
        self.corpus_graph_edge_sizes = [x.number_of_edges() for x in self.corpus_graphs]
        
        if self.dataset in ['aids_mcis', 'ptc_mm_mcis']:
            self.mcis_graph_pairs = pickle.load(open(f'{self.path}/{self.dataset}/tuple_of_graphs/{self.mode}.pkl', 'rb'))
            self.set1_graphs, self.set2_graphs = self.mcis_graph_pairs
            self.set1_node_sizes = [x.number_of_nodes() for x in self.set1_graphs]
            self.set2_node_sizes = [x.number_of_nodes() for x in self.set2_graphs]
            self.set1_edge_sizes = [x.number_of_edges() for x in self.set1_graphs]
            self.set2_edge_sizes = [x.number_of_edges() for x in self.set2_graphs]
            self.set1_adj_list = self.fetch_subgraph_adjacency_info(self.set1_graphs)
            self.set2_adj_list = self.fetch_subgraph_adjacency_info(self.set2_graphs)


        if self.data_type == 'gmn':
            self.max_query_template_size = 2 * int(max(self.ground_truth))
            self.query_graphs =  [nx.complete_graph(x) for x in range(2,self.max_query_template_size)]
            self.packed_query_graphs = self._pack_batch(self.query_graphs)
            self.query_graph_node_sizes = [x.number_of_nodes() for x in self.query_graphs]
            self.query_graph_edge_sizes = [x.number_of_edges() for x in self.query_graphs]

            self.query_adj_list = self.fetch_subgraph_adjacency_info(self.query_graphs)

        self.corpus_adj_list = self.fetch_subgraph_adjacency_info(self.corpus_graphs) 
        print("going to preprocess")
        self.preprocess_subgraphs_to_pyG_data() 

        self.list_all_truth = []
        for id in range(len(self.corpus_graphs)):
            self.list_all_truth.append(
                (id, self.ground_truth[id])
            )

    def create_pyG_data_object(self, g):
        assert self.feature_type == "One"
        x1 = torch.ones((g.number_of_nodes(), 1),device=self.device, dtype=torch.float32)
        edges = np.array(g.edges).T
        edges_flip = np.flip(edges, axis=0)
        edge_index = torch.tensor(np.concatenate([edges, edges_flip], axis=1),device=self.device,dtype=torch.long) 
        
        # TODO: save sizes and whatnot as per mode - node/edge
        return Data(x=x1, edge_index=edge_index), g.number_of_nodes()

    def preprocess_subgraphs_to_pyG_data(self):
        """
        self.query_graph_data_list
        self.query_graph_size_list
        self.corpus_graph_data_list
        self.corpus_graph_size_list
        """
        assert self.feature_type == "One"
        self.num_features = 1
        self.graph_data_list = []
        self.graph_size_list = []
        n_graphs = len(self.corpus_graphs)
        for i in range(n_graphs):
            data, size = self.create_pyG_data_object(self.corpus_graphs[i])
            self.graph_data_list.append(data)
            self.graph_size_list.append(size)
    
    def fetch_subgraph_adjacency_info(self, glist):
        """
        self.query_graph_adj_list
        self.corpus_graph_adj_list
        """
        graph_adj_list = []
        n_graphs = len(glist)
        for i in range(n_graphs):
            g = glist[i]
            x1 = torch.tensor(nx.adjacency_matrix(g).todense(), device=self.device, dtype=torch.float32)
            x2 = F.pad(
                x1,
                pad=(
                    0,
                    self.max_node_set_size - x1.shape[1],
                    0,
                    self.max_node_set_size - x1.shape[0],
                ),
            )
            graph_adj_list.append(x2)
        return graph_adj_list    
            
    def create_batches(self, shuffle, input_list=None):
        """
        create batches as is and return number of batches created
        shuffle: set to true when training. False during eval (if batching needed during eval)
        """
        if input_list is None:
            list_all = self.list_all_truth
        else:
            list_all = input_list

        if shuffle:
            random.shuffle(list_all)
        self.batches = []
        for i in range(0, len(list_all), self.batch_size):
            self.batches.append(list_all[i : i + self.batch_size])

        self.num_batches = len(self.batches)

        return self.num_batches


    def _pack_batch(self, graphs): 
        """Pack a batch of graphs into a single `GraphData` instance.
        Args:
            graphs: a list of generated networkx graphs.
        Returns:
            graph_data: a `GraphData` instance, with node and edge indices properly
            shifted.
        """
        from_idx = []
        to_idx = []
        graph_idx = []

        n_total_nodes = 0
        n_total_edges = 0
        for i, g in enumerate(graphs):
            n_nodes = g.number_of_nodes()
            n_edges = g.number_of_edges()
            edges = np.array(g.edges(), dtype=np.int32)
            # shift the node indices for the edges
            from_idx.append(edges[:, 0] + n_total_nodes)
            to_idx.append(edges[:, 1] + n_total_nodes)
            graph_idx.append(np.ones(n_nodes, dtype=np.int32) * i)

            n_total_nodes += n_nodes
            n_total_edges += n_edges

        GraphData = collections.namedtuple(
            "GraphData",
            [
                "from_idx",
                "to_idx",
                "node_features",
                "edge_features",
                "graph_idx",
                "n_graphs",
            ],
        )


        return GraphData(
                    from_idx = torch.tensor(np.concatenate(from_idx, axis=0), dtype=torch.int64, device=self.device),
                    to_idx = torch.tensor(np.concatenate(to_idx, axis=0), dtype=torch.int64, device=self.device),
                    graph_idx = torch.tensor(np.concatenate(graph_idx, axis=0), dtype=torch.int64, device=self.device),
                    n_graphs = len(graphs),
                    node_features = torch.ones(n_total_nodes, 1, dtype=torch.float, device=self.device),
                    edge_features = torch.ones(n_total_edges, 1, dtype=torch.float, device=self.device)
                )

    def fetch_batched_data_by_id(self, i):
        """
        returns
        batch_corpus_graphs  : graph node, edge info
        all_sizes : this is required to create padding tensors for
                    batching variable size graphs
        batch_target    : maxclique ground truth values 
        """
        if i >= self.num_batches:
            raise IndexError('Fetched index is greater than number of batches')
        
        batch = self.batches[i]
        a, b = zip(*batch)
        corpus_idx_list = list(a)
        score = list(b)

        if self.data_type == 'gmn':
            g1 = [self.corpus_graphs[i] for i in corpus_idx_list]
        else:
            g1 = [self.graph_data_list[i] for i in corpus_idx_list]


        batch_corpus_node_size = [self.corpus_graph_node_sizes[i] for i in a]
        batch_corpus_edge_size = [self.corpus_graph_edge_sizes[i] for i in a]
        batch_corpus_adj = [self.corpus_adj_list[i] for i in a]

        if self.data_type == 'gmn':
            batch_corpus_graphs = self._pack_batch(g1)
        else:
            batch_corpus_graphs = Batch.from_data_list(g1)
    
        batch_target = torch.tensor(score, dtype=torch.float, device=self.device)
        return batch_corpus_graphs, batch_corpus_node_size, batch_corpus_edge_size, batch_target, batch_corpus_adj
    
   
    def fetch_batched_tuple_data_by_id(self, i):
        if i >= self.num_batches:
            raise IndexError('Fetched index is greater than number of batches')
        
        batch = self.batches[i]
        a, b = zip(*batch)
        idx_list = list(a)
        score = list(b)
                
        if self.data_type == 'gmn':
            g1 = [self.set1_graphs[i] for i in idx_list]
            g2 = [self.set2_graphs[i] for i in idx_list]
            g1_node_sizes = torch.tensor([self.set1_node_sizes[i] for i in idx_list], device=self.device)
            g2_node_sizes = torch.tensor([self.set2_node_sizes[i] for i in idx_list], device=self.device)
            g1_adj = [self.set1_adj_list[i] for i in idx_list]
            g2_adj = [self.set2_adj_list[i] for i in idx_list]

            all_data = self._pack_batch(
                list(itertools.chain.from_iterable(zip(g1, g2)))
            )
        else:
           raise NotImplementedError("Use GMN")
       
    
        return (
            all_data,
            list(zip(g1_node_sizes, g2_node_sizes)),
            torch.tensor(score, dtype=torch.float, device=self.device),
            list(zip(g1_adj, g2_adj))
        )

def get_metrics(pred, target, round=False, name="iso", sampler_type="val"):
    all_pred = torch.cat(pred, dim=0)
    if round:
        all_pred = torch.round(all_pred)
    all_target = torch.cat(target, dim=0)
    mse = torch.nn.functional.mse_loss(all_target, all_pred, reduction="mean").item()
    sum_p_std = (((all_target - all_pred)**2).std() / np.sqrt(len(all_target))).item()
    return sum_p_std, mse



def test():
    test_data = CliqueDatasetOOD(conf, "test", logger.info)
    run = 'testing'

    ckpt = list(filter(lambda x: conf.master_dataset in x, all_ckpts))
    assert len(ckpt) == 1, f"Multiple or no checkpoints found for {conf.dataset.name}"
    ckpt = ckpt[0]
    import re
    match = re.search(r'τ=([0-9]*\.?[0-9]+)', ckpt)
    tau = float(match.group(1))
    conf.model.sinkhorn_temp = tau
    logger.info(f"Using tau: {tau}")

    model = get_class(f"{conf.model.classPath}.{conf.model.name}")(conf, gmn_config).to(conf.training.device)
    model.load_state_dict(torch.load(os.path.join(CKPT_PATH, ckpt))['model_state_dict'])
    start_time = time.time()

    (iso_std, iso_mse), (int_std, int_mse), (float_std, float_mse) = ff_evaluate(model, test_data, "test")

   
    logger.info(f"TEST | iso_mse: {iso_mse:.6f} ff-float_mse: {float_mse:.6f} ff-int_mse: {int_mse:.6f}  iso_std: {iso_std:.6f} ff-float_std: {float_std:.6f} ff-int_std: {int_std:.6f} Time: {time.time()-start_time:.6f}")
    wandb.log({'test_iso_mse_loss': iso_mse, 'test_ff-float_mse_loss': float_mse, 'test_ff-int_mse_loss': int_mse, 'test_iso_std': iso_std, 'test_ff-float_std': float_std, 'test_ff-int_std': int_std})



def ff_evaluate(model, sampler, sampler_type="val"):
    """
    Evaluation schema: 
    - Current: Only uses iso_output
    -> Future ideas: track both ff output and iso output
    """
    
    model.eval()

    iso_preds = []
    ff_preds = []
    targets = []

    n_batches = sampler.create_batches(shuffle=False)
    for i in range(n_batches):
        (
            corpus_batch_data, 
            corpus_batch_data_node_sizes, 
            corpus_batch_data_edge_sizes, 
            batch_target, 
            corpus_batch_adj
        ) = sampler.fetch_batched_data_by_id(i)
        iso_out, ff_pred = model(sampler.packed_query_graphs,  
            sampler.query_graph_node_sizes, 
            sampler.query_graph_edge_sizes, 
            sampler.query_adj_list, 
            corpus_batch_data,
            corpus_batch_data_node_sizes, 
            corpus_batch_data_edge_sizes,
            corpus_batch_adj)

        iso_pred = ((iso_out[:,:-1] - iso_out[:,1:]) > model.delta).long().argmax(-1)+ 2

        iso_preds.append(iso_pred.data)
        ff_preds.append(ff_pred.data)
        targets.append(batch_target)

    return    get_metrics(iso_preds, targets, name="iso", sampler_type=sampler_type),\
              get_metrics(ff_preds, targets, round=True, name="ff-int", sampler_type=sampler_type),\
              get_metrics(ff_preds, targets, round=False, name="ff-float", sampler_type=sampler_type)







if __name__ == "__main__":
    main_conf = OmegaConf.load("configs/config.yaml")
    cli_conf = OmegaConf.from_cli()
    data_conf = OmegaConf.load(f"configs/data_configs/{cli_conf.master_dataset}.yaml")
    model_conf = OmegaConf.load(f"configs/model_configs/{cli_conf.model.name}.yaml")
    conf = OmegaConf.merge(main_conf, data_conf, model_conf, cli_conf)
    conf = OmegaConf.merge(conf, cli_conf)
    run_time = "{date:%Y-%m-%d||%H:%M:%S}".format(date=datetime.datetime.now())
    print(OmegaConf.to_yaml(conf))


    test_data_conf = OmegaConf.load(f"configs/data_configs/{conf.dataset.name}.yaml")

    old_max_clique_size = conf.dataset.max_clique_size

    conf.dataset.max_clique_size = test_data_conf.dataset.max_clique_size
    
    name_removal_set = {'classPath', 'name', 'sinkhorn_num_iters', 'mask_sinkhorn'}
    # Our Model. No meaning of EQ here
    assert not conf.model.EQ 

    
    def greek_letter_to_unicode_map(letter):
        # print(letter)
        if letter == 'sinkhorn_temp':
            return '\u03c4'
        if letter == 'gamma':
            return '\u03b3'
        elif letter == 'delta':
            return '\u03b4'
        elif letter == 'LAMBDA':
            return '\u039b'
        elif letter == 'LAMBDA2':
            return '\u039b2'
        else:
            return letter

    # if conf.training.es_type == "ISO":
    #     es_name = "ISO"
    # elif conf.training.es_type == "FF":
    #     es_name = "FF"
    # elif conf.training.es_type == "DUAL":
    #     es_name = "DUAL"
    # else: raise NotImplementedError()

    conf.base_dir = 'iclr_expt/ood_results'
    conf.log.dir = 'iclr_expt/ood_results/logs'
    os.makedirs(conf.log.dir, exist_ok=True)

    # **

    conf.task.name = f"{conf.model.name}_Model={conf.master_dataset}\tTestSet={conf.dataset.name}"

    print(OmegaConf.to_yaml(conf))


    # CKPT_PATH = f'our_best_models/{es_name}'
    CKPT_PATH = 'overall_best_models'
    all_ckpts = os.listdir(CKPT_PATH)

    open(f"{conf.log.dir}/{conf.task.name}.log", "w").close()  # Clear log file
    logger.add(f"{conf.log.dir}/{conf.task.name}.log")
    logger.info(OmegaConf.to_yaml(conf))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    logger.info(f'Loading {conf.model.name} on {conf.master_dataset} dataset, and testing on {conf.dataset.name} dataset')
    logger.info(f'Old max_clique_size: {old_max_clique_size} New max_clique_size: {conf.dataset.max_clique_size}')
    # logger.info(f'Old dataset path: {old_dataset_path} New dataset path: {conf.dataset.path}')

    wandb.init(
        project=conf.task.wandb_project,
        name=conf.task.name,
        group=conf.task.name,
        config={

            'learning_rate': conf.training.learning_rate,
            'weight_decay': conf.training.weight_decay,
            'dropout': conf.training.dropout,
            'num_epochs': conf.training.num_epochs,
            'seed': conf.training.seed,
            'master_dataset': conf.master_dataset,
            'batch_size': conf.training.batch_size,
            'dataset_name': conf.dataset.name,
            'dataset_max_node_set_size': conf.dataset.max_node_set_size,
            'dataset_max_edge_set_size': conf.dataset.max_edge_set_size,
            'model_name': conf.model.name,
            'gamma': conf.model.gamma,
            'delta': conf.model.delta,
            'LAMBDA': conf.model.LAMBDA,
            'LAMBDA2': conf.model.LAMBDA2,
            # 'es_type': conf.training.es_type,
        }
    )


    set_seed(conf.training.seed)
    gmn_config = modify_gmn_main_config(get_default_gmn_config(conf), conf, logger)
    test()
