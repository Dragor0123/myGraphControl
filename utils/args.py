import argparse

class Arguments:
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--seeds", type=int, nargs="+", default=[0])
        # Dataset
        self.parser.add_argument('--dataset', type=str, help="dataset name", default='Cora_ML')

        # Model configuration
        self.parser.add_argument('--layer_num', type=int, help="the number of encoder's layers", default=2)
        self.parser.add_argument('--hidden_size', type=int, help="the hidden size", default=128)
        self.parser.add_argument('--dropout', type=float, help="dropout rate", default=0.0)
        self.parser.add_argument('--activation', type=str, help="activation function", default='relu', 
                                 choices=['relu', 'elu', 'hardtanh', 'leakyrelu', 'prelu', 'rrelu'])
        self.parser.add_argument('--use_bn', action='store_true', help="use BN or not")
        self.parser.add_argument('--model', type=str, help="model name", default='GCC_GraphControl', 
                                 choices=['GCC', 'GCC_GraphControl'])
    
        # Training settings
        self.parser.add_argument('--optimizer', type=str, help="the kind of optimizer", default='adam', 
                                 choices=['adam', 'sgd', 'adamw', 'nadam', 'radam'])
        self.parser.add_argument('--lr', type=float, help="learning rate", default=1e-3)
        self.parser.add_argument('--weight_decay', type=float, help="weight decay", default=5e-4)
        self.parser.add_argument('--epochs', type=int, help="training epochs", default=200)
        self.parser.add_argument('--batch_size', type=int, default=128)
        self.parser.add_argument('--finetune', action='store_true', help="Quickly find optim parameters")
        
        # Processing node attributes
        self.parser.add_argument('--use_adj', action='store_true', help="use eigen-vectors of adjacent matrix as node attributes")
        self.parser.add_argument('--threshold', type=float, help="the threshold for discreting similarity matrix", default=0.17)
        self.parser.add_argument('--adaptive_threshold', action='store_true', help="use adaptive threshold based on dataset homophily")
        self.parser.add_argument('--continuous', action='store_true', help="use continuous weighted condition graph (no thresholding)")
        self.parser.add_argument('--topk', type=int, help="top-k neighbors for continuous condition (default: 0.5*log(N))", default=None)
        self.parser.add_argument('--num_dim', type=int, help="the number of replaced node attributes", default=32)

        # Module 2: Band-Gating
        self.parser.add_argument('--band_gate', action='store_true', help="use Chebyshev band-gating")
        self.parser.add_argument('--cheb_k', type=int, default=3, help="Chebyshev polynomial order")
        self.parser.add_argument('--alpha_high_max', type=float, default=None, help="cap high-band gate (e.g., 0.5 for heterophily)")
        self.parser.add_argument('--norm_per_band', action='store_true', help="normalize each band before aggregation (U = Σ α_b LN(U_b))")

        # Module 2: 2-Band vs 3-Band mode
        self.parser.add_argument('--band_mode', type=str, default='2band', choices=['2band', '3band'],
                                help="band-gating mode: 2-band (new) or 3-band (legacy)")
        self.parser.add_argument('--adaptive_cutoff', action='store_true', default=True,
                                help="use adaptive spectral cutoff (default: True)")
        self.parser.add_argument('--no_adaptive_cutoff', dest='adaptive_cutoff', action='store_false',
                                help="use fixed cutoff instead of adaptive")
        self.parser.add_argument('--fixed_cutoff', type=float, default=1.0,
                                help="fixed cutoff value when adaptive_cutoff=False")
        self.parser.add_argument('--adaptive_percentile', type=float, default=0.5,
                                help="energy percentile for adaptive cutoff (default: 0.5 for 50%% split)")

        # Module 3: Confidence-Aware Injection
        self.parser.add_argument('--confidence', type=str, default='none', choices=['none', 'knn', 'ema'],
                                help="confidence mode: none, knn (supervised), ema (few-shot)")
        self.parser.add_argument('--conf_k', type=int, default=10, help="k for kNN confidence")
        self.parser.add_argument('--conf_tau', type=float, default=0.9, help="EMA tau for confidence")
        self.parser.add_argument('--conf_warmup', type=int, default=10, help="confidence warm-up epochs")

        # Module 4: LoRA/Trust-Region Tuning
        self.parser.add_argument('--lora', action='store_true', help="use LoRA for trust-region tuning")
        self.parser.add_argument('--lora_rank', type=int, default=4, help="LoRA rank")
        self.parser.add_argument('--lora_alpha', type=float, default=1.0, help="LoRA alpha scaling factor")
        self.parser.add_argument('--lora_dropout', type=float, default=0.05, help="LoRA dropout")
        self.parser.add_argument('--lora_layers', type=str, default='all', help="LoRA target layers (e.g., '3,4' or 'all')")
        self.parser.add_argument('--phase1_epochs', type=int, default=80, help="Phase-1 epochs (freeze base)")
        self.parser.add_argument('--phase2_epochs', type=int, default=60, help="Phase-2 epochs (enable LoRA)")

        # Module 5: Losses
        self.parser.add_argument('--cons_w', type=float, default=0.1, help="consistency loss weight")
        self.parser.add_argument('--spec_w', type=float, default=1e-3, help="spectral alignment loss weight")
        self.parser.add_argument('--lora_w', type=float, default=1e-4, help="LoRA regularization weight")

        # self.parser.add_argument('--ad_aug', action='store_true', help="adversarial augmentation")
        self.parser.add_argument('--restart', type=float, help="the restart ratio of random walking", default=0.3)
        self.parser.add_argument('--walk_steps', type=int, help="the number of random walk's steps", default=256)

        # Node2vec config
        self.parser.add_argument('--emb_dim', type=int, default=128, help="Embedding dim for node2vec")
        self.parser.add_argument('--walk_length', type=int, default=50, help="Walk length for node2vec")
        self.parser.add_argument('--context_size', type=int, default=10, help="Context size for node2vec")
        self.parser.add_argument('--walk_per_nodes', type=int, default=10, help="Walk per nodes for node2vec")
        
    def parse_args(self):
        return self.parser.parse_args()
