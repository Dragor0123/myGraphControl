import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import numpy as np


from utils.random import reset_random_seed
from utils.args import Arguments
from utils.sampling import collect_subgraphs
from utils.transforms import (process_attributes, obtain_attributes, compute_adaptive_threshold,
                              process_attributes_continuous, obtain_attributes_continuous)
from models import load_model
from datasets import NodeDataset
from optimizers import create_optimizer
from utils.losses import SpecControlLoss


def preprocess(config, dataset_obj, device):
    kwargs = {'batch_size': config.batch_size, 'num_workers': 4, 'persistent_workers': True, 'pin_memory': True}
    
    print('generating subgraphs....')
    
    if dataset_obj.data.train_mask.dim() > 1:
        # Multiple splits - select first split (column 0)
        train_idx = dataset_obj.data.train_mask[:, 0].nonzero().squeeze()
        test_idx = dataset_obj.data.test_mask[:, 0].nonzero().squeeze()
    else:
        # Single split
        train_idx = dataset_obj.data.train_mask.nonzero().squeeze()
        test_idx = dataset_obj.data.test_mask.nonzero().squeeze()
    
    train_graphs = collect_subgraphs(train_idx, dataset_obj.data, walk_steps=config.walk_steps, restart_ratio=config.restart)
    test_graphs = collect_subgraphs(test_idx, dataset_obj.data, walk_steps=config.walk_steps, restart_ratio=config.restart)

    # Choose processing method: continuous vs binary threshold
    if config.continuous:
        [process_attributes_continuous(g, use_adj=config.use_adj, k=config.topk, num_dim=config.num_dim) for g in train_graphs]
        [process_attributes_continuous(g, use_adj=config.use_adj, k=config.topk, num_dim=config.num_dim) for g in test_graphs]
    else:
        [process_attributes(g, use_adj=config.use_adj, threshold=config.threshold, num_dim=config.num_dim) for g in train_graphs]
        [process_attributes(g, use_adj=config.use_adj, threshold=config.threshold, num_dim=config.num_dim) for g in test_graphs]
    
        
    train_loader = DataLoader(train_graphs, shuffle=True, **kwargs)
    test_loader = DataLoader(test_graphs, **kwargs)

    return train_loader, test_loader


def finetune(config, model, train_loader, device, full_x_sim, test_loader, L_cond_full=None, lambda_max=None, full_x_orig=None):
    # Apply LoRA if enabled
    if config.lora:
        from models.lora_utils import apply_lora_to_gin_mlp, freeze_base_enable_condition, enable_lora, collect_lora_regularization

        # Parse target layers
        if config.lora_layers == 'all':
            target_layers = None  # Apply to all layers
        else:
            target_layers = [int(x) for x in config.lora_layers.split(',')]

        model = apply_lora_to_gin_mlp(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_layers=target_layers,
        )

        # Phase-1: Freeze base, enable condition path
        freeze_base_enable_condition(model)
    else:
        # freeze the pre-trained encoder (left branch) - original behavior
        for k, v in model.named_parameters():
            if 'encoder' in k:
                v.requires_grad = False

    model.reset_classifier()
    eval_steps = 3
    patience = 15
    count = 0
    best_acc = 0

    # Create optimizer (will be recreated in Phase-2 if LoRA enabled)
    params  = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = create_optimizer(name=config.optimizer, parameters=params, lr=config.lr, weight_decay=config.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    # Module 5: Initialize SpecControlLoss
    use_spec_loss = (config.cons_w > 0 or config.spec_w > 0) and config.continuous and config.band_gate
    if use_spec_loss:
        spec_criterion = SpecControlLoss(
            lambda_cons=config.cons_w,
            lambda_spec=config.spec_w,
            lambda_lora=config.lora_w if config.lora else 0.0,
            ema_tau=0.9,
            enable_cons=(config.cons_w > 0),
            enable_spec=(config.spec_w > 0),
            enable_lora=config.lora
        )
        print(f"[Module 5] SpecControlLoss enabled: λ_cons={config.cons_w}, λ_spec={config.spec_w}, λ_lora={config.lora_w if config.lora else 0.0}")
    else:
        spec_criterion = None

    # Determine total epochs
    if config.lora:
        total_epochs = config.phase1_epochs + config.phase2_epochs
    else:
        total_epochs = config.epochs

    process_bar = tqdm(range(total_epochs))

    # Detailed logging for validation
    epoch_logs = []
    alpha_log = []
    loss_log = []
    conf_log = []

    for epoch in process_bar:
        # Phase transition for LoRA
        if config.lora and epoch == config.phase1_epochs:
            print(f"\n{'='*80}")
            print(f"[Phase Transition] Epoch {epoch}: Activating LoRA")
            print(f"{'='*80}")
            enable_lora(model)
            # Recreate optimizer with new trainable params
            params = filter(lambda p: p.requires_grad, model.parameters())
            optimizer = create_optimizer(name=config.optimizer, parameters=params, lr=config.lr, weight_decay=config.weight_decay)

        epoch_loss = 0.0
        epoch_conf = []
        epoch_lora_reg = 0.0
        epoch_spec_loss = 0.0
        epoch_cons_loss = 0.0
        epoch_cls_loss = 0.0
        epoch_spec_cls_ratio = []
        epoch_band_stats = {'rms_low': [], 'rms_mid': [], 'rms_high': [], 'rms_ratio_high_low': []}
        batch_count = 0

        for data in train_loader:
            optimizer.zero_grad()
            model.train()

            data = data.to(device)

            if not hasattr(data, 'root_n_id'):
                data.root_n_id = data.root_n_index

            sign_flip = torch.rand(data.x.size(1)).to(device)
            sign_flip[sign_flip>=0.5] = 1.0; sign_flip[sign_flip<0.5] = -1.0
            x = data.x * sign_flip.unsqueeze(0)

            x_sim = full_x_sim[data.original_idx]

            # Band-gating: recompute L_cond for subgraph on-the-fly
            L_cond_sub = None
            if L_cond_full is not None and config.band_gate and full_x_orig is not None:
                # Get original features for subgraph nodes
                from utils.transforms import similarity
                x_orig_sub = full_x_orig[data.original_idx.cpu()].to(device)

                S_sub = similarity(x_orig_sub, x_orig_sub)
                S_sub = torch.clamp(S_sub, min=0.0, max=1.0)
                S_sub.fill_diagonal_(0)

                # Top-k
                N_sub = S_sub.size(0)
                k_sub = config.topk if config.topk else max(10, int(0.5 * np.log(N_sub)))
                k_sub = min(k_sub, N_sub - 1)
                topk_vals, topk_idx = torch.topk(S_sub, k_sub, dim=1)
                W_sub = torch.zeros_like(S_sub)
                for i in range(N_sub):
                    W_sub[i, topk_idx[i]] = topk_vals[i]
                W_sub = (W_sub + W_sub.t()) / 2

                # Normalize
                deg_sub = W_sub.sum(dim=1)
                deg_sub = torch.clamp(deg_sub, min=1e-12)
                D_inv = torch.diag(1.0 / torch.sqrt(deg_sub))
                W_norm = D_inv @ W_sub @ D_inv

                # Laplacian
                L_cond_sub = torch.eye(N_sub, device=W_norm.device) - W_norm
                L_cond_sub = L_cond_sub + 1e-5 * torch.eye(N_sub, device=W_norm.device)

            # Module 5: Use SpecControlLoss if enabled
            if spec_criterion is not None:
                # Get predictions + node embeddings for spectral loss
                returns = model.forward_subgraph(
                    x, x_sim, data.edge_index, data.batch, data.root_n_id,
                    L_cond_subgraph=L_cond_sub, lambda_max=lambda_max,
                    labels=data.y, epoch=epoch,
                    frozen=True,
                    return_base_control=True
                )
                Z_base, Z_control, node_h_base, node_h_control, alphas, mean_conf, band_stats = returns

                # Compute classification loss
                cls_loss = criterion(Z_control, data.y)

                # Prepare band filters for spectral loss
                band_filters = None
                if hasattr(model, 'band_filter') and model.band_filter is not None:
                    # Check if 3-band (has cheb_low/mid/high attributes) or 2-band (dynamic coeffs)
                    if hasattr(model.band_filter, 'cheb_low'):
                        # 3-band mode (BandGatingFilter)
                        band_filters = {
                            'low': model.band_filter.cheb_low,
                            'mid': model.band_filter.cheb_mid,
                            'high': model.band_filter.cheb_high,
                        }
                    # For 2-band mode (BandGatingFilter2Band), band_filters remains None
                    # since coefficients are computed dynamically

                # Prepare identity Laplacian for base (no condition)
                N_nodes = node_h_base.size(0)
                L_base = torch.eye(N_nodes, device=device) if L_cond_sub is not None else None

                # Compute composite loss using NODE embeddings for spectral loss
                loss, loss_dict = spec_criterion(
                    cls_loss, node_h_base, node_h_control,
                    L_base, L_cond_sub,
                    band_filters, lambda_max,
                    model=model
                )
            else:
                # Original path: simple classification loss
                preds, alphas, mean_conf, band_stats = model.forward_subgraph(
                    x, x_sim, data.edge_index, data.batch, data.root_n_id,
                    L_cond_subgraph=L_cond_sub, lambda_max=lambda_max,
                    labels=data.y, epoch=epoch,
                    frozen=True
                )
                loss = criterion(preds, data.y)

            # Add LoRA regularization if enabled and in Phase-2 (only when spec_criterion is not used)
            # When spec_criterion is used, LoRA reg is handled internally in SpecControlLoss
            if config.lora and epoch >= config.phase1_epochs and spec_criterion is None:
                lora_reg = collect_lora_regularization(model)
                loss = loss + config.lora_w * lora_reg
                epoch_lora_reg += lora_reg.item() if isinstance(lora_reg, torch.Tensor) else lora_reg

            loss.backward()
            optimizer.step()

            # Track metrics
            epoch_loss += loss.item()
            batch_count += 1
            if mean_conf is not None:
                epoch_conf.append(mean_conf)

            # Track spectral loss components if enabled
            if spec_criterion is not None and 'loss_dict' in locals():
                epoch_spec_loss += loss_dict.get('spec', 0.0)
                epoch_cons_loss += loss_dict.get('cons', 0.0)
                epoch_cls_loss += loss_dict.get('cls', 0.0)
                epoch_lora_reg += loss_dict.get('lora', 0.0)  # Track LoRA reg from composite loss
                if 'spec_cls_ratio' in loss_dict:
                    epoch_spec_cls_ratio.append(loss_dict['spec_cls_ratio'])

            # Track band statistics if available
            if band_stats is not None:
                epoch_band_stats['rms_low'].append(band_stats.get('rms_low', 0.0))
                # For 2-band mode, rms_mid may not exist
                if 'rms_mid' in band_stats:
                    epoch_band_stats['rms_mid'].append(band_stats.get('rms_mid', 0.0))
                epoch_band_stats['rms_high'].append(band_stats.get('rms_high', 0.0))
                epoch_band_stats['rms_ratio_high_low'].append(band_stats.get('rms_ratio_high_low', 1.0))

            # Log alphas from first few batches
            if alphas is not None and epoch == 0 and len(alpha_log) < 10:
                alpha_log.append(alphas.detach().cpu().numpy())

        # Compute epoch averages
        avg_loss = epoch_loss / batch_count
        avg_conf = np.mean(epoch_conf) if epoch_conf else None
        avg_lora_reg = epoch_lora_reg / batch_count if batch_count > 0 else 0.0
        avg_spec_loss = epoch_spec_loss / batch_count if batch_count > 0 else 0.0
        avg_cons_loss = epoch_cons_loss / batch_count if batch_count > 0 else 0.0
        avg_cls_loss = epoch_cls_loss / batch_count if batch_count > 0 else 0.0
        avg_spec_cls_ratio = np.mean(epoch_spec_cls_ratio) if epoch_spec_cls_ratio else 0.0

        # Compute band statistics averages
        avg_rms_low = np.mean(epoch_band_stats['rms_low']) if epoch_band_stats['rms_low'] else None
        avg_rms_mid = np.mean(epoch_band_stats['rms_mid']) if epoch_band_stats['rms_mid'] else None
        avg_rms_high = np.mean(epoch_band_stats['rms_high']) if epoch_band_stats['rms_high'] else None
        avg_rms_ratio = np.mean(epoch_band_stats['rms_ratio_high_low']) if epoch_band_stats['rms_ratio_high_low'] else None

        loss_log.append(avg_loss)

        if epoch % eval_steps == 0:
            acc = eval_subgraph(config, model, test_loader, device, full_x_sim, L_cond_full, lambda_max, full_x_orig, epoch)

            # Get current alpha values
            current_alphas = None
            if hasattr(model, 'band_filter') and model.band_filter is not None:
                with torch.no_grad():
                    current_alphas = torch.sigmoid(model.band_filter.band_logits).cpu().numpy()

            # Determine current phase
            phase = "P1" if config.lora and epoch < config.phase1_epochs else ("P2" if config.lora else "")

            # Log detailed info
            # Handle 2-band vs 3-band mode
            num_bands = len(current_alphas) if current_alphas is not None else 0
            log_entry = {
                'epoch': epoch,
                'phase': phase,
                'loss': avg_loss,
                'accuracy': acc,
                'alpha_low': current_alphas[0] if current_alphas is not None else None,
                'alpha_mid': current_alphas[1] if num_bands == 3 else None,
                'alpha_high': current_alphas[2] if num_bands == 3 else (current_alphas[1] if num_bands == 2 else None),
                'mean_conf': avg_conf,
                'lora_reg': avg_lora_reg if config.lora else None,
                'spec_loss': avg_spec_loss if spec_criterion is not None else None,
                'cons_loss': avg_cons_loss if spec_criterion is not None else None,
                'cls_loss': avg_cls_loss if spec_criterion is not None else None,
                'spec_cls_ratio': avg_spec_cls_ratio if spec_criterion is not None else None,
                'rms_low': avg_rms_low,
                'rms_mid': avg_rms_mid,
                'rms_high': avg_rms_high,
                'rms_ratio_high_low': avg_rms_ratio,
            }
            epoch_logs.append(log_entry)

            postfix = {"Epoch": epoch, "Loss": f"{avg_loss:.4f}", "Acc": f"{acc:.4f}"}
            if phase:
                postfix["Phase"] = phase
            if current_alphas is not None:
                # Handle 2-band vs 3-band
                if num_bands == 2:
                    postfix.update({f"α_{b}": f"{current_alphas[i]:.3f}" for i, b in enumerate(['L', 'H'])})
                elif num_bands == 3:
                    postfix.update({f"α_{b}": f"{current_alphas[i]:.3f}" for i, b in enumerate(['L', 'M', 'H'])})
            if avg_conf is not None:
                postfix["Conf"] = f"{avg_conf:.3f}"
            if config.lora and avg_lora_reg > 0:
                postfix["LoRA"] = f"{avg_lora_reg:.2e}"
            if spec_criterion is not None and avg_spec_cls_ratio > 0:
                postfix["Spec/Cls"] = f"{avg_spec_cls_ratio:.3f}"
            if avg_rms_ratio is not None:
                postfix["RMS_H/L"] = f"{avg_rms_ratio:.2f}"  # High-freq explosion detector
            process_bar.set_postfix(postfix)
            if best_acc < acc:
                best_acc = acc
                count = 0
            else:
                count += 1

        if count == patience:
            break

    return best_acc, epoch_logs


def main(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_obj = NodeDataset(config.dataset, n_seeds=config.seeds)
    dataset_obj.print_statistics()

    # Determine condition generation method
    L_cond_full = None  # For band-gating
    lambda_max = None

    if config.continuous:
        print(f"[Continuous Weighted Condition] Using top-k={config.topk if config.topk else 'auto'}")
        # For large graph, we use cpu to preprocess it rather than gpu because of OOM problem.
        if dataset_obj.num_nodes < 30000:
            dataset_obj.to(device)
        x_sim = obtain_attributes_continuous(dataset_obj.data, use_adj=False, k=config.topk).to(device)

        # Compute full L_cond for band-gating (if enabled)
        if config.band_gate:
            from utils.transforms import similarity
            from utils.normalize import get_laplacian_matrix

            X = dataset_obj.data.x.cpu()  # Ensure CPU for computation
            S = similarity(X, X)
            S = torch.clamp(S, min=0.0, max=1.0)
            S.fill_diagonal_(0)

            # Top-k sparsification
            N = S.size(0)
            k = config.topk if config.topk else max(10, int(0.5 * np.log(N)))
            topk_values, topk_indices = torch.topk(S, k, dim=1)
            W = torch.zeros_like(S)
            for i in range(N):
                W[i, topk_indices[i]] = topk_values[i]
            W = (W + W.t()) / 2

            # Symmetric normalization
            degree = W.sum(dim=1)
            degree = torch.clamp(degree, min=1e-12)
            D_inv_sqrt = torch.diag(1.0 / torch.sqrt(degree))
            W_normalized = D_inv_sqrt @ W @ D_inv_sqrt

            # Laplacian
            L_cond_full = torch.eye(N) - W_normalized
            L_cond_full = L_cond_full + 1e-5 * torch.eye(N)

            # Estimate lambda_max (on CPU)
            eigenvalues = torch.linalg.eigvalsh(L_cond_full)
            lambda_max = eigenvalues.max().item()
            print(f"[Band-Gating] L_cond computed: λ_max={lambda_max:.4f}")

            # Move to device after computation
            L_cond_full = L_cond_full.to(device)
    else:
        # Binary threshold mode (original or adaptive)
        if config.adaptive_threshold:
            threshold = compute_adaptive_threshold(config.dataset)
            print(f"[Adaptive Threshold] Using: {threshold:.3f}")
        else:
            threshold = config.threshold
            print(f"[Fixed Threshold] Using: {threshold:.3f}")

        # For large graph, we use cpu to preprocess it rather than gpu because of OOM problem.
        if dataset_obj.num_nodes < 30000:
            dataset_obj.to(device)
        x_sim = obtain_attributes(dataset_obj.data, use_adj=False, threshold=threshold).to(device)

        # Update config.threshold for subgraph processing
        config.threshold = threshold

    dataset_obj.to('cpu') # Otherwise the deepcopy will raise an error
    num_node_features = config.num_dim

    # Store original features for band-gating
    full_x_orig = dataset_obj.data.x if config.band_gate else None

    train_masks = dataset_obj.data.train_mask
    test_masks = dataset_obj.data.test_mask

    acc_list = []

    for i, seed in enumerate(config.seeds):
        reset_random_seed(seed)
        if dataset_obj.random_split:
            dataset_obj.data.train_mask = train_masks[:, seed]
            dataset_obj.data.test_mask = test_masks[:, seed]

        train_loader, test_loader = preprocess(config, dataset_obj, device)

        model = load_model(num_node_features, dataset_obj.num_classes, config, num_nodes=dataset_obj.num_nodes)
        model = model.to(device)

        # finetuning model
        best_acc, epoch_logs = finetune(config, model, train_loader, device, x_sim, test_loader, L_cond_full, lambda_max, full_x_orig)

        acc_list.append(best_acc)
        print(f'\nSeed: {seed}, Best Accuracy: {best_acc:.4f}')

        # Print detailed epoch logs for analysis
        if len(config.seeds) == 1:  # Only print detailed logs for single seed runs
            print("\n" + "="*120)
            print("DETAILED EPOCH LOGS (2-Band Mode)")
            print("="*120)

            # Check if band statistics are available
            has_band_stats = any(log.get('rms_low') is not None for log in epoch_logs)

            if config.lora and has_band_stats:
                print(f"{'Epoch':<8} {'Phase':<8} {'Loss':<10} {'Accuracy':<10} {'α_L':<8} {'α_H':<8} {'Conf':<8} {'RMS_L':<8} {'RMS_H':<8} {'H/L':<8} {'LoRA':<10}")
                print("-"*110)
            elif config.lora:
                print(f"{'Epoch':<8} {'Phase':<8} {'Loss':<10} {'Accuracy':<10} {'α_L':<8} {'α_H':<8} {'Conf':<8} {'LoRA_Reg':<10}")
                print("-"*85)
            elif has_band_stats:
                print(f"{'Epoch':<8} {'Loss':<10} {'Accuracy':<10} {'α_L':<8} {'α_H':<8} {'Conf':<8} {'RMS_L':<8} {'RMS_H':<8} {'H/L':<8}")
                print("-"*95)
            else:
                print(f"{'Epoch':<8} {'Loss':<10} {'Accuracy':<10} {'α_L':<8} {'α_H':<8} {'Conf':<8}")
                print("-"*75)

            for log in epoch_logs:
                epoch = log['epoch']
                phase = log.get('phase', '')
                loss = log['loss']
                acc = log['accuracy']
                a_l = log['alpha_low'] if log['alpha_low'] is not None else 0.0
                a_h = log['alpha_high'] if log['alpha_high'] is not None else 0.0
                conf = log['mean_conf'] if log['mean_conf'] is not None else 0.0
                lora_reg = log.get('lora_reg', 0.0) if log.get('lora_reg') is not None else 0.0

                rms_l = log.get('rms_low', 0.0) if log.get('rms_low') is not None else 0.0
                rms_h = log.get('rms_high', 0.0) if log.get('rms_high') is not None else 0.0
                rms_ratio = log.get('rms_ratio_high_low', 0.0) if log.get('rms_ratio_high_low') is not None else 0.0

                if config.lora and has_band_stats:
                    print(f"{epoch:<8} {phase:<8} {loss:<10.4f} {acc:<10.4f} {a_l:<8.4f} {a_h:<8.4f} {conf:<8.4f} {rms_l:<8.4f} {rms_h:<8.4f} {rms_ratio:<8.2f} {lora_reg:<10.4e}")
                elif config.lora:
                    print(f"{epoch:<8} {phase:<8} {loss:<10.4f} {acc:<10.4f} {a_l:<8.4f} {a_h:<8.4f} {conf:<8.4f} {lora_reg:<10.4e}")
                elif has_band_stats:
                    print(f"{epoch:<8} {loss:<10.4f} {acc:<10.4f} {a_l:<8.4f} {a_h:<8.4f} {conf:<8.4f} {rms_l:<8.4f} {rms_h:<8.4f} {rms_ratio:<8.2f}")
                else:
                    print(f"{epoch:<8} {loss:<10.4f} {acc:<10.4f} {a_l:<8.4f} {a_h:<8.4f} {conf:<8.4f}")

            # Print separator line
            if config.lora and has_band_stats:
                print("="*110 + "\n")
            elif config.lora:
                print("="*85 + "\n")
            elif has_band_stats:
                print("="*95 + "\n")
            else:
                print("="*75 + "\n")

    final_acc, final_acc_std = np.mean(acc_list), np.std(acc_list)
    print(f"# final_acc: {final_acc:.4f}±{final_acc_std:.4f}")


def eval_subgraph(config, model, test_loader, device, full_x_sim, L_cond_full=None, lambda_max=None, full_x_orig=None, epoch=0):
    model.eval()

    correct = 0
    total_num = 0
    for batch in test_loader:
        batch = batch.to(device)
        if not hasattr(batch, 'root_n_id'):
            batch.root_n_id = batch.root_n_index
        x_sim = full_x_sim[batch.original_idx]

        # Recompute L_cond for subgraph (same as training)
        L_cond_sub = None
        if L_cond_full is not None and config.band_gate and full_x_orig is not None:
            from utils.transforms import similarity
            x_orig_sub = full_x_orig[batch.original_idx.cpu()].to(device)

            S_sub = similarity(x_orig_sub, x_orig_sub)
            S_sub = torch.clamp(S_sub, min=0.0, max=1.0)
            S_sub.fill_diagonal_(0)

            N_sub = S_sub.size(0)
            k_sub = config.topk if config.topk else max(10, int(0.5 * np.log(N_sub)))
            k_sub = min(k_sub, N_sub - 1)
            topk_vals, topk_idx = torch.topk(S_sub, k_sub, dim=1)
            W_sub = torch.zeros_like(S_sub)
            for i in range(N_sub):
                W_sub[i, topk_idx[i]] = topk_vals[i]
            W_sub = (W_sub + W_sub.t()) / 2

            deg_sub = W_sub.sum(dim=1)
            deg_sub = torch.clamp(deg_sub, min=1e-12)
            D_inv = torch.diag(1.0 / torch.sqrt(deg_sub))
            W_norm = D_inv @ W_sub @ D_inv

            L_cond_sub = torch.eye(N_sub, device=W_norm.device) - W_norm
            L_cond_sub = L_cond_sub + 1e-5 * torch.eye(N_sub, device=W_norm.device)

        logits, alphas, mean_conf, band_stats = model.forward_subgraph(
            batch.x, x_sim, batch.edge_index, batch.batch, batch.root_n_id,
            L_cond_subgraph=L_cond_sub, lambda_max=lambda_max,
            labels=batch.y, epoch=epoch,
            frozen=True
        )
        preds = logits.argmax(dim=1)
        correct += (preds == batch.y).sum().item()
        total_num += batch.y.shape[0]
    acc = correct / total_num
    return acc

if __name__ == '__main__':
    config = Arguments().parse_args()
    
    main(config)