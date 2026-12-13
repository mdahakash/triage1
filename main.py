import os
import random
import numpy as np
import torch

from config import parse_args, get_clinical_risk_matrix
from dataset import load_and_split_data, build_dataloaders
from models import HierEffNetWithProj, VolumeContextEncoder
from train import run_training_loop
from evaluate import run_full_evaluation


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    use_hier_conformal  = not args.no_hier_conformal
    use_volume_teacher  = not args.no_volume_teacher
    use_capt            = not args.no_capt
    use_graph_smoothing = not args.no_graph_smoothing

    print(f'Run configuration for {args.run_name}:')
    print(f'  Idea 1 (Hierarchical Conformal Risk Control): {use_hier_conformal}')
    print(f'  Idea 3 (VISTA Volume Teacher): {use_volume_teacher}')
    print(f'  CAPT Adaptive Thresholds: {use_capt}')
    print(f'  Graph-Smoothed Pseudo-Labels: {use_graph_smoothing}')
    print(f'  Risk Budget: {args.risk_budget:.3f} | Delta: {args.crc_delta:.3f}')

    # Load data
    labeled_df, unlabeled_df, val_df, calib_df, test_df = load_and_split_data(
        csv_path=args.csv_path,
        img_root=args.img_root,
        local_mode=args.local_mode,
        train_ratio=args.train_ratio,
        seed=args.seed
    )

    loaders, vol_indices = build_dataloaders(
        labeled_df, unlabeled_df, val_df, calib_df, test_df,
        batch_size_labeled=args.batch_size,
        mu=args.mu,
        window=args.window,
        use_graph_smoothing=use_graph_smoothing
    )

    # Instantiate models
    model = HierEffNetWithProj(low_dim=64, pretrained=True, dropout=0.2).to(device)
    volume_module = VolumeContextEncoder(feat_dim=model.feat_dim, window=args.window).to(device)

    # Run training
    ema_model, ema_volume, history, ckpt_best_path = run_training_loop(
        model, volume_module, loaders, calib_df,
        output_dir=args.output_dir,
        run_name=args.run_name,
        device=device,
        total_steps=args.total_steps,
        eval_step=args.eval_step,
        use_hier_conformal=use_hier_conformal,
        use_volume_teacher=use_volume_teacher,
        use_capt=use_capt,
        use_graph_smoothing=use_graph_smoothing,
        risk_budget=args.risk_budget
    )

    # Run evaluation
    metrics = run_full_evaluation(
        ckpt_best_path,
        loaders,
        vol_indices['test'],
        output_dir=args.output_dir,
        run_name=args.run_name,
        use_hier_conformal=use_hier_conformal,
        use_volume_teacher=use_volume_teacher,
        device=device
    )

    print(f"\nExecution finished! Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
