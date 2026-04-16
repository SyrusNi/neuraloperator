"""Train Darcy models directly from the existing JSON baseline configs."""
import argparse
import json
from pathlib import Path
import sys

import torch
import wandb
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())

from neuralop import H1Loss, LpLoss, Trainer, get_model
from neuralop.data.datasets.darcy import load_darcy_pt
from neuralop.data.transforms.data_processors import MGPatchingDataProcessor
from neuralop.training import AdamW
from neuralop.utils import count_model_params, get_wandb_api_key


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Path to a Darcy JSON config file.')
    parser.add_argument('--ckpt-dir', help='Directory used to save checkpoints')
    parser.add_argument('--device', type=int, default=0, help='CUDA device index to use (default: 0)')
    parser.add_argument('--data-root', default='D:/4/data/PDE/darcy', help='Dataset root (default: D:/4/data/PDE/darcy)')
    parser.add_argument('--seed', default=42, type=int, help='Optional random seed. Overrides config seed when set.')
    return parser.parse_args()


def build_scheduler(name, optimizer, scheduler_cfg, epochs):
    name = str(name).lower()
    if name in {'step', 'steplr'}:
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(scheduler_cfg.get('step_size', 100)),
            gamma=float(scheduler_cfg.get('gamma', 0.5)),
        )
    if name in {'cosine', 'cosineannealinglr'}:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(scheduler_cfg.get('t_max', epochs))
        )
    if name in {'reduceonplateau', 'reducelronplateau'}:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=float(scheduler_cfg.get('gamma', 0.5)),
            patience=int(scheduler_cfg.get('patience', 50)),
            mode='min',
        )
    raise ValueError(f'Unsupported scheduler={name!r}')


def model_modes(payload):
    model_type = payload['model_type'].lower()
    if model_type == 'fno':
        return payload['model']['fno']['n_modes']
    if model_type == 'so2fno':
        so2 = payload['model']['so2']
        return [so2['m_max'], so2['n_radial']]
    so2 = payload['model']['so2']
    return [payload['model']['fno']['n_modes'], so2['m_max'], so2['n_radial']]


def set_random_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    ckpt_dir = Path(args.ckpt_dir).expanduser() if args.ckpt_dir else None
    with Path(args.config).expanduser().open('r', encoding='utf-8') as f:
        payload = json.load(f)

    seed = args.seed
    data_cfg = payload['data']
    data_cfg['root'] = args.data_root
    train_cfg = payload['train']
    optimizer_cfg = payload['optimizer']
    scheduler_cfg = payload['scheduler']
    logging_cfg = payload.get('logging', {})
    wandb_cfg = logging_cfg.get('wandb', {})
    patching_cfg = payload.get('patching', {})
    verbose = bool(logging_cfg.get('verbose', False))
    use_wandb = bool(wandb_cfg.get('enabled', False))
    device = torch.device(f'cuda:{args.device}')
    is_logger = True
    model = get_model(payload).to(device)

    common = payload['model']['common']
    if use_wandb and is_logger:
        wandb.login(key=get_wandb_api_key())
        wandb.init(
            config=payload,
            name=wandb_cfg.get('run_name') or '_'.join(
                str(x) for x in [
                    payload['model_type'].lower(),
                    common['n_layers'],
                    model_modes(payload),
                    common['hidden_channels'],
                ]
            ),
            group=wandb_cfg.get('group'),
            project=wandb_cfg.get('project'),
            entity=wandb_cfg.get('entity'),
        )

    if verbose and is_logger:
        print('##### JSON CONFIG #####\n')
        print(json.dumps(payload, indent=2, sort_keys=True))
        print(f'\nseed: {seed}')
        sys.stdout.flush()

    train_loader, test_loaders, data_processor = load_darcy_pt(
        data_root=str(Path(data_cfg['root']).expanduser()),
        n_train=int(data_cfg['n_train']),
        batch_size=int(data_cfg['batch_size']),
        train_resolution=int(data_cfg['train_resolution']),
        test_resolutions=[int(data_cfg['test_resolutions'])],
        n_tests=[int(data_cfg['n_test'])],
        test_batch_sizes=[int(data_cfg['test_batch_size'])],
        encode_input=bool(data_cfg.get('encode_input', False)),
        encode_output=bool(data_cfg.get('encode_output', False)),
        channel_dim=1,
        encoding='channel-wise',
    )

    if int(patching_cfg.get('levels', 0)) > 0:
        data_processor = MGPatchingDataProcessor(
            model=model,
            in_normalizer=data_processor.in_normalizer,
            out_normalizer=data_processor.out_normalizer,
            padding_fraction=patching_cfg.get('padding', 0),
            stitching=bool(patching_cfg.get('stitching', False)),
            levels=int(patching_cfg['levels']),
            use_distributed=False,
            device=device,
        )

    optimizer_args = {'lr': float(optimizer_cfg['lr']), 'weight_decay': float(optimizer_cfg.get('weight_decay', 0.0))}
    if optimizer_cfg.get('betas') is not None:
        optimizer_args['betas'] = tuple(optimizer_cfg['betas'])
    if optimizer_cfg.get('eps') is not None:
        optimizer_args['eps'] = optimizer_cfg['eps']
    optimizer = AdamW(model.parameters(), **optimizer_args)
    scheduler = build_scheduler(scheduler_cfg['name'], optimizer, scheduler_cfg, train_cfg['epochs'])

    l2loss, h1loss = LpLoss(d=2, p=2), H1Loss(d=2)
    train_loss = h1loss if str(train_cfg['loss']).lower() == 'h1' else l2loss
    eval_losses = {'h1': h1loss, 'l2': l2loss}
    best_metric_name = f"{int(data_cfg['test_resolutions'])}_l2"

    trainer = Trainer(
        model=model,
        n_epochs=int(train_cfg['epochs']),
        device=device,
        data_processor=data_processor,
        mixed_precision=bool(train_cfg.get('mixed_precision', False)),
        wandb_log=use_wandb,
        eval_interval=int(train_cfg.get('eval_interval', 1)),
        log_output=bool(logging_cfg.get('log_output', False)),
        use_distributed=False,
        verbose=verbose and is_logger,
    )

    if is_logger:
        n_params = count_model_params(model)
        if verbose:
            print(f'\nn_params: {n_params}')
            sys.stdout.flush()
        if use_wandb:
            stats = {'n_params': n_params}
            if payload.get('n_params_baseline') is not None:
                baseline = payload['n_params_baseline']
                stats['n_params_baseline'] = (baseline,)
                stats['compression_ratio'] = (baseline / n_params,)
                stats['space_savings'] = 1 - (n_params / baseline)
            wandb.log(stats, commit=False)
            wandb.watch(model)

    trainer.train(
        train_loader=train_loader,
        test_loaders=test_loaders,
        optimizer=optimizer,
        scheduler=scheduler,
        regularizer=False,
        training_loss=train_loss,
        eval_losses=eval_losses,
        save_best=best_metric_name if ckpt_dir else None,
        save_dir=ckpt_dir if ckpt_dir else './ckpt',
    )

    if ckpt_dir:
        if is_logger:
            print(f'Saved best checkpoint by {best_metric_name} to {ckpt_dir}')
            sys.stdout.flush()

    if use_wandb and is_logger:
        wandb.finish()


if __name__ == '__main__':
    main()
