"""Runner script to launch training with predefined hyperparameters.

This script invokes the moved `retinal_vessel_segmentation_unet.py` with a
set of reproducible defaults (batch size, epochs, lr, weight decay, etc.).
It does not start training automatically unless executed by the user.
"""
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
MODULE_PATH = ROOT / 'retinal_vessel_segmentation_unet.py'
HYPERPARAMS = {
    # Editable hyperparameter block
    'batch_size': 8,
    'epochs': 50,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'loss_type': 'combined',  # options: 'bce','dice','combined'
    'features': [64, 128, 256, 512],
    'img_size': 256,
    'clahe': True,
    'num_workers': 4,
    'optimizer': 'AdamW',
    'checkpoint': str(ROOT / 'best_unet_retinal.pth'),
    'data_root': str(ROOT / 'DatasetParcial'),
    'report_path': str(ROOT / 'retinal_segmentation_report.json'),
    'report_txt': str(ROOT / 'retinal_segmentation_report.txt'),
}


def build_cmd_from_hparams(hp):
    cmd = [sys.executable, str(MODULE_PATH), '--data-root', hp['data_root']]
    cmd += ['--batch-size', str(hp['batch_size'])]
    cmd += ['--epochs', str(hp['epochs'])]
    cmd += ['--lr', str(hp['lr'])]
    cmd += ['--weight-decay', str(hp['weight_decay'])]
    cmd += ['--loss-type', hp['loss_type']]
    cmd += ['--img-size', str(hp['img_size'])]
    cmd += ['--features'] + [str(x) for x in hp['features']]
    cmd += ['--checkpoint', hp['checkpoint']]
    cmd += ['--report-path', hp['report_path']]
    cmd += ['--report-txt', hp['report_txt']]
    if hp.get('clahe'):
        cmd.append('--clahe')
        cmd.append('--use-clahe')
    cmd += ['--num-workers', str(hp.get('num_workers', 0))]
    return cmd

DEFAULT_CMD = build_cmd_from_hparams(HYPERPARAMS)


def print_command():
    print('Command to run training:')
    print(' '.join(DEFAULT_CMD))


def run(dry_run=True):
    """Run the training script. Set dry_run=False to actually execute it."""
    print_command()
    if not dry_run:
        subprocess.run(DEFAULT_CMD, check=False)


if __name__ == '__main__':
    # by default only show the command; pass 'run' as arg to execute
    run(dry_run=(len(sys.argv) == 1))
