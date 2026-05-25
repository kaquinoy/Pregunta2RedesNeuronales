"""Generate training curves and evaluation figures from the JSON report."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_report(report_path: Path) -> dict:
    if not report_path.exists():
        raise FileNotFoundError(f'Report file not found: {report_path}')
    with report_path.open('r', encoding='utf-8') as f:
        return json.load(f)


def plot_history(history: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    if not history:
        print('No history data found in report. No plots were generated.')
        return []

    saved_files = []
    epochs = list(range(1, len(history.get('train_loss', [])) + 1))
    if history.get('train_loss') and history.get('val_loss'):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history['train_loss'], label='Train loss', marker='o')
        plt.plot(epochs, history['val_loss'], label='Val loss', marker='o')
        plt.title('Train / Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()
        loss_path = out_dir / 'loss_curves.png'
        plt.savefig(loss_path, bbox_inches='tight')
        plt.close()
        saved_files.append(loss_path)

    if history.get('val_iou'):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history['val_iou'], label='Val IoU', marker='o', color='#2c7fb8')
        plt.title('Validation IoU')
        plt.xlabel('Epoch')
        plt.ylabel('IoU')
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.legend()
        iou_path = out_dir / 'val_iou.png'
        plt.savefig(iou_path, bbox_inches='tight')
        plt.close()
        saved_files.append(iou_path)

    return saved_files


def plot_final_metrics(report: dict, out_dir: Path):
    metrics = report.get('drive_val') or {}
    if not metrics:
        print('No drive_val metrics found in report. Skipping final metric plot.')
        return None

    metric_names = ['f1', 'sensitivity', 'specificity', 'auc', 'iou']
    values = [metrics.get(name, 0.0) for name in metric_names]

    plt.figure(figsize=(9, 5))
    plt.bar(metric_names, values, color=['#2b83ba', '#abdda4', '#fdae61', '#d7191c', '#2c7fb8'])
    plt.title('Final DRIVE Validation Metrics')
    plt.ylim(0, 1)
    plt.grid(axis='y', alpha=0.3)
    metric_path = out_dir / 'drive_final_metrics.png'
    plt.savefig(metric_path, bbox_inches='tight')
    plt.close()
    return metric_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate plots from retinal segmentation report JSON.')
    parser.add_argument('--report', type=str, default='retinal_segmentation_report.json', help='Path to the JSON report file.')
    parser.add_argument('--out-dir', type=str, default='plots', help='Directory where plots will be saved.')
    args = parser.parse_args()

    report_path = Path(args.report)
    out_dir = Path(args.out_dir)
    report = load_report(report_path)

    print(f'Loaded report: {report_path}')
    saved = plot_history(report.get('history', {}), out_dir)
    metric_plot = plot_final_metrics(report, out_dir)

    if saved:
        print('Saved plot files:')
        for p in saved:
            print(f' - {p}')
    if metric_plot:
        print(f'Saved metrics plot: {metric_plot}')
    if not saved and not metric_plot:
        print('No plots were generated. Comprueba que el archivo JSON contiene un historial y métricas finales.')


if __name__ == '__main__':
    main()
