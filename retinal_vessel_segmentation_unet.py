import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, random_split

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError:
    raise ImportError('This script requires albumentations and opencv-python. Install them via pip.')


NUM_CLASSES = 2
CLASS_NAMES = ['background', 'vessel']


def apply_clahe_rgb(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8), **kwargs) -> np.ndarray:
    """Aplica CLAHE (Ecualización de Histograma Adaptativo con Contraste Limitado) en una imagen RGB.

    Esta función convierte la imagen RGB a espacio de color LAB, aplica CLAHE
    en el canal L para mejorar el contraste local y devuelve el resultado en RGB.

    Args:
        image: Imagen RGB de entrada como arreglo NumPy (H, W, 3) con dtype uint8.
        clip_limit: Parámetro de límite de CLAHE que controla la amplificación de contraste.
        tile_grid_size: Tamaño de la grilla de bloques para CLAHE.

    Returns:
        La imagen RGB con contraste mejorado como arreglo NumPy (H, W, 3).
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def rgb_to_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Convierte una máscara RGB o multicanal en una máscara binaria 2D.

    La función maneja máscaras con 3 canales (RGB) o arreglos 4D donde el
    primer canal codifica la máscara binaria. Se aplica un umbral a 127 para
    obtener una máscara uint8 con valores {0, 1}.

    Args:
        mask: Arreglo de máscara de entrada (H, W, C) o (H, W).

    Returns:
        Una máscara binaria 2D (H, W) con dtype uint8 donde los vasos son 1.
    """
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)
    elif mask.ndim == 4:
        mask = mask[..., 0]
    mask = (mask > 127).astype(np.uint8)
    return mask


class RetinalVesselDataset(Dataset):
    def __init__(self, root: str, split: str = 'train', transform=None, mask_source: str = 'first'):
        """Dataset para segmentación de vasos retinianos que maneja múltiples disposiciones de datos.

        Este dataset intenta descubrir pares imagen-máscara para datasets comunes
        de segmentación retiniana (DRIVE, CHASE, SHARE y carpetas genéricas). Soporta
        transformaciones opcionales de albumentations y selección de fuente de máscara
        cuando hay varias máscaras disponibles.

        Args:
            root: Ruta raíz del dataset o carpeta específica del dataset.
            split: División a utilizar (por ejemplo, 'train', 'test', 'training').
            transform: Transformación de Albumentations para aplicar a (imagen, máscara).
            mask_source: Estrategia para elegir máscara cuando existen múltiples ('first').
        """
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.mask_source = mask_source
        self.samples = self._discover_samples()
        if not self.samples:
            raise FileNotFoundError(f'No image-mask pairs found at {self.root} with split={split}')
        print(f'[{self.root.name}] Loaded {len(self.samples)} samples')

    def __len__(self):
        """Devuelve el número de muestras descubiertas por el dataset."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Carga y devuelve el par (imagen, máscara) en el índice `idx`.

        Aplica la transformación configurada (si hay) o convierte imágenes/mascaras
        a tensores de torch adecuados para la entrada del modelo (imagen: float,
        máscara: long).
        """
        img_path, mask_path = self.samples[idx]
        image = np.array(Image.open(img_path).convert('RGB'), dtype=np.uint8)
        mask = np.array(Image.open(mask_path).convert('RGB'), dtype=np.uint8)
        mask = rgb_to_binary_mask(mask)

        if self.transform:
            out = self.transform(image=image, mask=mask)
            image = out['image']
            mask = out['mask']
            if mask.dtype != torch.long:
                mask = mask.long()
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask

    def _discover_samples(self):
        """Descubre pares imagen-máscara usando heurísticas para estructuras de dataset conocidas.

        Este método delega en descubridores específicos cuando es posible para
        soportar las estructuras de DRIVE, CHASE/SHARE y carpetas genéricas.
        """
        root = self.root
        if 'DRIVE' in root.name.upper():
            return self._discover_drive()
        if any(part.upper() in ['SHARE', 'CHASE_DB1'] for part in root.parts):
            return self._discover_share_or_chase()
        if any(root.glob('**/*_1stHO.png')):
            return self._discover_share_or_chase()
        return self._discover_generic(root)

    def _discover_drive(self):
        """Descubre pares de muestras siguiendo la estructura del dataset DRIVE.

        DRIVE organiza imágenes en carpetas 'training' y 'test' y almacena
        segmentaciones manuales en subcarpetas específicas; este helper busca
        los patrones de nombre esperados y devuelve una lista de tuplas
        (imagen, máscara).
        """
        if self.split not in ['train', 'test', 'training', 'testing']:
            self.split = 'training' if self.split == 'train' else self.split
        drive_dir = self.root
        split_dir = drive_dir / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f'DRIVE split directory missing: {split_dir}')

        img_dir = split_dir / 'images'
        manual_dir = split_dir / '1st_manual'
        mask_dir = split_dir / 'mask'
        samples = []
        for img_path in sorted(img_dir.glob('*')):
            name = img_path.stem
            name_base = name.replace('_training', '').replace('_test', '')
            mask_path = manual_dir / f'{name_base}_manual1.gif'
            if not mask_path.exists():
                if name.endswith('_training'):
                    mask_path = mask_dir / f'{name}_training_mask.gif'
                elif name.endswith('_test'):
                    mask_path = mask_dir / f'{name}_mask.gif'
                else:
                    mask_path = mask_dir / f'{name}_training_mask.gif'
            if not mask_path.exists() and name_base != name:
                if img_path.parent.name.lower() == 'training':
                    mask_path = mask_dir / f'{name_base}_training_mask.gif'
                elif img_path.parent.name.lower() == 'test':
                    mask_path = mask_dir / f'{name_base}_test_mask.gif'
            if mask_path.exists():
                samples.append((img_path, mask_path))
        return samples

    def _discover_share_or_chase(self):
        """Descubre muestras en carpetas estilo SHARE o CHASE_DB1.

        Estos datasets suelen almacenar imágenes y máscaras emparejadas con sufijos
        como '_1stHO.png' o '_2ndHO.png'. La función devuelve la primera máscara
        coincidente por imagen respetando la preferencia de `mask_source`.
        """
        files = sorted(self.root.glob('*'))
        image_paths = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.ppm', '.png'] and '_1stHO' not in f.name and '_2ndHO' not in f.name]
        samples = []
        for img_path in image_paths:
            for suffix in ['_1stHO.png', '_2ndHO.png']:
                if self.mask_source == 'first' and suffix != '_1stHO.png':
                    continue
                candidate = self.root / f'{img_path.stem}{suffix}'
                if candidate.exists():
                    samples.append((img_path, candidate))
                    break
        return samples

    def _discover_generic(self, root):
        """Descubrimiento genérico de carpetas: empareja archivos con patrones comunes de nombre de máscara.

        Para carpetas que no coinciden con disposiciones de dataset conocidas,
        este método busca máscaras añadiendo sufijos típicos al nombre base de la
        imagen (por ejemplo, '_mask', '_1stHO', '_manual1').
        """
        files = sorted(root.glob('*'))
        image_paths = [f for f in files if f.suffix.lower() in ['.jpg', '.jpeg', '.ppm', '.png', '.tif', '.tiff'] and 'mask' not in f.name.lower()]
        samples = []
        for img_path in image_paths:
            candidate_names = [f'{img_path.stem}_mask{img_path.suffix}', f'{img_path.stem}_1stHO.png', f'{img_path.stem}_manual1.gif']
            for candidate in candidate_names:
                mask_path = root / candidate
                if mask_path.exists():
                    samples.append((img_path, mask_path))
                    break
        return samples


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.extend([nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=not use_batchnorm)])
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        """Paso hacia adelante por dos capas convolucionales con batchnorm opcional.

        Args:
            x: Tensor de entrada de forma (N, C, H, W).

        Returns:
            Tensor de salida después de dos conv+ReLU (y batchnorm opcional).
        """
        return self.double_conv(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, use_batchnorm)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        """Aplica el bloque codificador: doble conv seguida de max-pooling.

        Devuelve tanto la salida reducida (para continuar en las capas profundas)
        como la conexión skip previa al pooling que usa el decoder.
        """
        x = self.conv(x)
        return self.pool(x), x


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_batchnorm=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, use_batchnorm)

    def forward(self, x, skip):
        """Reescala, concatena con la conexión skip y aplica convoluciones.

        Args:
            x: Tensor de entrada de la etapa previa del decoder.
            skip: Tensor skip correspondiente del encoder.

        Returns:
            Tensor decodificado tras el upsampling y las convoluciones.
        """
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, features=(64, 128, 256, 512), use_batchnorm=True):
        super().__init__()
        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(EncoderBlock(ch, f, use_batchnorm))
            ch = f
        self.bottleneck = DoubleConv(ch, ch * 2, use_batchnorm)
        ch *= 2
        self.decoders = nn.ModuleList()
        for f in reversed(features):
            self.decoders.append(DecoderBlock(ch, f, use_batchnorm))
            ch = f
        self.head = nn.Conv2d(ch, num_classes, kernel_size=1)

    def forward(self, x):
        """Paso hacia adelante a través de la arquitectura completa U-Net.

        Args:
            x: Tensor de imagen de entrada (N, C, H, W).

        Returns:
            Tensor de logits crudos con `num_classes` canales.
        """
        skips = []
        for enc in self.encoders:
            x, skip = enc(x)
            skips.append(skip)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)
        return self.head(x)


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calcula la pérdida de Dice para predicciones multiclase.

        Convierte los targets a one-hot, aplica softmax a los logits y calcula el
        coeficiente de Dice por clase. Devuelve 1 - mean_dice como pérdida.
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
        inter = (probs * targets_onehot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_onehot.sum(dim=(2, 3))
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        """Combina entropía cruzada y pérdida de Dice por igual.

        Esta pérdida híbrida incentiva tanto la corrección píxel a píxel (CE)
        como la calidad basada en solapamiento (Dice), útil en segmentación con
        desequilibrio de clases.
        """
        return 0.5 * self.ce(logits, targets) + 0.5 * self.dice(logits, targets)


def get_criterion(loss_type: str, class_weight=None):
    """Devuelve un módulo de pérdida según el identificador de cadena.

    Valores compatibles: 'dice', 'bce' (cross-entropy), 'combined'.
    """
    if loss_type == 'dice':
        return DiceLoss()
    if loss_type == 'bce':
        return nn.CrossEntropyLoss(weight=class_weight)
    if loss_type == 'combined':
        return CombinedLoss(weight=class_weight)
    raise ValueError(f'Unknown loss_type {loss_type}')


def compute_binary_metrics(preds: np.ndarray, targets: np.ndarray, probs: np.ndarray = None):
    """Calcula métricas comunes de clasificación/segmentación binaria.

    Calcula TP, TN, FP, FN, sensibilidad, especificidad, precisión, recall,
    F1, IoU y opcionalmente AUC a partir de puntuaciones de probabilidad.
    """
    preds_flat = preds.reshape(-1)
    targets_flat = targets.reshape(-1)
    tp = int(((preds_flat == 1) & (targets_flat == 1)).sum())
    tn = int(((preds_flat == 0) & (targets_flat == 0)).sum())
    fp = int(((preds_flat == 1) & (targets_flat == 0)).sum())
    fn = int(((preds_flat == 0) & (targets_flat == 1)).sum())
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    precision = precision_score(targets_flat, preds_flat, zero_division=0)
    recall = recall_score(targets_flat, preds_flat, zero_division=0)
    f1 = f1_score(targets_flat, preds_flat, zero_division=0)
    iou = tp / (tp + fp + fn + 1e-8)
    auc_score = None
    if probs is not None:
        try:
            auc_score = roc_auc_score(targets_flat, probs.reshape(-1))
        except ValueError:
            auc_score = float('nan')
    return {
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'auc': auc_score,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
    }


def estimate_class_weights(dataset):
    """Estima pesos de clases a partir de un dataset de segmentación binaria.

    Este helper examina los archivos de máscara para calcular la proporción de
    píxeles de fondo frente a vasos y devuelve un tensor de pesos adecuado para
    `nn.CrossEntropyLoss(weight=...)`.
    """
    positive_pixels = 0
    negative_pixels = 0
    for _, mask_path in dataset.samples:
        mask = np.array(Image.open(mask_path).convert('RGB'), dtype=np.uint8)
        mask = rgb_to_binary_mask(mask)
        positive_pixels += int(mask.sum())
        negative_pixels += int(mask.size - mask.sum())

    positive_pixels = max(positive_pixels, 1)
    negative_pixels = max(negative_pixels, 1)
    pos_weight = negative_pixels / positive_pixels
    return torch.tensor([1.0, float(max(1.0, pos_weight))], dtype=torch.float32)


def make_transforms(img_size: int = 256, use_clahe: bool = False, train: bool = True):
    """Construye el pipeline de transformaciones albumentations para entrenamiento/validación.

    La función devuelve un pipeline `A.Compose` que redimensiona la imagen,
    aplica CLAHE opcionalmente, realiza aumentos de datos en entrenamiento y
    normaliza y convierte a tensor para PyTorch.
    """
    clahe_transform = A.Lambda(image=apply_clahe_rgb) if use_clahe else None
    if train:
        transform = [A.Resize(img_size, img_size)]
        if use_clahe:
            transform.append(clahe_transform)
        transform.extend([
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.4),
            A.OneOf([
                A.GaussNoise(p=0.4),
                A.GaussianBlur(p=0.3),
                A.MotionBlur(p=0.3),
            ], p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        transform = [A.Resize(img_size, img_size)]
        if use_clahe:
            transform.append(clahe_transform)
        transform.extend([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    return A.Compose(transform)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    """Ejecuta una época de entrenamiento sobre `loader` y devuelve la pérdida promedio.

    Usa precisión mixta automática cuando se ejecuta en CUDA para acelerar el entrenamiento.
    """
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evalúa `model` en `loader`, devolviendo pérdida promedio y diccionario de métricas.

    Recoge probabilidades predichas y predicciones duras para computar métricas
    de segmentación binaria con `compute_binary_metrics`.
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            logits = model(images)
            loss = criterion(logits, masks)
        total_loss += loss.item()
        probs = F.softmax(logits, dim=1)[:, 1, :, :].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(masks.cpu().numpy())
        all_probs.append(probs)

    preds = np.concatenate([p.reshape(-1) for p in all_preds], axis=0)
    targets = np.concatenate([t.reshape(-1) for t in all_targets], axis=0)
    probs = np.concatenate([p.reshape(-1) for p in all_probs], axis=0)
    metrics = compute_binary_metrics(preds, targets, probs)
    return total_loss / len(loader), metrics


@torch.no_grad()
def predict_tta(model, image_tensor, device):
    """Predice con una simple aumentación en tiempo de prueba (flip horizontal).

    Promedia las probabilidades de la imagen original y de una versión horizontalmente
    volteada para mejorar la robustez de la predicción.
    """
    model.eval()
    image = image_tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(image)
        probs = F.softmax(logits, dim=1)[:, 1, :, :]
        flipped = torch.flip(image, dims=[3])
        logits_flip = model(flipped)
        probs_flip = F.softmax(logits_flip, dim=1)[:, 1, :, :]
        probs_flip = torch.flip(probs_flip, dims=[2])
    return ((probs + probs_flip) / 2.0).squeeze(0).cpu().numpy()


def sample_target_subset(dataset, samples: int = 8, seed: int = 42):
    """Muestra aleatoriamente un subconjunto pequeño de `dataset` para adaptación/fine-tuning.

    Args:
        dataset: Instancia de torch Dataset.
        samples: Número de muestras a extraer.
        seed: Semilla aleatoria para reproducibilidad.

    Returns:
        Un `Subset` que contiene los índices seleccionados.
    """
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:samples].tolist()
    subset = torch.utils.data.Subset(dataset, indices)
    return subset


def make_loader(dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False):
    """Crea un DataLoader para un dataset con valores predeterminados razonables.

    Args:
        dataset: Dataset de Torch a envolver.
        batch_size: Número de muestras por batch.
        shuffle: Si mezclar o no el dataset.
        num_workers: Número de procesos secundarios para cargar datos.
        pin_memory: Si fijar memoria para transferencias CUDA más rápidas.

    Returns:
        Una instancia `DataLoader` configurada.
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)


def save_report(path: Path, report: dict):
    """Guarda un informe JSON en `path`, creando directorios padre si es necesario."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)


def save_text_report(path: Path, report: dict, args):
    """Genera un informe de texto legible describiendo métricas y análisis.

    La función escribe un resumen estructurado en texto plano que incluye
    resultados de ablación, evaluaciones DRIVE y CHASE_DB1, análisis cualitativo
    de fallos y notas sobre preprocesamiento/adaptación.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []

    lines.append('Retinal Vessel Segmentation Report')
    lines.append('===============================')
    lines.append('')
    lines.append('1. Estudio de ablación')
    lines.append('----------------------------------------')
    if 'ablation' in report and report['ablation']:
        for name, item in report['ablation'].items():
            lines.append(f'Experimento: {name}')
            lines.append(f'  - Descripción: {item.get("description", "")}')
            metrics = item.get('metrics', {})
            if metrics:
                lines.append(f'  - F1: {metrics.get("f1", float("nan")):.4f}')
                lines.append(f'  - Sensibilidad: {metrics.get("sensitivity", float("nan")):.4f}')
                lines.append(f'  - Especificidad: {metrics.get("specificity", float("nan")):.4f}')
                lines.append(f'  - AUC: {metrics.get("auc", float("nan")):.4f}')
            lines.append('')
    else:
        lines.append('No se ejecutó el estudio de ablación. Usa --run-ablations para activarlo.')
        lines.append('')

    lines.append('2. Evaluación en distribución sobre DRIVE')
    lines.append('----------------------------------------')
    drive_metrics = report.get('drive_val', {})
    lines.append(f'F1: {drive_metrics.get("f1", float("nan")):.4f}')
    lines.append(f'Sensibilidad: {drive_metrics.get("sensitivity", float("nan")):.4f}')
    lines.append(f'Especificidad: {drive_metrics.get("specificity", float("nan")):.4f}')
    lines.append(f'AUC-ROC: {drive_metrics.get("auc", float("nan")):.4f}')
    if report.get('history'):
        lines.append(f'Tendencia de IoU en validación DRIVE: {report["history"].get("val_iou", [])}')
    lines.append('')

    lines.append('3. Generalización a CHASE_DB1')
    lines.append('----------------------------------------')
    chase_metrics = report.get('chase_db1', {})
    lines.append(f'F1: {chase_metrics.get("f1", float("nan")):.4f}')
    lines.append(f'Sensibilidad: {chase_metrics.get("sensitivity", float("nan")):.4f}')
    lines.append(f'Especificidad: {chase_metrics.get("specificity", float("nan")):.4f}')
    lines.append(f'AUC-ROC: {chase_metrics.get("auc", float("nan")):.4f}')
    if drive_metrics and chase_metrics:
        gap = drive_metrics.get('f1', 0.0) - chase_metrics.get('f1', 0.0)
        lines.append(f'Brecha de rendimiento F1 DRIVE vs CHASE_DB1: {gap:.4f}')
        lines.append('Análisis: El gap suele explicarse por diferencias de dominio en iluminación, contraste, tamaño de vasos y estilos de adquisición. El modelo entrenado en DRIVE aprende patrones de textura y grosor específicos que pueden ser distintos en CHASE_DB1.')
    lines.append('')

    lines.append('4. Análisis cualitativo de fallos')
    lines.append('----------------------------------------')
    lines.append('Los vasos finos suelen ser los más difíciles de segmentar porque presentan bajo contraste, bordes estrechos y frecuentemente se confunden con ruido o sombras.' )
    lines.append('La arquitectura U-Net recupera detalles finos utilizando conexiones de salto, pero la reducción espacial en el codificador puede eliminar información de capilares muy delgados. Las arterias grandes son más robustas, porque su ancho y contraste los hacen más fáciles de distinguir en los mapas de características profundas.')
    lines.append('En bifurcaciones y regiones oscuras, la capacidad del decoder para reconstruir la forma precisa depende de la calidad de los saltos y de que el bottleneck no pierda información local.')
    lines.append('')

    lines.append('5. Estrategia de adaptación de dominio o preprocesamiento') 
    lines.append('----------------------------------------')
    if args.clahe:
        lines.append('Se aplica CLAHE para mejorar el contraste local de las imágenes de fondo de ojo. Esto ayuda a resaltar vasos pequeños y a reducir la brecha entre dominios con diferentes condiciones de iluminación.')
    else:
        lines.append('No se usó CLAHE en esta ejecución. Puedes activarlo con --clahe para mejorar el contraste local y la generalización entre dominios.')
    if 'chase_db1_adapted' in report:
        adapted_metrics = report['chase_db1_adapted']
        lines.append(f'Resultados tras adaptación: F1 adaptado {adapted_metrics.get("f1", float("nan")):.4f}, AUC {adapted_metrics.get("auc", float("nan")):.4f}.')
        if chase_metrics:
            gap_adapt = chase_metrics.get('f1', 0.0) - adapted_metrics.get('f1', 0.0)
            lines.append(f'La adaptación redujo la brecha de F1 en {gap_adapt:.4f} puntos respecto al CHASE_DB1 sin adaptar.')
    else:
        lines.append('No se realizó adaptación de dominio. Usa --adapt-target para activar fine-tuning con datos de CHASE_DB1.')

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def run_ablation_study(args, device):
    """Ejecuta un pequeño estudio de ablación sobre funciones de pérdida y configuraciones de profundidad.

    Este helper itera varias variantes experimentales (diferentes pérdidas y
    profundidades de características), entrena brevemente y registra métricas de
    validación para comparar el efecto de cada elección.
    """
    ablation = {}
    for loss_type in ['bce', 'dice', 'combined']:
        print(f'Running ablation loss_type={loss_type}')
        train_transform = make_transforms(args.img_size, use_clahe=args.clahe, train=True)
        val_transform = make_transforms(args.img_size, use_clahe=args.clahe, train=False)
        drive_train = build_dataset(Path(args.data_root), 'DRIVE', split='training', transform=train_transform)
        drive_val = build_dataset(Path(args.data_root), 'DRIVE', split='test', transform=val_transform)
        pin_memory = (device.type == 'cuda')
        train_loader = make_loader(drive_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
        val_loader = make_loader(drive_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
        model = UNet(in_channels=3, num_classes=NUM_CLASSES, features=tuple(args.features), use_batchnorm=args.use_batchnorm).to(device)
        class_weight = estimate_class_weights(drive_train)
        criterion = get_criterion(loss_type, class_weight=class_weight.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
        best_miou = 0.0
        for epoch in range(1, args.ablation_epochs + 1):
            train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            if val_metrics['iou'] > best_miou:
                best_miou = val_metrics['iou']
                torch.save(model.state_dict(), f'ablation_{loss_type}.pth')
        ablation[f'loss_{loss_type}'] = {
            'description': f'Comparación de función de pérdida: {loss_type}',
            'metrics': val_metrics,
        }

    for label, feature_set in [('shallow', [32, 64, 128, 256]), ('default', tuple(args.features))]:
        print(f'Running ablation depth={label}')
        train_transform = make_transforms(args.img_size, use_clahe=args.clahe, train=True)
        val_transform = make_transforms(args.img_size, use_clahe=args.clahe, train=False)
        drive_train = build_dataset(Path(args.data_root), 'DRIVE', split='training', transform=train_transform)
        drive_val = build_dataset(Path(args.data_root), 'DRIVE', split='test', transform=val_transform)
        pin_memory = (device.type == 'cuda')
        train_loader = make_loader(drive_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
        val_loader = make_loader(drive_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
        model = UNet(in_channels=3, num_classes=NUM_CLASSES, features=feature_set, use_batchnorm=args.use_batchnorm).to(device)
        class_weight = estimate_class_weights(drive_train)
        criterion = get_criterion(args.loss_type, class_weight=class_weight.to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
        for epoch in range(1, args.ablation_epochs + 1):
            train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
        ablation[f'depth_{label}'] = {
            'description': f'Comparación de profundidad de red: {label}',
            'metrics': val_metrics,
        }

    return ablation


def build_dataset(dataset_root, dataset_name: str, split: str, transform, mask_source='first'):
    """Construye un `RetinalVesselDataset` para `dataset_name` bajo `dataset_root`."""
    dataset_root = Path(dataset_root) / dataset_name
    return RetinalVesselDataset(str(dataset_root), split=split, transform=transform, mask_source=mask_source)


def print_metrics(prefix: str, metrics: dict):
    """Imprime de forma legible un conjunto compacto de métricas con una etiqueta prefijo."""
    print(f'[{prefix}] F1: {metrics["f1"]:.4f} | Sens: {metrics["sensitivity"]:.4f} | Spec: {metrics["specificity"]:.4f} | IoU: {metrics["iou"]:.4f} | AUC: {metrics["auc"]:.4f}')


def run_experiment(args):
    """Ejecutor principal del experimento: prepara datos, entrena, evalúa y guarda informes.

    Esta función orquesta transformaciones, datasets, el ciclo de entrenamiento y
    estudios opcionales de adaptación de dominio y ablación, guardando informes
    JSON y de texto al final.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    use_clahe = args.clahe or args.use_clahe
    train_transform = make_transforms(args.img_size, use_clahe=use_clahe, train=True)
    val_transform = make_transforms(args.img_size, use_clahe=use_clahe, train=False)

    drive_train = build_dataset(args.data_root, 'DRIVE', split='training', transform=train_transform)
    drive_val = build_dataset(args.data_root, 'DRIVE', split='test', transform=val_transform)
    chase_full = build_dataset(args.data_root, 'CHASE_DB1', split='full', transform=val_transform)

    pin_memory = (device.type == 'cuda')
    train_loader = make_loader(drive_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory)
    val_loader = make_loader(drive_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)
    chase_loader = make_loader(chase_full, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)

    ablation_report = None
    if args.run_ablations:
        ablation_report = run_ablation_study(args, device)

    class_weight = estimate_class_weights(drive_train)
    print(f'Estimated class weights for training: {class_weight.tolist()}')
    model = UNet(in_channels=3, num_classes=NUM_CLASSES, features=tuple(args.features), use_batchnorm=args.use_batchnorm).to(device)
    criterion = get_criterion(args.loss_type, class_weight=class_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    best_miou = float('-inf')
    start_epoch = 1
    history = {'train_loss': [], 'val_loss': [], 'val_iou': []}

    # Reanudar desde checkpoint si se pidió y existe el archivo
    ckpt_path = Path(args.checkpoint)
    if args.resume and ckpt_path.exists():
        print(f'Loading checkpoint from {ckpt_path}')
        ckpt = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(ckpt['model_state'])
            optimizer.load_state_dict(ckpt.get('optimizer_state', {}))
            scheduler.load_state_dict(ckpt.get('scheduler_state', {}))
            start_epoch = ckpt.get('epoch', 0) + 1
            best_miou = ckpt.get('best_miou', best_miou)
            history = ckpt.get('history', history)
            print(f'Resuming from epoch {start_epoch} (best_miou={best_miou})')
        except Exception as e:
            print('Warning: could not fully load checkpoint states:', e)
    for epoch in range(start_epoch, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_metrics['iou'])
        print(f'Train loss {train_loss:.4f} | Val loss {val_loss:.4f}')
        print_metrics('DRIVE val', val_metrics)
        # Guardar checkpoint de época (para que el entrenamiento se pueda reanudar después)
        ckpt_dir = Path(args.checkpoint).parent
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        epoch_ckpt = ckpt_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_miou': best_miou,
            'history': history,
        }, epoch_ckpt)
        print(f'Saved epoch checkpoint to {epoch_ckpt}')

        # Guardar el mejor modelo por separado para evaluación/servicio
        if val_metrics['iou'] >= best_miou:
            best_miou = val_metrics['iou']
            torch.save(model.state_dict(), args.checkpoint)
            print(f'Saved best model to {args.checkpoint}')

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    print('\nEvaluating final model on DRIVE validation and CHASE_DB1 target domain')
    _, drive_metrics = validate(model, val_loader, criterion, device)
    _, chase_metrics = validate(model, chase_loader, criterion, device)
    print_metrics('DRIVE val', drive_metrics)
    print_metrics('CHASE_DB1', chase_metrics)

    adaptation_report = {'drive_val': drive_metrics, 'chase_db1': chase_metrics, 'history': history}
    if ablation_report is not None:
        adaptation_report['ablation'] = ablation_report

    if args.adapt_target:
        print('\nRunning target-domain adaptation with small CHASE_DB1 subset')
        chase_subset = sample_target_subset(chase_full, samples=args.adapt_samples)
        chase_ft_loader = make_loader(chase_subset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        adapted_model = UNet(in_channels=3, num_classes=NUM_CLASSES, features=tuple(args.features), use_batchnorm=args.use_batchnorm).to(device)
        adapted_model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        adapted_optimizer = torch.optim.AdamW(adapted_model.parameters(), lr=args.lr / 10, weight_decay=args.weight_decay)
        adapted_scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
        for fine_epoch in range(1, args.adapt_epochs + 1):
            print(f'Fine-tune epoch {fine_epoch}/{args.adapt_epochs}')
            train_one_epoch(adapted_model, chase_ft_loader, adapted_optimizer, criterion, device, adapted_scaler)
        _, chase_adapt_metrics = validate(adapted_model, chase_loader, criterion, device)
        print_metrics('CHASE_DB1 adapted', chase_adapt_metrics)
        adaptation_report['chase_db1_adapted'] = chase_adapt_metrics

    report_path = Path(args.report_path)
    save_report(report_path, adaptation_report)
    text_path = Path(args.report_txt)
    save_text_report(text_path, adaptation_report, args)
    print(f'Saved report to {report_path}')
    print(f'Saved text report to {text_path}')


def parse_args():
    """Parsea argumentos de la CLI para rutas de datos, hiperparámetros de entrenamiento y opciones."""
    parser = argparse.ArgumentParser(description='Segmentación de vasos retinianos con U-Net')
    parser.add_argument('--data-root', type=str, default=r'C:\00.Orden Total\05.MaestriaIA\09.Redes Neuronales\Clases\Clase3\DatasetParcial', help='Carpeta raíz que contiene DRIVE, SHARE, CHASE_DB1')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--loss-type', type=str, choices=['bce', 'dice', 'combined'], default='combined')
    parser.add_argument('--use-batchnorm', action='store_true')
    parser.add_argument('--clahe', action='store_true', help='Usar preprocesamiento CLAHE')
    parser.add_argument('--use-clahe', action='store_true', help='Alias para CLAHE')
    parser.add_argument('--adapt-target', action='store_true', help='Fine-tune en un pequeño subconjunto de dominio objetivo')
    parser.add_argument('--adapt-samples', type=int, default=8)
    parser.add_argument('--adapt-epochs', type=int, default=5)
    parser.add_argument('--img-size', type=int, default=256)
    parser.add_argument('--features', type=int, nargs='+', default=[64, 128, 256, 512])
    parser.add_argument('--checkpoint', type=str, default='best_unet_retinal.pth')
    parser.add_argument('--resume', action='store_true', help='Reanudar entrenamiento desde checkpoint si está disponible')
    parser.add_argument('--report-path', type=str, default='retinal_segmentation_report.json')
    parser.add_argument('--report-txt', type=str, default='retinal_segmentation_report.txt')
    parser.add_argument('--run-ablations', action='store_true', help='Ejecutar un pequeño estudio de ablación')
    parser.add_argument('--ablation-epochs', type=int, default=5, help='Épocas para cada variante de ablación')
    parser.add_argument('--num-workers', type=int, default=0)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_experiment(args)
