# Examen Parcial - Redes Neuronales

Entrenamiento y evaluación de segmentación de vasos retinianos con U-Net.

Requisitos de entorno

- Python 3.10+ (se recomienda usar un virtualenv)
- Instalar dependencias:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Comando único para ejecutar el pipeline de extremo a extremo

```bash
# Muestra el comando por defecto
python run_training.py

# Ejecuta el entrenamiento con los hiperparámetros definidos en run_training.py
python run_training.py run
```

Notas:
- El bloque de hiperparámetros editables se encuentra en `run_training.py` bajo la variable `HYPERPARAMS`.
- Los checkpoints por época se guardan en la carpeta donde se guarda `--checkpoint` (ej. `ExamenParcialRedesNeuronales/checkpoint_epoch_1.pth`).
- Para reanudar el entrenamiento desde el checkpoint guardado usar `--resume` cuando se invoque directamente el script principal. El runner `run_training.py` ya apunta al `checkpoint` configurado.

Ejemplo de reanudar manualmente:

```bash
# reanudar usando el script principal
.\.venv\Scripts\python.exe ExamenParcialRedesNeuronales\retinal_vessel_segmentation_unet.py --resume --checkpoint ExamenParcialRedesNeuronales\best_unet_retinal.pth
```

Resultados

- Los reportes JSON y TXT se guardan en las rutas configuradas (`report-path` y `report-txt`).
- `run_training.py` genera el comando que se ejecutó para reproducibilidad.

Resultados finales del último entrenamiento:

- DRIVE validation: F1 `0.0373`, Sensibilidad `0.0190`, Especificidad `1.0000`, IoU `0.0190`, AUC `0.9942`
- CHASE_DB1: F1 `0.1152`, Sensibilidad `0.0619`, Especificidad `0.9990`, IoU `0.0611`, AUC `0.8517`

Gráficos generados:

- `plots/loss_curves.png`
- `plots/val_iou.png`
- `plots/drive_final_metrics.png`

Generación de gráficas

- Una vez terminado el entrenamiento, genera las curvas y métricas con:

```bash
python generate_plots.py
```

- El script guardará los gráficos en la carpeta `plots/`.
