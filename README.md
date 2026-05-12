# Clasificación de Memecoins con Redes Neuronales Convolucionales

Proyecto de la asignatura de Deep Learning. Predicción de si una memecoin recién lanzada en pump.fun se "graduará" a Raydium, usando CNNs sobre imágenes generadas a partir de los primeros 180 segundos de datos de mercado.

## Estructura

- `generar_imagenes.py` — script que transforma las series temporales de la BD (TimescaleDB) en las 11.520 imágenes 224×224 que alimentan los modelos.
- `01_EDA.ipynb` — análisis exploratorio del dataset.
- `02_CNN_scratch.ipynb` — 7 arquitecturas entrenadas desde cero (CNNs, RCNN, BiRCNN, RCNN+Attention).
- `03_transfer_learning.ipynb` — 10 configuraciones con redes preentrenadas (ResNet18, EfficientNet, ConvNeXt, ViT, DINOv2).
- `04_conclusiones_finales.ipynb` — comparativa global y simulación bajo el desbalance real de producción (0.67%).

## Autores

- Álvaro Pérez
- Carlos García
- Carlos García-Lago
