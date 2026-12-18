# Análisis facial de sentimientos con Keras

Práctica de **Computación Emergente** (UJAP · Ing. en Computación · Prof. María García).

Modelo que reconoce 7 emociones en la cara (enojo, asco, miedo, felicidad, neutral, tristeza y sorpresa) usando una CNN entrenada desde cero en Keras sobre el dataset FER-2013. Al final del notebook hay una demo en vivo con la cámara web que detecta la cara y muestra la emoción en tiempo real.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FranJMD0508/analisis-facial-sentimientos/blob/main/analisis_facial_sentimientos.ipynb)

## Relación con la práctica de perros vs. gatos

Partimos del mismo ejemplo de Keras que usamos en [perros vs. gatos](https://github.com/FranJMD0508/keras-cnn) y lo adaptamos:

| | Perros vs. gatos | Emociones |
|---|---|---|
| Imágenes | 180×180 RGB | 48×48 escala de grises |
| Clases | 2 | 7 |
| Salida | 1 neurona + sigmoide | 7 neuronas + softmax |
| Pérdida | `BinaryCrossentropy` | `SparseCategoricalCrossentropy` |
| Arquitectura | Xception reducida | CNN tipo VGG (4 bloques, 64 a 512 filtros) |

## Contenido

| Archivo | Descripción |
|---|---|
| `analisis_facial_sentimientos.ipynb` | Notebook para Google Colab (GPU T4): entrenamiento, evaluación y demo con cámara |
| `.gitignore` | Excluye el dataset y los modelos `.keras` |

## Flujo del notebook

1. Descarga de FER-2013 desde Kaggle con `kagglehub` (no pide cuenta).
2. `image_dataset_from_directory` con imágenes de 48×48 en escala de grises y 20 % para validación.
3. Data augmentation: volteo horizontal, rotación y zoom aleatorios.
4. Pesos por clase para compensar el desbalance (asco tiene muy pocas fotos).
5. CNN: bloques `Conv2D` + `BatchNormalization` + ReLU + `MaxPooling2D` + `Dropout`, luego `Dense(256)` y salida softmax de 7 clases.
6. Entrenamiento con Adam (1e-3), `ReduceLROnPlateau` y `EarlyStopping`.
7. Evaluación en el conjunto de prueba con reporte por clase y matriz de confusión.
8. Demo en vivo: OpenCV (YuNet) detecta la cara en la cámara web, se recorta a 48×48 y el modelo predice la emoción.

## Cómo ejecutarlo

1. Abrir con el botón de Colab.
2. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.
3. **Entorno de ejecución → Ejecutar todo**. El entrenamiento tarda unos 10 minutos.
4. Cuando llegue a la sección 12, permitir el acceso a la cámara y hacer muecas frente a ella. Para detener la demo se hace clic sobre el video.

## Video de demostración

[![Video de demostración](https://img.youtube.com/vi/Ko_HFNf_rBk/hqdefault.jpg)](https://youtu.be/Ko_HFNf_rBk)

Prueba en vivo del modelo con la cámara web haciendo distintas expresiones: https://youtu.be/Ko_HFNf_rBk

## Créditos

- Ejemplo base: [Image classification from scratch](https://keras.io/examples/vision/image_classification_from_scratch/) de François Chollet ([keras-team/keras-io](https://github.com/keras-team/keras-io), licencia Apache 2.0).
- Dataset: [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013), de *Challenges in Representation Learning: Facial Expression Recognition Challenge* (ICML 2013).
- Detector de caras: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) de OpenCV Zoo.
