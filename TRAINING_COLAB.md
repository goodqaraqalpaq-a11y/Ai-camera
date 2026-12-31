# Обучение YOLO11n на спрятавшихся людях (Google Colab)

Этот гид позволит бесплатно дообучить модель **YOLO11n** на ваших фото (включая частично перекрытых людей, темноту и «пустые» кадры без людей) и вставить её в приложение без изменения кода.

## Шаг 1. Подготовьте датасет в Roboflow

1. Зайдите на [roboflow.com](https://roboflow.com) → создайте новый проект (**Object Detection**, класс: `person`).
2. Загрузите ваши ~100–1000 фото:
   - **75%** — частично скрытые люди (голова из-за угла, рука, ноги, силуэт в тени, далеко).
   - **15–20%** — «пустые» фото без людей (куртки на стульях, тени, манекены, подушки) — оставьте их **без рамок** (`Null`).
   - **10%** — обычные фото людей.
3. Обводите рамкой только **видимую часть человека**.
4. В разделе **Generate** добавьте аугментации: `Mosaic`, `Brightness (-25% / +25%)`, `Blur`, `Cutout`, `Horizontal Flip`.
5. Экспортируйте датасет в формате **YOLO11** (ZIP или код загрузки Roboflow).

## Шаг 2. Запустите обучение в Google Colab

Откройте [colab.research.google.com](https://colab.research.google.com), выберите **Среда выполнения → Сменить среду выполнения → T4 GPU** и выполните ячейки:

```python
# 1. Установка Ultralytics
!pip install -q ultralytics

# 2. Распаковка вашего датасета (если загрузили ZIP в Colab)
!unzip -q dataset.zip -d /content/dataset
```

```python
# 3. Дообучение YOLO11n с аугментациями для скрытых людей и темноты
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="/content/dataset/data.yaml",
    epochs=60,
    imgsz=640,
    batch=16,
    patience=15,
    mosaic=1.0,
    mixup=0.15,
    copy_paste=0.2,
    erasing=0.3,
    hsv_v=0.4,   # разная яркость / тени
    degrees=10.0,
    scale=0.5,
)
```

```python
# 4. Экспорт лучшей модели в .tflite (LiteRT)
best = YOLO("runs/detect/train/weights/best.pt")
best.export(format="litert", imgsz=640)
```

> Если ваша версия Colab выдаст ошибку на `format="litert"`, используйте `best.export(format="tflite", imgsz=640)`.

## Шаг 3. Подставьте модель в GitHub-репозиторий

1. Скачайте полученный `.tflite` файл из папки `runs/detect/train/weights/`.
2. Переименуйте его в **`model.tflite`**.
3. Положите его в репозиторий по пути: **`app/src/main/assets/model.tflite`**.
4. Сделайте `git push` — GitHub Actions увидит ваш файл, **не будет** перезаписывать его базовой моделью, и соберёт APK уже с вашим обученным ИИ!
