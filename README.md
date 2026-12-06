# HSE MLOps Project

Учебный проект по дисциплине ML/DLOps.
НИУ ВШЭ, 2026.

## Цель проекта

- Загрузка данных из S3.
- Обучение модели машинного обучения.
- Создание воспроизводимого sklearn Pipeline.
- Контейнеризация с помощью Docker.
- Разработка API для предсказаний.

## Настройка окружения

- Python 3.11
- Anaconda
- JupyterLab

Создание и активация виртуального окружения:

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
```

Установка зависимостей:

```bash
python -m pip install pandas boto3 jupyterlab ipykernel
```

Регистрация ядра:

```bash
python -m ipykernel install --user --name mlops26
```

Запуск JupyterLab:

```bash
jupyter lab
```

## Источник данных

Датасет: Inside Airbnb London.

Данные хранятся в Yandex Cloud Object Storage.

- Bucket: `mlops26-course-bucket`
- Key: `prepared/train.csv`
- Endpoint: `https://storage.yandexcloud.net`
- Region: `ru-central1`

Для подключения необходим локальный файл `secretkeys.py`
с переменными `KEY_ID` и `ACCESS_KEY`.
Ключи предоставляются преподавателем и не публикуются в Git.

## Загрузка данных

Откройте `01_read_data.ipynb` в JupyterLab,
выберите ядро `mlops26` и последовательно выполните ячейки.

В ноутбуке реализованы:

- Чтение CSV из S3 через boto3.
- Резервное чтение локального CSV.
- Обработка ошибок доступа и отсутствия файлов.

Локальная копия данных сохраняется в `data/train.csv`
и не публикуется в Git.

