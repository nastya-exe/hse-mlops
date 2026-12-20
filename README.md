# HSE MLOps Project

Учебный проект по дисциплине ML/DLOps.
НИУ ВШЭ, 2026.

## Цель проекта

Предсказание стоимости аренды жилья в Лондоне
на основе данных Inside Airbnb.

В рамках проекта реализованы:

- Загрузка данных из S3.
- Предобработка данных и обучение модели регрессии.
- Создание воспроизводимого sklearn Pipeline.
- Сохранение и загрузка обученной модели.
- Автоматическое обучение модели в Docker.

## Источник данных

Датасет: Inside Airbnb London.

Данные хранятся в Yandex Cloud Object Storage.

- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`
- Endpoint: `https://storage.yandexcloud.net`
- Region: `ru-central1`

Датасет содержит 20 151 строку и 13 столбцов.
Целевая переменная — `price`.

Разделение выборок выполнено по времени:

| Выборка | Дата | Количество строк |
|---|---|---:|
| Train | 2026-03-21 | 5997 |
| Validation | 2026-06-19 | 7193 |
| Test | 2026-09-17 | 6961 |

Модель обучается на мартовской выборке и оценивается
на сентябрьской. Июньская выборка зарезервирована
для дальнейшей валидации.

## Структура репозитория

```text
hse-mlops/
├── 01_read_data.ipynb
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── train.py
├── requirements.txt
├── Dockerfile.train
├── compose.yaml
├── .dockerignore
├── .gitignore
└── README.md
```

- `01_read_data.ipynb` — семинарский ноутбук
  по загрузке данных из S3 и локального CSV.
- `01_training.ipynb` — анализ данных,
  предобработка, обучение и оценка модели.
- `02_pipeline.ipynb` — объединение предобработки
  и модели в Pipeline, сохранение и загрузка модели.
- `train.py` — автоматическое обучение модели.
- `requirements.txt` — зависимости проекта.
- `Dockerfile.train` — образ для обучения модели.
- `compose.yaml` — конфигурация Docker Compose.
- `.dockerignore` — исключение файлов из контекста
  сборки Docker.
- `.gitignore` — исключение локальных данных,
  секретных ключей и артефактов из Git.

## Настройка окружения

Для локального запуска используется Python 3.11.

Создание окружения:

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
```

Установка зависимостей:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab ipykernel matplotlib seaborn
```

Регистрация ядра:

```bash
python -m ipykernel install --user --name mlops26
```

Запуск JupyterLab:

```bash
jupyter lab
```

## Настройка доступа к S3

Создайте файл `.env` в корне проекта:

```env
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
```

Ключи доступа предоставляются преподавателем.

Файл `.env` не публикуется в Git и не включается
в Docker-образ.

Семинарский ноутбук `01_read_data.ipynb` использует
отдельный локальный файл `secretkeys.py`
и исходную учебную выборку `prepared/train.csv`.

## Обучение модели

В качестве модели используется RandomForestRegressor.

Предобработка данных:

- Заполнение пропусков числовых признаков
  с помощью SimpleImputer (median).
- Кодирование категориальных признаков
  с помощью OneHotEncoder.
- Объединение преобразований через ColumnTransformer.

Предобработка и модель объединены в sklearn Pipeline.

Все преобразования обучаются только
на тренировочной выборке.

Обученный Pipeline сохраняется через pickle
в файл `artifacts/model.pkl`.

Сохранённая модель может использоваться
для предсказаний без повторного обучения.

## Результаты обучения

Метрики на тестовой выборке:

| Метрика | Random Forest | DummyRegressor |
|---|---:|---:|
| MAE | 80.22 | 157.92 |
| RMSE | 313.85 | 476.14 |
| R² | 0.5654 | -0.0003 |

Random Forest превосходит базовую модель
по всем трём метрикам.

## Локальный запуск обучения

```bash
python train.py
```

Скрипт автоматически загружает данные из S3,
выполняет предобработку, обучает модель,
рассчитывает метрики и сохраняет Pipeline.

## Запуск обучения через Docker

Для запуска необходимы Docker и Docker Compose.

Из корневой директории проекта выполните:

```bash
docker compose up --build train
```

Контейнер автоматически:

1. Загружает данные из S3.
2. Разделяет данные по времени.
3. Выполняет предобработку.
4. Обучает модель.
5. Рассчитывает метрики.
6. Сохраняет model.pkl в Docker volume.
7. Завершает работу с кодом 0.

Проверка состояния контейнера:

```bash
docker compose ps -a
```

Проверка наличия сохранённой модели:

```bash
docker compose run --rm --no-deps train ls -lh /app/artifacts
```

Модель хранится в именованном Docker volume
`model_artifacts` и доступна после завершения
работы контейнера.

Параметры подключения к S3 передаются
через переменные окружения при запуске контейнера.

## MLflow

В ноутбуке `03_mlflow.ipynb` проведено два эксперимента
с RandomForestRegressor с разными гиперпараметрами.

Для каждого запуска сохраняются параметры, метрики
и обученный Pipeline.

Установка дополнительных зависимостей:

```bash
python -m pip install -r requirements-dev.txt
```

Для запуска экспериментов необходимо выполнить все
ячейки `03_mlflow.ipynb` в JupyterLab.

Результаты сохраняются локально в SQLite (`mlflow.db`).

| max_depth | Validation MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| None | 79.50 | 80.22 | 313.85 | 0.5654 |
| 12 | 87.34 | 86.11 | 316.73 | 0.5574 |

Модель без ограничения глубины показала лучший
результат на валидационной выборке.