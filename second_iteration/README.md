# Вторая итерация · k-NN для слухового внимания

Оба набора относятся к категории **Auditory attention**. В обоих экспериментах модель по окну ЭЭГ определяет, слушал ли испытуемый источник слева или справа.

| Датасет на ModelScope | Задача EEG-Arena | Метки класса |
| --- | --- | --- |
| DTU-AAD (`zenodo_dtu`) | `auditory_attention_left_right_2class` | `male_left` и `female_left` → 0, `male_right` и `female_right` → 1 |
| KUL-AAD (`zenodo_kul`) | `auditory_attention_attended_side_2class` | `attended_left` → 0, `attended_right` → 1 |

[Каталог датасетов EEG-Arena](https://eeg.fm/benchmarks/datasets/) · [Кэши на ModelScope](https://www.modelscope.cn/datasets/orangeeg/eeg-arena) · [Статья EEG-Arena](https://arxiv.org/abs/2609.32743)

## Метод

Из первой итерации перенесены признаки логарифма спектральной мощности Welch по каждому каналу, стандартизация, отбор признаков по F-статистике и классификатор k-NN. Используются исходные диапазоны 4–8, 8–13, 13–20 и 20–30 Гц. Входные данные уже подготовлены EEG-Arena в виде 5-секундных окон с перекрытием 50 % и частотой дискретизации 200 Гц.

Для каждого датасета отдельно применяется Leave-One-Subject-Out. Внешний тест включает все окна одного участника. На остальных участниках внутренний GroupKFold подбирает число признаков (16, 32 или все) и число соседей (3, 7 или 15) по balanced accuracy. Стандартизация и отбор признаков обучаются внутри каждого разбиения. Для сравнения используется DummyClassifier, который предсказывает самый частый класс обучающей выборки.

## Запуск из корня проекта в PowerShell

Для двух кэшей требуется примерно 12 ГБ дискового пространства. Скрипт поддерживает докачку и сверяет SHA-256 с индексом EEG-Arena.

```powershell
.\.venv\Scripts\python.exe -m pip install -r second_iteration\requirements.txt
powershell -ExecutionPolicy Bypass -File second_iteration\download_data.ps1
.\.venv\Scripts\python.exe second_iteration\run_knn.py
```

Итоговая таблица `results/summary.csv` содержит средние accuracy, balanced accuracy и macro-F1 по участникам, а также стандартное отклонение balanced accuracy. Файлы `results/zenodo_dtu_loso.csv` и `results/zenodo_kul_loso.csv` содержат оценки для каждого участника и выбранные гиперпараметры. Параметр `--dataset zenodo_dtu` или `--dataset zenodo_kul` запускает оценку одного датасета и сохраняет отдельную итоговую таблицу.
