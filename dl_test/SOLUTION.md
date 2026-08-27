# Решение тестового задания

Реализован скрипт обучения VisionTransformer (`video_model.py`) для задачи Action Recognition.
Файл модели не изменялся.

## Структура

| Файл | Что сделано |
|:-----|:------------|
| `video_wrapper.py` | Реализованы `DecordVideo` и `OpenCVVideo` (наследники `IVideoWrapper`) + общий базовый класс с валидацией индексов и фабрика `get_video_loader`. |
| `video_dataset.py` | Реализован `VideoDataset` (`torch.utils.data.Dataset`): чтение CSV-аннотации, стратегии семплирования кадров `fixed` / `random`, препроцессинг кадров, `__getitem__` / `__len__`. |
| `main.py` | CLI, `train_one_epoch`, `evaluate`, сборка модели/оптимизатора/scheduler'а, полный цикл обучения, логирование, чекпоинты. |
| `scripts/make_synthetic_dataset.py` | Генератор синтетического датасета (видео + CSV) для отладки и тестов. |
| `tests/` | 51 тест: обёртки, датасет, цикл обучения, schedulers, запуск `main.py` как CLI. |
| `requirements.txt` | Зависимости. |

## 1. `IVideoWrapper`: `DecordVideo` и `OpenCVVideo`

Обе обёртки возвращают кадры `uint8` формы `(H, W, 3)` **в RGB** (OpenCV читает BGR, поэтому
кадры конвертируются — обёртки взаимозаменяемы, это проверяется тестом
`test_wrappers_agree_on_frames`).

`DecordVideo`:
* `decord.bridge.set_bridge("native")` → `asnumpy()` без лишних копий;
* `get_batch` читает только уникальные индексы и раскладывает их обратно через
  `np.unique(..., return_inverse=True)` — decord некорректно обрабатывает повторы индексов.

`OpenCVVideo`:
* курсор чтения переиспользуется: последовательные обращения идут без `seek`,
  при скачке делается `CAP_PROP_POS_FRAMES`;
* `get_batch` сортирует индексы и читает файл одним проходом, возвращая кадры
  в запрошенном порядке;
* если `CAP_PROP_FRAME_COUNT` равен 0 (контейнер без метаданных), кадры досчитываются вручную;
* поддержаны `close()` / контекстный менеджер.

## 2. `VideoDataset`

* Чтение аннотации (`read_annotations`): стандартный модуль `csv` (pandas не требуется),
  поддерживаются файлы с заголовком и без, разделители `,` `;` `\t`, пустые строки и
  комментарии `#`,
  внятные ошибки с номером строки.
* Относительные пути разрешаются относительно `--data_root` (по умолчанию — папка аннотации);
  `skip_missing=True` пропускает битые записи с предупреждением.
* `sampling_strategy`:
  * `fixed` — `floor(i * L / T)`: постоянный шаг по всему видео, при `L < T` кадры дублируются;
  * `random` — видео делится на `T` равных блоков, из каждого берётся один случайный кадр.
    Случайность берётся из `torch.rand`, а не из `numpy.random`: PyTorch инициализирует
    отдельный seed для каждого worker'а DataLoader, поэтому выборки не деградируют
    при `num_workers > 0`.
* Препроцессинг: `cv2.resize` до `image_size` (`INTER_AREA` при уменьшении, иначе `INTER_LINEAR`),
  `(T, H, W, 3) uint8 → (T, 3, H, W) float32`, масштабирование в `[0, 1]` и нормализация
  `mean=std=0.5` (значения из `_cfg` модели) → диапазон `[-1, 1]`.
* `__getitem__` возвращает `(video, label)`: `(T, 3, H, W) float32` и `int64`.

## 3. `train_one_epoch`

```python
train_one_epoch(model, criterion, data_loader, optimizer, scheduler, device, *, epoch=0,
                logger=None, log_interval=10, grad_clip_norm=None, scaler=None,
                step_scheduler_per_batch=False) -> dict
```

* `model.train()`, `optimizer.zero_grad(set_to_none=True)`, forward → `criterion` → `backward` →
  `optimizer.step()`;
* опциональный AMP (`torch.autocast` + `torch.amp.GradScaler`, только для CUDA);
* опциональный gradient clipping;
* `OneCycleLR` шагается на каждом батче (`step_scheduler_per_batch=True`),
  `CosineAnnealingLR` / `ExponentialLR` — один раз в эпоху в цикле обучения;
* считаются средние по выборке `loss` и `accuracy` (взвешенные по размеру батча),
  прогресс логируется каждые `log_interval` батчей;
* возвращается словарь метрик: `loss`, `accuracy`, `lr`, `num_samples`, `num_batches`, `epoch_time`.

## 4. Цикл обучения

* `AdamW` (обязательное требование) с разделением параметров на две группы: с weight decay и
  без него (bias, LayerNorm, `pos_embed` из `no_weight_decay()` и параметры `scale` из
  `CosAttention` — в модели стоит пометка *DO NOT RENAME [self.scale]*);
* `nn.CrossEntropyLoss` (поддержка `--label_smoothing`);
* scheduler'ы: `CosineAnnealingLR` (`--scheduler cosine`, `--min_lr`),
  `ExponentialLR` (`--scheduler exponential`, `--gamma`),
  `OneCycleLR` (`--scheduler onecycle`, `--warmup_fraction`), либо `--scheduler none`;
* логирование: `logging` в консоль + `train.log`, метрики по эпохам в `metrics.csv`,
  опционально TensorBoard (`--use_tensorboard`);
* опциональная валидация (`--val_split`), сохранение `checkpoint.pth`, `checkpoint.best.pth`
  и `--path_to_save` (state_dict), восстановление обучения через `--resume`;
* воспроизводимость: `--seed` (random / numpy / torch);
* проверка согласованности аргументов: `num_frames` должен делиться на `tubelet_size=2`,
  `num_classes` должен покрывать метки из аннотации, при отсутствии CUDA — fallback на CPU.

## Запуск

```bash
pip install -r requirements.txt

# обучение
python3 main.py \
    --path_to_annotation_file /PATH/TO/ANNOTATION.csv \
    --num_classes 400 \
    --batch_size 8 --num_epochs 10 --lr 1e-3 \
    --sampling_strategy random \
    --video_loader decord \
    --scheduler cosine \
    --val_split 0.1 \
    --log_dir logs/run --use_tensorboard \
    --path_to_save runs/model.pth

# GPU
python3 main.py --path_to_annotation_file ann.csv --device cuda:0 --amp --num_workers 8
```

Быстрая проверка на CPU (синтетические данные и уменьшенная модель — аргументы
`--embed_dim/--depth/--num_heads` нужны только для отладки, по умолчанию собирается ViT-B/16):

```bash
python3 scripts/make_synthetic_dataset.py --output_dir data/synthetic --num_classes 3
python3 main.py --path_to_annotation_file data/synthetic/train.csv \
    --num_classes 3 --num_epochs 2 --batch_size 2 \
    --embed_dim 96 --depth 2 --num_heads 4 --log_dir logs/demo
```

## Тесты

```bash
python3 -m pytest -q          # 51 passed
```

Проверяются: чтение аннотации (заголовок/без, разделители, ошибки), обе обёртки
(длина, кадры, `get_batch` с повторами и неупорядоченными индексами, выход за границы,
совпадение decord ↔ OpenCV), стратегии семплирования (`fixed` — постоянный шаг, `random` —
один кадр из блока), формы и диапазон тензоров, батчинг в DataLoader, обновление весов и
уменьшение loss в `train_one_epoch`, корректность метрики accuracy, типы scheduler'ов и
изменение LR, построение модели, полный цикл обучения с чекпоинтами и `--resume`,
а также запуск `main.py` как самостоятельного скрипта (`--help` и реальный прогон эпохи).

## Замечания

* `video_model.VisionTransformer` по умолчанию использует `init_scale=0.`, из-за чего
  классификационная голова на старте обнулена и первый шаг обновляет только её;
  при дообучении с предобученных весов обычно передают `init_scale=0.001`.
* `decord` + `num_workers > 0` с методом старта `fork` может падать — скрипт предупреждает
  об этом и предлагает `--video_loader opencv` или `--num_workers 0`.
* Полный ViT-B/16 (86.23M параметров, 16 кадров 224×224) требует GPU: на CPU с 3 ГБ ОЗУ
  проверен только проход forward/backward с `--num_frames 2 --batch_size 1`.
