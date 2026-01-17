# Multi-Dataset Mode для MathNeuro

## Описание

Этот патч добавляет новый режим `--multi_dataset_mode` в MathNeuro, который позволяет обрабатывать все опорные (anchor) датасеты одновременно, гарантируя сохранение нейронов важных для любого из них, при этом вырезая нейроны характерные только для математических датасетов.

## Проблема

В оригинальной реализации MathNeuro обрабатывает каждую пару (математический датасет, опорный датасет) отдельно. Это означает, что для каждого опорного датасета создается отдельная модель с обрезанными весами.

## Решение

Новый режим `--multi_dataset_mode`:
1. Собирает активации для всех опорных датасетов
2. Объединяет маски всех опорных датасетов (сохраняет нейроны важные хотя бы для одного)
3. Вырезает только те нейроны, которые:
   - Характерны для математического датасета И
   - Не важны ни для одного опорного датасета

## Использование

### Базовый пример

```bash
python MathNeuro.py \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --save_path /results_path \
  --train_dataset data/gsm8k.csv \
  --eval_datasets race mmlu \
  --calibration_datasets data/race.csv data/mmlu.csv \
  --calibration_dataset_names Race MMLU \
  --eval_dataset_subset 200 \
  --train_lm_eval_task gsm8k_cot \
  --pre_train_eval \
  --multi_dataset_mode
```

### Различия с оригинальным режимом

**Оригинальный режим (без флага):**
- Обрабатывает каждый calibration датасет отдельно
- Создает N моделей (где N = количество calibration датасетов)
- Результаты сохраняются как: `{dataset.name}_calculate{percent}_run{repeat}.json`

**Multi-dataset режим (с флагом `--multi_dataset_mode`):**
- Обрабатывает все calibration датасеты вместе
- Создает 1 модель с объединенной маской
- Результаты сохраняются как: `multi_dataset_calculate{percent}_run{repeat}.json`
- Логи содержат префикс `[Multi-dataset]` и список всех использованных датасетов

## Технические детали

### Функция combine_calibration_masks

Ключевая функция для объединения масок:

```python
def combine_calibration_masks(calibration_masks_list):
    """
    Объединяет маски нескольких calibration датасетов.

    Формат маски (от find_good_params с prune=True):
    - 0 = важный параметр
    - 1 = неважный параметр

    Результат:
    - 0 если параметр важен хотя бы для одного датасета
    - 1 только если параметр неважен для ВСЕХ датасетов
    """
```

Функция использует `torch.minimum` для объединения масок, что эквивалентно логическому AND для бинарных значений.

### Алгоритм работы

1. **Сбор активаций**: Для каждого calibration датасета вызывается `find_good_params` или `find_params`
2. **Объединение масок**: `combine_calibration_masks` объединяет все маски, сохраняя нейроны важные хотя бы для одного датасета
3. **Вырезание**: `prune` функция с `return_good=True` вырезает нейроны характерные для math, но не для объединенной calibration маски
4. **Применение**: Маска применяется к весам модели

## Пример вывода

```
Running in multi-dataset mode: combining 2 calibration datasets
[Multi-dataset] Average eval accuracy on 200 questions for pruning top 0.01% good parameters based on not being activated by Race_MMLU based on 500 training samples and greedy decoding (few-shot): 0.75
```

## Совместимость

- Совместим со всеми существующими параметрами
- Работает как для pruning (scalar=0), так и для scaling (scalar>1)
- Поддерживает все типы датасетов (SGSM, GSM8K, MATH и т.д.)
- Совместим с lm_eval tasks

## Ограничения

- Требует достаточно GPU памяти для хранения масок всех датасетов одновременно
- Время выполнения пропорционально количеству calibration датасетов
