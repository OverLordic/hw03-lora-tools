# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

Студент: Крахмалев Алексей, М05-607в.

Адаптер: QLoRA, r=16, alpha=32. [Скачать адаптер](https://github.com/OverLordic/hw03-lora-tools/releases/download/v1.0/adapter.zip).

[Задание и данные](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Colab](https://colab.research.google.com/drive/1IaiXQuyXVLvxSMrQo1wBVNoktw5T5arj) · [Kaggle](https://www.kaggle.com/code/alexkrahmal/mipt-hw03-final-inference?scriptVersionId=386597483)

## Установка

Среда: NVIDIA T4, Python с PyTorch и CUDA.

```bash
python -m pip install -r requirements.txt
python download.py
```

## Обучение и эксперименты

```bash
python train.py --config qlora16_all --limit 1000 --output runs/qlora16_all --micro-batch 2
```

Все шесть экспериментов:

```bash
python experiment.py --micro-batch 2
```

## Получение ответов

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
```

`adapter` - каталог из архива `adapter.zip` после распаковки или идентификатор на Hugging Face, после локального обучения - `runs/qlora16_all/adapter`.

## Результаты

Точность на dev: 47,33% у zero-shot и 77,67% у QLoRA. Сравнение в [experiments.csv](experiments.csv), методика и разбор ошибок в [report.md](report.md).
