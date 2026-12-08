# my_gpt

Учебная реализация GPT на PyTorch. Модель учится предсказывать следующий токен.

- [`model/`](model/) — GPT с причинным вниманием GQA, RoPE, RMSNorm и SwiGLU.
- [`data/`](data/) — токенизатор и подготовка данных для обучения.
- [`foundations/train.py`](foundations/train.py) — цикл обучения, валидация, сохранение и загрузка чекпоинтов.
