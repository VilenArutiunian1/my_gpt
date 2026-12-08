# my_gpt

Учебная реализация GPT на PyTorch. Модель учится предсказывать следующий токен.

- [`model/`](model/) — GPT с причинным вниманием GQA, RoPE, RMSNorm и SwiGLU.
- [`data/`](data/) — токенизатор и подготовка данных для обучения.
- [`foundations/train.py`](foundations/train.py) — цикл обучения, валидация, сохранение и загрузка чекпоинтов.

## Быстрая проверка

Из корня репозитория установите зависимости и запустите модель на четырёх токенах:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=model python - <<'PY'
import torch
from gpt import GPT

model = GPT(vocab_size=32, d=16, num_heads=4, num_kv_heads=2, d_ff=32, num_layers=1)
print(model(torch.tensor([[1, 2, 3, 4]])).shape)  # torch.Size([1, 4, 32])
PY
```

Проект в разработке. Отдельный скрипт запуска обучения, генерация текста и KV-кэш ещё в планах.
