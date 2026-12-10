# Bank Decider

Україномовна модель прийняття рішень (`choice`, `score`, `noul`) для банківської підтримки з нульовою кількістю згенерованих токенів (`output_tokens = 0`) та API `POST /v1/systemone`.

- **Модель і ваги адаптерів (Hugging Face):** [vovcik007/bank-decider](https://huggingface.co/vovcik007/bank-decider)
- **Датасет (Hugging Face):** [vovcik007/bank-decider-dataset](https://huggingface.co/vovcik007/bank-decider-dataset) *(частково синтетичний, частково оригінальний український challenge та перекладений BANKING77)*
- **Репозиторій (GitHub):** [vovcik007/Bank_Decider](https://github.com/vovcik007/Bank_Decider)

---

## Архітектура

1. Базова модель **`Qwen3.5`** (`0.8B` або `2B`, лише текстовий `language_model` без генераційної та візуальної голів).
2. **Pointer head** (`query` та `option` лінійні проєкції у [`decider.py`](decider.py)): за один прямий прохід (`forward pass`) обчислює скалярний добуток між позицією рішення та позицією кожного переданого варіанта → логіти → `softmax(logits / T)` із калібрувальною температурою `T`.
3. **`POST /v1/systemone`** ([`systemone_api/`](systemone_api/)):
   - `choice` → повертає `choice`, `probabilities` та `confidence`;
   - `score` → перетворює масив `criteria` на індекси `0..K-1`, повертає очікувану оцінку `Σ(i × P(i))`, `probabilities`, `legend` і `confidence`;
   - `noul` → подає пару `Так`/`Ні` та повертає ймовірність `noul = P("Так")`;
   - Гарантована JSON-схема на рівні Pydantic-дискримінаторів (`output_tokens == 0`, валідація помилок `422`).

---

## Структура репозиторію

```text
├── notebooks/
│   ├── Bank_Decider_0.8B.ipynb             # Двоетапне тренування Qwen3.5-0.8B (head -> QLoRA)
│   ├── Bank_Decider_2B.ipynb               # Двоетапне тренування Qwen3.5-2B (head -> QLoRA)
│   ├── Bank_Decider_Evaluation.ipynb       # Оцінювання чекпойнтів, NLL/Brier/ECE/MAE і підбір T
│   └── Bank_Decider_SystemOne_Kaggle.ipynb # Live-демонстрація POST /v1/systemone на Kaggle
├── reports/
│   ├── calibration_report.md               # Детальний звіт із калібрування + таблиця бінів
│   ├── reliability_test.png                # Діаграма надійності до/після на test
│   ├── live_api_demo_results.json          # Результати живого прогону /v1/systemone на Kaggle
│   ├── best_by_size.csv                    # Метрики найкращих моделей по задачах і сплітах
│   └── selected_by_validation.csv          # Вибір чекпойнтів за validation NLL
├── systemone_api/                          # FastAPI-сервер POST /v1/systemone та pytest-тести
├── decider.py                              # Модель Decider + DecisionCollator + завантаження чекпойнта
├── predict.py                              # Інтерактивна CLI-утиліта (працює напряму з HF Hub)
├── example_request.json                    # Приклад JSON-запиту для CLI
└── requirements.txt                        # Мінімальні залежності для інференсу та API
```

---

## Кількісні результати

Оцінювання виконано на однакових зафіксованих сплітах (**902** тестових рішення та **24** складні українські звернення `challenge_uk`). Температуру `T` підібрано на окремій калібрувальній вибірці з `validation` за мінімізацією NLL. У всіх режимах `generated_tokens = 0`.

### Порівняння моделей (загальний тест і challenge)

| Модель / чекпойнт | Peak VRAM (train) | Split | Mode | T | Accuracy | NLL ↓ | Brier ↓ | ECE ↓ | Score MAE ↓ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-2B/head` (лише голова) | 3.69 GiB | `test` (902) | raw | 1.00 | 0.6386 | 1.0744 | 0.5093 | 0.1128 | 0.6204 |
| `Qwen3.5-2B/head` (лише голова) | 3.69 GiB | `test` (902) | calibrated | 1.26 | 0.6386 | 1.0103 | 0.4976 | 0.0773 | 0.6235 |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `test` (902) | raw | 1.00 | 0.7894 | 2.3013 | 0.3872 | 0.1760 | 0.6668 |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `test` (902) | **calibrated** | **2.37** | **0.7894** | **1.0948** | **0.3744** | **0.1397** | **0.6662** |
| `Qwen3.5-2B/r2_a4` (найкраща) | 4.37 GiB | `test` (902) | raw | 1.00 | 0.8060 | 2.1960 | 0.3580 | 0.1665 | 0.5831 |
| **`Qwen3.5-2B/r2_a4` (найкраща)** | **4.37 GiB** | **`test` (902)** | **calibrated** | **2.82** | **0.8060** | **0.8909** | **0.3281** | **0.1197** | **0.5819** |
| `Qwen3.5-0.8B/r32_a16` | 2.03 GiB | `challenge_uk` (24) | calibrated | 2.37 | 0.4583 | 1.4489 | 0.5588 | 0.2144 | — |
| **`Qwen3.5-2B/r2_a4`** | **4.37 GiB** | **`challenge_uk` (24)** | **calibrated** | **2.82** | **0.6250** | **1.2406** | **0.5324** | **0.1610** | — |

### Розбивка за задачами на `test` (після калібрування)

| Задача (тип) | N | `0.8B/r32_a16` Acc / NLL | `2B/r2_a4` Acc / NLL |
|---|---:|---:|---:|
| `route` (`choice`, 4–12 класів) | 480 | **0.8813** / 0.4686 | 0.8625 / **0.3773** |
| `frustration` (`score`, 0..2) | 366 | 0.6667 / 2.0372 (MAE 0.6662) | **0.7104** / **1.6678** (MAE **0.5819**) |
| `explicit_refund` (`noul`) | 28 | 0.6429 / 0.4851 | **0.9286** / 0.2244 |
| `unknown_operation` (`noul`) | 28 | 0.9643 / 0.1209 | 0.9643 / 0.2085 |

![Reliability diagram on test](reports/reliability_test.png)

Детальні таблиці інтервалів впевненості (10 бінів) до та після калібрування наведено в [`reports/calibration_report.md`](reports/calibration_report.md).

---

## Якісні спостереження

1. **Ефект LoRA та розміру моделі:** адаптація Qwen3.5 (`head → QLoRA`) підняла точність на `test` із `63.9%` (`head-only`) до `80.6%` (`2B r2_a4`), а на складному `challenge_uk` `2B` помітно випередила `0.8B` (`62.5%` проти `45.8%`) та на бінарному `explicit_refund` (`92.9%` проти `64.3%`).
2. **Калібрування:** без температури LoRA-моделі перевпевнені (~90% прогнозів лежать у біні `[0.9, 1.0)` при реальній точності ~83%). Температурне масштабування різко знижує `NLL` і `ECE` на загальному тесті та `challenge_uk`. Водночас на малих бінарних підзадачах (`unknown_operation`, `explicit_refund` для `2B`, `n=28`), де модель уже мала низький початковий NLL, глобальна `T > 2` надмірно згладжує ймовірності та дещо погіршує локальні NLL/ECE (відображено у звіті).
3. **Живий прогін `POST /v1/systemone` (`0.8B/r32_a16`, [`reports/live_api_demo_results.json`](reports/live_api_demo_results.json)):**
   - **Zero-shot `choice` і перестановка варіантів:** модель безпомилково визначила `billing` (`0.894`) у запиті з методички та `unauthorized_tx` (`0.874`) на нових ключах; при перестановці опцій для `route_custom` зберегла вибір `payment_tracking` із майже незмінною ймовірністю (`0.99743` vs `0.99739`).
   - **Обмеження `0.8B` на `noul` і `frustration`:** у `0.8B` значення `wants_refund` (`0.466`) та `frustration` на нетипових формулюваннях показують меншу впевненість, що узгоджується з тестовими метриками (`0.643` на `explicit_refund` та залежність `frustration` від стилістичних шаблонів тренувальних текстів). Для продакшен-задач варто використовувати `qwen3.5-2b-r2-a4`.
   - **API-контракт:** усі некоректні запити (порожні `criteria` `{}` / `[]`, невідомий `type: "ranking"`) повернули `422`, а всі валідні запити — коректні схеми з `output_tokens == 0`.

---

## Технічні вимоги до пристрою

| Сценарій запуску | Мінімальне / рекомендоване залізо | Примітка |
|---|---|---|
| **GPU (Windows / Linux)** — рекомендовано | NVIDIA GPU **4–6 ГБ VRAM** (`0.8B` ~2 ГБ, `2B` ~4.4 ГБ у NF4), **8+ ГБ RAM** | Можна встановити `bitsandbytes==0.49.2` для 4-bit NF4 або запускати у FP16/BF16 |
| **macOS (Apple Silicon M1/M2/M3/M4)** | **8–16+ ГБ Unified Memory** | `predict.py` автоматично використовує `mps` у FP16 без `bitsandbytes` |
| **CPU (Windows / macOS / Linux)** | **8–16 ГБ RAM**, багатоядерний CPU | Працює у FP32 без GPU (`0.8B` потребує ~3–4 ГБ RAM, `2B` ~8–10 ГБ RAM, інференс повільніший) |
| **Без локального заліза (Kaggle)** | Безкоштовний **Kaggle GPU T4 (16 GB)** | Відкрий ноутбук [`notebooks/Bank_Decider_SystemOne_Kaggle.ipynb`](notebooks/Bank_Decider_SystemOne_Kaggle.ipynb) |

---

## Покрокова інструкція: запуск у консолі

Скрипт `predict.py` автоматично завантажує адаптери й голову з [vovcik007/bank-decider](https://huggingface.co/vovcik007/bank-decider) на Hugging Face (базова модель `Qwen/Qwen3.5-*` також підвантажиться автоматично при першому запуску).

### Windows (PowerShell)

```powershell
git clone https://github.com/vovcik007/Bank_Decider.git
cd Bank_Decider

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Якщо є NVIDIA GPU і потрібен 4-bit NF4 режим:
# pip install bitsandbytes==0.49.2

# 1) Інтерактивний режим у консолі (за замовчуванням 2B-модель):
python predict.py

# Або легша 0.8B-модель (швидша на CPU / слабкому GPU):
python predict.py --variant qwen3.5-0.8b-r32-a16

# 2) Класифікація готового JSON-файлу:
python predict.py vovcik007/bank-decider example_request.json
```

### macOS та Linux (Terminal / bash / zsh)

```bash
git clone https://github.com/vovcik007/Bank_Decider.git
cd Bank_Decider

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# (Лише для Linux із NVIDIA GPU, якщо потрібен 4-bit NF4):
# pip install bitsandbytes==0.49.2

# 1) Інтерактивний режим у консолі:
python predict.py

# Або легша 0.8B-модель (зручно для Mac із 8 ГБ RAM чи CPU):
python predict.py --variant qwen3.5-0.8b-r32-a16

# 2) Класифікація готового JSON-файлу:
python predict.py vovcik007/bank-decider example_request.json
```

У інтерактивному режимі ти вводиш текст звернення клієнта, запитання та варіанти у форматі `ключ: опис` (або просто тисни `Enter` для бінарного `Так`/`Ні`), після чого консоль одразу виводить обраний ключ, ймовірності та `confidence`.

### Запуск HTTP API `POST /v1/systemone`

```bash
# Linux / macOS:
export DECIDER_CHECKPOINT="vovcik007/bank-decider"
export DECIDER_VARIANT="qwen3.5-2b-r2-a4"
uvicorn app:app --app-dir systemone_api --host 127.0.0.1 --port 8000
```

```powershell
# Windows PowerShell:
$env:DECIDER_CHECKPOINT = "vovcik007/bank-decider"
$env:DECIDER_VARIANT = "qwen3.5-2b-r2-a4"
uvicorn app:app --app-dir systemone_api --host 127.0.0.1 --port 8000
```

Автотести API (без завантаження великих ваг):
```bash
pytest systemone_api/tests/test_systemone.py -v
```
