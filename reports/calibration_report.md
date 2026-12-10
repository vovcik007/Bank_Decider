# Звіт із калібрування та оцінювання (Крок 4)

Джерело: результати `Bank_Decider_Evaluation.ipynb` (`bank_decider_eval.zip`).
Температуру підібрано на калібрувальній вибірці (окремі групи `validation`) за мінімізацією NLL і збережено в `model.json` відповідних чекпойнтів.

## 1. Обрані чекпойнти (за validation NLL до калібрування)

| Чекпойнт | Base | Rank | Alpha | Val Accuracy | Val NLL (raw) | Підібрана T |
|---|---|---:|---:|---:|---:|---:|
| `1:Qwen3.5-2B/r2_a4` | `Qwen/Qwen3.5-2B` | 2 | 4 | 0.8978 | 0.7985 | 2.8184 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | `Qwen/Qwen3.5-0.8B` | 32 | 16 | 0.8116 | 1.4519 | 2.3714 |

## 2. Метрики до (`raw`, T=1.0) та після калібрування (`calibrated`)

Для `score` (`frustration`) калібруємо правильність найімовірнішого рівня, а `score_mae` вимірює якість очікуваної оцінки `Σ(i × P(i))`.

| Чекпойнт | Split | Task | Mode | N | Accuracy | NLL | Brier | ECE | Score MAE | Gen Tokens |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1:Qwen3.5-2B/r2_a4` | test | `all` | raw | 902 | 0.8060 | 2.1960 | 0.3580 | 0.1665 | 0.5831 | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `all` | calibrated | 902 | 0.8060 | 0.8909 | 0.3281 | 0.1197 | 0.5819 | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `frustration` | raw | 366 | 0.7104 | 4.6132 | 0.5752 | 0.2897 | 0.5831 | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `frustration` | calibrated | 366 | 0.7104 | 1.6678 | 0.5480 | 0.2677 | 0.5819 | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `route` | raw | 480 | 0.8625 | 0.5922 | 0.2236 | 0.0986 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `route` | calibrated | 480 | 0.8625 | 0.3773 | 0.1843 | 0.0374 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `unknown_operation` | raw | 28 | 0.9643 | 0.1456 | 0.0881 | 0.0795 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `unknown_operation` | calibrated | 28 | 0.9643 | 0.2085 | 0.1182 | 0.1159 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `explicit_refund` | raw | 28 | 0.9286 | 0.1440 | 0.0921 | 0.0790 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | test | `explicit_refund` | calibrated | 28 | 0.9286 | 0.2244 | 0.1282 | 0.0964 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | challenge_uk | `all` | raw | 24 | 0.6250 | 2.6869 | 0.7065 | 0.3415 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | challenge_uk | `all` | calibrated | 24 | 0.6250 | 1.2406 | 0.5324 | 0.1610 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | challenge_uk | `route` | raw | 24 | 0.6250 | 2.6869 | 0.7065 | 0.3415 | — | 0 |
| `1:Qwen3.5-2B/r2_a4` | challenge_uk | `route` | calibrated | 24 | 0.6250 | 1.2406 | 0.5324 | 0.1610 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `all` | raw | 902 | 0.7894 | 2.3013 | 0.3872 | 0.1760 | 0.6668 | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `all` | calibrated | 902 | 0.7894 | 1.0948 | 0.3744 | 0.1397 | 0.6662 | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `frustration` | raw | 366 | 0.6667 | 4.8086 | 0.6661 | 0.3337 | 0.6668 | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `frustration` | calibrated | 366 | 0.6667 | 2.0372 | 0.6533 | 0.3259 | 0.6662 | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `route` | raw | 480 | 0.8812 | 0.6086 | 0.1849 | 0.0625 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `route` | calibrated | 480 | 0.8812 | 0.4686 | 0.1799 | 0.0489 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `unknown_operation` | raw | 28 | 0.9643 | 0.0778 | 0.0511 | 0.0226 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `unknown_operation` | calibrated | 28 | 0.9643 | 0.1209 | 0.0648 | 0.0613 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `explicit_refund` | raw | 28 | 0.6429 | 0.7667 | 0.5449 | 0.2782 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | test | `explicit_refund` | calibrated | 28 | 0.6429 | 0.4851 | 0.3739 | 0.2355 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | challenge_uk | `all` | raw | 24 | 0.4583 | 2.0371 | 0.7075 | 0.3304 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | challenge_uk | `all` | calibrated | 24 | 0.4583 | 1.4489 | 0.5588 | 0.2144 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | challenge_uk | `route` | raw | 24 | 0.4583 | 2.0371 | 0.7075 | 0.3304 | — | 0 |
| `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16` | challenge_uk | `route` | calibrated | 24 | 0.4583 | 1.4489 | 0.5588 | 0.2144 | — | 0 |

### Спостереження щодо ефекту калібрування на тесті

- На загальному тесті (`test / all`, N=902) та на `challenge_uk` (N=24) калібрування суттєво покращило NLL, Brier score та ECE для обох моделей:
  - **Qwen3.5-2B (`r2_a4`, T=2.8184)**: test NLL `2.1960 → 0.8909`, Brier `0.3580 → 0.3281`, ECE `0.1665 → 0.1197`; `frustration` MAE `0.5831 → 0.5819`.
  - **Qwen3.5-0.8B (`r32_a16`, T=2.3714)**: test NLL `2.3013 → 1.0948`, Brier `0.3872 → 0.3744`, ECE `0.1760 → 0.1397`; `frustration` MAE `0.6668 → 0.6662`.
- **Де калібрування не покращило метрики на тесті**: на малих бінарних підзадачах (`n=28`), де модель уже мала високу точність і низький початковий NLL, глобальна температура `T > 2` розмила впевненість і погіршила NLL/Brier/ECE:
  - `Qwen3.5-2B/r2_a4` на `unknown_operation`: NLL `0.1456 → 0.2085`, Brier `0.0881 → 0.1182`, ECE `0.0795 → 0.1159`.
  - `Qwen3.5-2B/r2_a4` на `explicit_refund`: NLL `0.1440 → 0.2244`, Brier `0.0921 → 0.1282`, ECE `0.0790 → 0.0964`.
  - `Qwen3.5-0.8B/r32_a16` на `unknown_operation`: NLL `0.0778 → 0.1209`, Brier `0.0511 → 0.0648`, ECE `0.0226 → 0.0613`.

## 3. Таблиця інтервалів впевненості (Reliability Bins) на `test / all`

### `1:Qwen3.5-2B/r2_a4`

| Mode | Інтервал | N | Mean Confidence | Observed Accuracy |
|---|---|---:|---:|---:|
| calibrated | [0.1, 0.2) | 1 | 0.1767 | 0.0000 |
| calibrated | [0.2, 0.3) | 4 | 0.2609 | 0.2500 |
| calibrated | [0.3, 0.4) | 11 | 0.3564 | 0.5455 |
| calibrated | [0.4, 0.5) | 25 | 0.4559 | 0.5200 |
| calibrated | [0.5, 0.6) | 40 | 0.5514 | 0.6500 |
| calibrated | [0.6, 0.7) | 48 | 0.6463 | 0.4375 |
| calibrated | [0.7, 0.8) | 37 | 0.7544 | 0.8108 |
| calibrated | [0.8, 0.9) | 57 | 0.8573 | 0.8421 |
| calibrated | [0.9, 1.0) | 679 | 0.9855 | 0.8571 |
| raw | [0.2, 0.3) | 1 | 0.2996 | 0.0000 |
| raw | [0.4, 0.5) | 2 | 0.4787 | 1.0000 |
| raw | [0.5, 0.6) | 17 | 0.5507 | 0.5294 |
| raw | [0.6, 0.7) | 13 | 0.6567 | 0.5385 |
| raw | [0.7, 0.8) | 22 | 0.7499 | 0.5455 |
| raw | [0.8, 0.9) | 31 | 0.8511 | 0.4194 |
| raw | [0.9, 1.0) | 816 | 0.9964 | 0.8382 |

### `2:Qwen3.5-0.8B/Bank_Decider_0.8b_results/r32_a16`

| Mode | Інтервал | N | Mean Confidence | Observed Accuracy |
|---|---|---:|---:|---:|
| calibrated | [0.1, 0.2) | 17 | 0.1657 | 0.2941 |
| calibrated | [0.2, 0.3) | 16 | 0.2471 | 0.1875 |
| calibrated | [0.3, 0.4) | 12 | 0.3416 | 0.5833 |
| calibrated | [0.4, 0.5) | 12 | 0.4476 | 0.7500 |
| calibrated | [0.5, 0.6) | 28 | 0.5530 | 0.6429 |
| calibrated | [0.6, 0.7) | 30 | 0.6548 | 0.6333 |
| calibrated | [0.7, 0.8) | 33 | 0.7440 | 0.7879 |
| calibrated | [0.8, 0.9) | 46 | 0.8495 | 0.8043 |
| calibrated | [0.9, 1.0) | 708 | 0.9854 | 0.8305 |
| raw | [0.2, 0.3) | 8 | 0.2743 | 0.5000 |
| raw | [0.3, 0.4) | 8 | 0.3263 | 0.1250 |
| raw | [0.4, 0.5) | 9 | 0.4462 | 0.3333 |
| raw | [0.5, 0.6) | 13 | 0.5550 | 0.5385 |
| raw | [0.6, 0.7) | 12 | 0.6514 | 0.2500 |
| raw | [0.7, 0.8) | 13 | 0.7535 | 0.5385 |
| raw | [0.8, 0.9) | 21 | 0.8469 | 0.6190 |
| raw | [0.9, 1.0) | 818 | 0.9972 | 0.8240 |
