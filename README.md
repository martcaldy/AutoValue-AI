# AutoValue AI

Оценка цен подержанных автомобилей по архиву объявлений Дром. Учебный проект по автоматизации машинного обучения. Включает подготовку данных, обучение регрессоров в PyCaret, мониторинг дрейфа, Flask-роутер, A/B-тест, MLflow Registry и четыре DAG Apache Airflow.

## Результаты

| Эксперимент | Результат | Доказательство |
|---|---|---|
| Дрейф пробега | KS D = 0,0031 на контроле и 0,2078 при искусственном сдвиге +50 000 км | [График](docs/reports/drift/20261223122025/mileage.png) |
| A/B, май 2025 | 365 из 1 600 попаданий в ±15% у v1 и 864 из 1 600 у v2. Разность +31,19 п. п., 95% ДИ от +27,95 до +34,33 п. п. | [План](config/ab_plan.json) · [Результат](docs/reports/ab_final/result.json) |
| Выпуск | Скрипт release_ab перевёл v2 в Production и v1 в Archived. Airflow впоследствии проверил результат дважды | [MLflow](docs/reports/ab_release/release.json) · [Запуски DAG](docs/reports/airflow/car_evaluate_ab_20261223.json) |
| Следующий кандидат | По MAE февраля MLP-F выиграла у Ridge и LightGBM, но уступила v2, 160 424 ₽ против 155 733 ₽. Реестр сохранён | [Метрики](docs/reports/monitor/jan25-v1/comparison.json) · [Контроль](docs/reports/monitor/jan25-v1/no_drift.json) · [Переобучение](docs/reports/monitor/jan25-v1/pycaret_train.json) |

В эксперименте использованы архивные цены предложений. Трафик и реакция пользователя смоделированы. Оценки не измеряют цены заключённых сделок или конверсию. Веб-интерфейс поиска автомобилей остаётся в планах.

## Как посмотреть результаты без исходных данных

PowerShell из корня клона. HTML-файлы открываются локально в браузере.

~~~powershell
Invoke-Item .\docs\reports\ab_planning\report.html
Invoke-Item .\docs\reports\ab_final\report.html
Invoke-Item .\docs\reports\monitor\jan25-v1\report.html
~~~

## Быстрый старт без архива

Использовались Windows, Python 3.11, uv и Docker Desktop в режиме Linux. Для тестов создайте отдельную среду. Зависимости зафиксированы для Windows x64. При отсутствии конкретной сборки в индексе потребуется локальный wheel с хешем из lock-файла.

~~~powershell
uv venv --python 3.11 artifacts/venv-mlflow
$py = '.\artifacts\venv-mlflow\Scripts\python.exe'
uv pip install --python $py --only-binary :all: --require-hashes -r requirements-mlflow.lock
uv pip check --python $py
& $py -X utf8 -m pytest -q tests/test_drift.py tests/test_ab_statistics.py tests/test_ab_final.py tests/test_ab_replay.py tests/test_car_api.py tests/test_ml_worker.py tests/test_evaluate_ab.py tests/test_release_ab.py tests/test_monitor_train.py
~~~

Для проверки Airflow достаточно Docker. Дождитесь healthy, откройте http://127.0.0.1:8095 под admin. Полученный пароль не сохраняйте в Git. После появления DAG включите car_infra_check и нажмите Trigger DAG.

~~~powershell
docker compose -f compose.airflow.yaml up -d
docker compose -f compose.airflow.yaml ps
docker compose -f compose.airflow.yaml exec airflow cat /opt/airflow/standalone_admin_password.txt
docker compose -f compose.airflow.yaml exec airflow airflow dags list-import-errors
~~~

## Полный локальный стенд

[Условие](docs/УСЛОВИЕ.md) · [Спецификация и протоколы](SPEC.md) · [Исходный архив](https://huggingface.co/datasets/zavzyatiy/cars_from_drom.ru_archive_2007-2025)

Клон содержит код и снимки результатов. Выгрузки, веса, базы, токены и окружения хранятся локально. Для подготовки данных получите архив на условиях источника. Имя CSV и SHA-256 заданы в src/clean.py. Поместите файл в data/raw. В PowerShell создайте каталоги из раздела ниже и выполните

~~~powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --require-hashes --only-binary :all: -r requirements.lock
foreach ($module in 'src.clean','src.features','src.splits') {
    & .\.venv\Scripts\python.exe -X utf8 -m $module
    if ($LASTEXITCODE -ne 0) { throw $module }
}
~~~

Для нового эксперимента нужны собственные артефакты обучения и новые идентификаторы. Исторический запуск привязан к конкретным файлам, версиям, Run ID и SHA-256. Подготовка CSV сама по себе не восстанавливает MLflow и журнал A/B. Не подменяйте контрольные суммы и не переиспользуйте результаты car-ab-v1 для других моделей.

1. Сравнение PyCaret описано ниже. В src.run_retraining вариант B1 использует историю 2024 года. Регистрацию исходной пары выполняет src.register_models. Привязки к сохранённым запускам находятся в этих модулях и src.retraining.
2. Порядок этапов исходного теста — src.plan_ab, src.ab_replay, src.ab_final, src.release_ab. План фиксируют до чтения ответов. Закрытые результаты защищены от повторного запуска.
3. При наличии исходного локального стенда запустите Airflow, затем в отдельных терминалах .\scripts\start_mlflow.ps1 и .\scripts\start_worker.ps1. Для демонстрации Flask используйте команды ниже. MLflow слушает 5055, Flask 5056, Worker 5057. Worker передаёт ключ в том Airflow через stdin.
4. В Airflow выполните car_worker_check. Для car_monitor_retrain параметр simulate=false проверяет контроль, true моделирует сдвиг и запускает ветку PyCaret. При повторе окна используются сохранённые результаты. car_evaluate_ab проверяет закрытый журнал, решение и стадии без повторного выпуска. Два последних DAG требуют полных локальных артефактов.

## Каталоги

- src, dags, web и tests предназначены для кода, сценариев Airflow, интерфейса и тестов.
- config/paths.toml задаёт пути от корня проекта. В data/raw храним неизменённые выгрузки, в data/interim промежуточные таблицы, в data/processed подготовленные выборки, в data/external справочники.
- models, artifacts и logs предназначены для локальных моделей, результатов запусков и журналов.
- docs/reports и docs/screenshots предназначены для отчётов и снимков без персональных данных и секретов.

Для восстановления пустых папок в PowerShell из корня проекта выполните команду ниже.

    'src','dags','tests','web/templates','web/static','config','docs/reports','docs/screenshots','data/raw','data/interim','data/processed','data/external','models','artifacts','logs' | ForEach-Object { New-Item -ItemType Directory -Path $_ -Force | Out-Null }
## 8.1.7 · Сохранение Ridge

Из корня проекта в PowerShell с установленными зависимостями и подготовленными данными 7.4, 8.1.4 и 8.1.5 выполните

    $env:PYTHONUTF8 = "1"
    .\.venv\Scripts\python.exe -m src.persistence

Команда заново обучает обе модели на train_initial_5000. После успешной проверки в отдельном процессе она заменяет локальные model.joblib и metadata.json в models/ridge и models/ridge_log. Для проверки существующих файлов без обучения выполните

    .\.venv\Scripts\python.exe -m src.persistence --verify

Нужны локальный манифест, исходные Parquet и validation_predictions.parquet в artifacts/baseline и artifacts/ridge_log. Отчёт последней успешной проверки находится в docs/reports/model_persistence/verification.json. При ошибке смотрите код завершения и дату отчёта. Проверка требует совпадения версий Python и библиотек, исходных модулей подготовки и модели, данных и прогнозов.

Для прогноза по подготовленной таблице X из 18 признаков в Python

    from src.persistence import load_model
    model = load_model("ridge_log")
    prices = model.predict(X)

Используйте только собственные доверенные файлы joblib. SHA-256 позволяет заметить повреждение, но при подмене файла вместе с метаданными проверка не подтверждает его происхождение. Для работы нужны исходники проекта, включая src.preprocessing. Локальные модели экспериментальные.

## 8.2.6–8.2.7 · Итоговое сравнение и локальная MLP-F

В PowerShell из корня проекта с подготовленными выборками 7.4 и локальными
прогнозами четырёх моделей (пути в src/compare_models.py) выполнить

    $env:PYTHONUTF8 = "1"
    .\.venv\Scripts\python.exe -B -m src.compare_models
    Start-Process -FilePath ".\docs\reports\model_review\report.html"

report.html можно перенести отдельно. Таблицы, встроенная панель и тепловые карты работают офлайн. Файлы CSV с разделителем «;» включают позиции в рейтинге (1 — лучший результат), sources.json фиксирует выбор по MAE среди положительных прогнозов. Срез до 5 млн ₽ использует цену объявления и служит только для анализа.

Для проверки уже сохранённой модели выполнить

    .\.venv\Scripts\python.exe -B -m src.mlp_store --verify

Проверка использует данные выборок, код проекта, версии окружения и исходный прогноз запуска 20261223_094705_016710. Для полного повторения экспорта с обучением запустить следующую команду. Она заменяет только файлы MLP-F и протокол проверки после успешной сверки.

    .\.venv\Scripts\python.exe -B -m src.mlp_store

Для локального прогноза без fit из активного окружения

    python -c "from src.mlp_store import load_mlp_f; from src.splits import load_features; _,x=load_features('train_initial',5000); print(load_mlp_f().predict(x.head(3)))"

Загружайте только доверенные локальные файлы joblib. Нужны исходники проекта и совместимые версии библиотек. Функция принимает 18 полей MODEL, конвейер исключает listing_year. Модель обучена на архивных ценах предложения 2023 года.

### Проверка PyCaret на синтетических данных

Из корня проекта в PowerShell при наличии основной .venv и uv

```powershell
$py = '.\artifacts\venv-pycaret\Scripts\python.exe'
if (!(Test-Path $py)) { uv venv --python .venv\Scripts\python.exe artifacts\venv-pycaret }
uv pip install --python $py --only-binary :all: --require-hashes -r requirements-pycaret.lock
uv pip check --python $py
& $py -X utf8 -m pytest -q tests/test_pycaret_probe.py
& $py -X utf8 -m src.check_pycaret
```

Отчёт [probe.json](docs/reports/pycaret/probe.json) фиксирует проверку MLP-F и её загрузки. Для проверки не нужны файлы объявлений. Окружение PyCaret использует joblib 1.3.2 и хранится отдельно от основной среды.

### 8.4.2. Сравнение на объявлениях

[Отчёт с графиками](docs/reports/pycaret/run_20261223_114036_706629/report.html) · [Диагностика](docs/reports/pycaret/run_20261223_114036_706629/diagnostics.md)

Нужны подготовленные выборки из 8.3 и среда из 8.4.1. Пилот использует 5 000 строк. Основной запуск обучает модели на 100 000 строках и сохраняет результаты в новом каталоге. Для просмотра готового HTML установка не требуется.

```powershell
$py = '.\artifacts\venv-pycaret\Scripts\python.exe'
uv pip install --python $py --only-binary :all: --require-hashes -r requirements-pycaret.lock
uv pip check --python $py
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& $py -X utf8 -m pytest -q tests/test_pycaret_probe.py tests/test_pycaret_compare.py
& $py -X utf8 -u -m src.pycaret_compare --pilot
if ($LASTEXITCODE -eq 0) { & $py -X utf8 -u -m src.pycaret_compare }
```

Для независимой проверки без обучения укажите идентификатор своего основного запуска из первой строки вывода вместо приведённого ниже. Нужны исходные локальные артефакты и данные. Загружайте только свои доверенные модели.

```powershell
$run = 'run_20261223_114036_706629'
& $py -X utf8 -m src.pycaret_report $run
if ($LASTEXITCODE -eq 0) { Invoke-Item "docs\reports\pycaret\$run\report.html" }
```

### 9.1.1. Мониторинг пробега

[Открыть автономный HTML-отчёт](docs/reports/drift/20261223122025/report.html) · [График распределений](docs/reports/drift/20261223122025/mileage.png)

Для просмотра достаточно открыть report.html. Для пересборки нужны основная среда, подготовленные данные и три результата одного запуска протокола 9.1.2.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.drift_report --run-id 20261223122025
Invoke-Item "docs/reports/drift/20261223122025/report.html"
```

Для нового запуска см. python -m src.run_drift --help. Сценарий synthetic проверяет детектор и не запускает обучение.

### 11.1 · Локальный Flask API для синтетической демонстрации

Из корня AutoValue AI используйте среду MLflow из 10.1. В первом терминале должен работать сервер .\scripts\start_mlflow.ps1. Нужны версии из docs/reports/registry/verification.json. Если /health на 5056 уже отвечает, повторный запуск API пропустите. Во втором терминале выполните

```powershell
$py = '.\artifacts\venv-mlflow\Scripts\python.exe'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:POLARS_MAX_THREADS='3'
& $py -X utf8 -u -m src.car_api
```

Для запуска из терминала остановка через Ctrl+C. Waitress принимает запросы только на 127.0.0.1:5056. В третьем терминале проверьте сервис и отправьте две новые технические серии.

```powershell
$py = '.\artifacts\venv-mlflow\Scripts\python.exe'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding
Invoke-RestMethod 'http://127.0.0.1:5056/health'
& $py -X utf8 -m src.router_demo
& $py -X utf8 -m src.router_log
```

Вызов демо создаёт уникальные ID и сохраняет JSON в docs/reports/router. Для просмотра отдельных строк передайте src.router_log --experiment и ID серии. [Пример отчёта](docs/reports/router/20261223T095728304382Z.json). В репозиторий не включать SQLite из artifacts/router. Для одной заявки выполните

```powershell
$base = 'http://127.0.0.1:5056'
$key = @{ experiment_id='demo-manual'; request_id='r1'; user_id='u1' }
$inputCar = @{ brand='toyota'; model='Camry'; made=2018; km=85000; region='Свердловская область'; date='2025-01-15'; power=181; liters=2.5; engine='petrol'; transmission='automatic'; drive='front'; steering='left'; body='sedan' }
$payload = ($key + @{ car=$inputCar; share_a=50 }) | ConvertTo-Json -Depth 4
Invoke-RestMethod "$base/predict" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($payload))
$label = @{ experiment_id=$key.experiment_id; request_id=$key.request_id; actual_price=2100000 } | ConvertTo-Json
Invoke-RestMethod "$base/feedback" -Method Post -ContentType 'application/json' -Body $label
Invoke-RestMethod "$base/stats/demo-manual" | ConvertTo-Json -Depth 4
```

Для новой машины меняйте request_id. Для нового пользователя меняйте и user_id. Один пользователь сохраняет группу внутри серии. При тех же ID и признаках возвращается сохранённый ответ. Изменение признаков, пользователя или уже принятой цены с тем же ID даёт 409. В /predict передавайте только характеристики, без цены и личных данных. Обязательны brand, model, made, km, region и date. Дата означает дату оценки в архивном сценарии. Названия моделей чувствительны к регистру. Смена share_a с 50 на 70 требует нового experiment_id с префиксом demo-. Точные доли обеспечиваются по блокам из 20 новых пользователей. Синтетические цены и вычисленные реакции нужны только для проверки цепочки вызовов.

Версии фиксируются при старте по снимку 10.1. После смены стадий нужен отдельный механизм обновления пары. В этой реализации повторный старт с другой парой блокируется. Для технической демонстрации запросы на запись сериализованы через SQLite, включая расчёт прогноза. Обработка массового трафика пока не оптимизирована.

Проверка с временными БД и загрузкой моделей из запущенного локального Registry

```powershell
$env:AUTOVALUE_TEST_REGISTRY='1'
& $py -X utf8 -m pytest tests/test_car_api.py -q
Remove-Item Env:AUTOVALUE_TEST_REGISTRY
```
