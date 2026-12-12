import json
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

def detect_drift():
    print("Инициализация математического аудита стабильности признаков...\n")
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    
    # Эталонные данные (чистые)
    reference_data = pd.DataFrame([
        [5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2],
        [4.6, 3.1, 1.5, 0.2], [5.0, 3.6, 1.4, 0.2]
    ], columns=feature_names)
    
        # Текущие данные (ТОЛЬКО смещенные аномалии из Locust)
    current_data = pd.DataFrame([
        [12.1, 8.5, 15.0, 4.5], 
        [12.8, 8.2, 15.2, 4.9], 
        [11.9, 8.7, 14.8, 4.2],
        [12.5, 8.4, 15.1, 4.7],
        [12.9, 8.9, 15.5, 4.8]
    ], columns=feature_names)

    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=reference_data, current_data=current_data)
    return drift_report

if __name__ == "__main__":
    report = detect_drift()
    
    # Сохранение HTML
    report_html_path = "data_drift_report.html"
    report.save_html(report_html_path)
    print(f"Успех: Визуальный отчет сохранен по пути: '{report_html_path}'")
    
        # Анализ и алертинг
    report_json = json.loads(report.json())
    
    # В новых версиях Evidently ключи называются 'columns' вместо 'features'.
    # Используем метод .get() с запасным вариантом, чтобы код работал в любой версии.
    drift_metrics = report_json["metrics"][0]["result"]
    
    number_of_features = drift_metrics.get("number_of_columns", drift_metrics.get("number_of_features", 0))
    number_of_drifted_features = drift_metrics.get("number_of_drifted_columns", drift_metrics.get("number_of_drifted_features", 0))
    share_of_drifted_features = drift_metrics.get("share_of_drifted_columns", drift_metrics.get("share_of_drifted_features", 0.0))
    
    print(f"Всего проанализировано признаков: {number_of_features}")
    print(f"Количество признаков с дрейфом: {number_of_drifted_features}")
    print(f"Доля сдрейфовавших признаков: {share_of_drifted_features:.2%}")
    
    ALERT_THRESHOLD = 0.50
    print("\nПроверка контура безопасности ИИ-системы...")
    if share_of_drifted_features >= ALERT_THRESHOLD:
        print("=" * 70)
        print("!!! КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT) !!!")
        print(f"ВНИМАНИЕ: Доля дефектных фичей ({share_of_drifted_features:.2%}) превысила порог {ALERT_THRESHOLD:.2%}")
        print("Высокий риск молчаливого отказа (Silent Failure) модели в продакшене!")
        print("=" * 70)
    else:
        print("Контур безопасности в норме. Распределение стабильно.")