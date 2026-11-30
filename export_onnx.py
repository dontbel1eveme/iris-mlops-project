import mlflow
import mlflow.sklearn
from skl2onnx import to_onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# 1. Настройка подключения к серверу MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

def main():
    # Замените этот URI на путь к вашей зарегистрированной модели из Этапа 4.1
    # Формат: "models:/<имя_модели>/<стадия_или_версия>"
    model_uri = "models:/iris_production_model/Staging"

    print(f"Загрузка модели из реестра: {model_uri}...")
    # Скачиваем живой Python-объект модели из Model Registry
    loaded_model = mlflow.sklearn.load_model(model_uri)

    # --- Конвертация в формат ONNX ---
    # Для конвертации Scikit-learn модели нам нужно явно описать тип и размерность входных данных.
    # Наша модель принимает на вход матрицу из 4 числовых признаков (тип float32).
    # Мы используем тип данных numpy.float32 для совместимости с ONNX Runtime.
    import numpy as np
    initial_type = [('float_input', FloatTensorType([None, 4]))] # None означает любой размер батча

    print("Трансляция графа вычислений в формат ONNX...")
    # Преобразуем модель в универсальное ONNX-представление
    onnx_model = convert_sklearn(
        loaded_model,
        initial_types=initial_type,
        target_opset=15
    )

    # Сохраняем скомпилированный бинарный файл на диск
    onnx_filename = "iris_model.onnx"
    with open(onnx_filename, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print(f"Экспорт успешно завершен! Файл сохранен как: '{onnx_filename}'")

if __name__ == "__main__":
    main()