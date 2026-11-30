
import numpy as np
import onnxruntime as ort


def main():
    print("Инициализация высокопроизводительного движка ONNX Runtime...")

    # 1. Загружаем модель в ONNX Runtime
    session = ort.InferenceSession("iris_model.onnx")

    # Получаем имя входного узла модели
    input_name = session.get_inputs()[0].name
    print(f"Модель ожидает входной тензор с именем: '{input_name}'")

    # 2. Подготавливаем тестовые данные (4 признака на объект)
    # Тип данных должен быть float32
    dummy_input = np.array(
        [
            [0.5, 0.2, 0.8, 0.1],
            [0.1, 0.9, 0.4, 0.7]
        ],
        dtype=np.float32
    )

    print(f"Входной вектор данных:\n{dummy_input}")

    # 3. Запускаем инференс
    raw_predictions = session.run(
        None,
        {input_name: dummy_input}
    )

    # 4. Получаем предсказанные классы
    predicted_classes = raw_predictions[0]

    print("\nРезультаты инференса от ONNX Runtime:")
    print(f"Предсказанные классы для объектов: {predicted_classes}")

    # Некоторые модели классификации также возвращают вероятности классов
    if len(raw_predictions) > 1:
        probabilities = raw_predictions[1]
        print(f"Матрица вероятностей классов:\n{probabilities}")


if __name__ == "__main__":
    main()
