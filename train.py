
import os
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 1. Подключение к серверу MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Выбор эксперимента
experiment_name = "iris_classification_experiment"
mlflow.set_experiment(experiment_name)


def main():
    n_estimators = 150
    max_depth = 15
    random_state = 42

    with mlflow.start_run(run_name="RandomForest_Run"):

        # Создание синтетического датасета
        np.random.seed(random_state)
        X = np.random.rand(200, 4)
        y = np.random.choice([0, 1], size=200)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        # Логирование параметров
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("dataset_version", "v2.0")

        # Обучение модели
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)

        # Оценка качества
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="macro")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Логирование условного loss по шагам
        for epoch in range(1, 6):
            fake_loss = 0.5 / epoch
            mlflow.log_metric("train_loss", fake_loss, step=epoch)

        # Создание графика важности признаков
        os.makedirs("plots", exist_ok=True)

        plt.figure(figsize=(5, 5))
        plt.title("Feature Importances")
        plt.bar(range(X.shape[1]), model.feature_importances_)
        plt.xlabel("Feature")
        plt.ylabel("Importance")
        plt.savefig("plots/feature_importance.png")
        plt.close()

        # Сохранение графика в Artifacts/plots
        mlflow.log_artifact(
            "plots/feature_importance.png",
            artifact_path="plots"
        )

        print("Сохраняем модель в MLflow...")

        # Сохранение модели в Artifacts/random_forest_model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model"
        )

        print(
            f"Эксперимент завершен. "
            f"Accuracy: {acc:.4f}, F1: {f1:.4f}"
        )


if __name__ == "__main__":
    main()
