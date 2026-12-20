from core.dataset import Dataset, generate_patient_data
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from pipeline.builder import PipelineBuilder


def main():
    from pathlib import Path
    Path("data").mkdir(exist_ok=True)
    generate_patient_data()
    X_tr, X_te, y_tr, y_te = Dataset().split()

    patient = {
        "age": 62, "temperature": 39.1,
        "toux": 1, "fatigue": 1,
        "saturation_o2": 92,
        "leucocytes": 13.0, "crp": 60
    }

    sain = {
        "age": 30, "temperature": 36.8,
        "toux": 0, "fatigue": 0,
        "saturation_o2": 98,
        "leucocytes": 6.5, "crp": 2
    }

    # DESIGN PATTERN BUILDER
    print("\n=== BUILDER : Construction du pipeline ===")

    pipeline = (
        PipelineBuilder()
        .with_model(LogisticRegression)
        .with_parameters(epochs=500)
        .build()
    )

    print("\n=== STRATEGY 1 : Logistic Regression ===")

    pipeline.fit(X_tr, y_tr)
    print(pipeline.evaluate(X_te, y_te))
    print("Patient 1 :", pipeline.diagnose(patient))
    print("Patient 2 :", pipeline.diagnose(sain))

    # DESIGN PATTERN STRATEGY
    print("\n=== STRATEGY 2 : Neural Network ===")

    pipeline.set_strategy(
        NeuralNetwork(hidden=8, epochs=500)
    )

    pipeline.fit(X_tr, y_tr)
    print(pipeline.evaluate(X_te, y_te))
    print("Patient 1 :", pipeline.diagnose(patient))
    print("Patient 2 :", pipeline.diagnose(sain))


if __name__ == "__main__":
    main()
