from core.model import Model
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from app.api import diagnose_patient


class DiagnosticPipeline:
    """Context du Design Pattern Strategy."""

    def __init__(self, model: Model):
        self.set_strategy(model)

    def set_strategy(self, model: Model):
        if not isinstance(model, Model):
            raise TypeError("Modele invalide")
        self.model = model
        self.scaler = None
        return self

    def fit(self, X, y):
        self.model, self.scaler = Trainer(
            self.model
        ).train(X, y)
        return self

    def evaluate(self, X, y):
        if self.scaler is None:
            raise RuntimeError("Modele non entraine")
        return Evaluator(
            self.model, self.scaler
        ).evaluate(X, y)

    def diagnose(self, patient):
        if self.scaler is None:
            raise RuntimeError("Modele non entraine")
        return diagnose_patient(
            self.model, self.scaler, patient
        )
