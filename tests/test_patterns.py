import unittest
from pipeline.builder import PipelineBuilder
from pipeline.diagnostic import DiagnosticPipeline
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork


class TestPatterns(unittest.TestCase):

    def test_builder(self):
        p = PipelineBuilder().with_model(
            LogisticRegression
        ).build()
        self.assertIsInstance(p, DiagnosticPipeline)

    def test_parameters(self):
        p = (PipelineBuilder()
             .with_model(LogisticRegression)
             .with_parameters(epochs=100)
             .build())
        self.assertEqual(p.model.epochs, 100)

    def test_strategy(self):
        p = DiagnosticPipeline(LogisticRegression())
        p.set_strategy(NeuralNetwork())
        self.assertIsInstance(p.model, NeuralNetwork)

    def test_missing_model(self):
        with self.assertRaises(ValueError):
            PipelineBuilder().build()

    def test_invalid_strategy(self):
        with self.assertRaises(TypeError):
            DiagnosticPipeline("invalid")

    def test_untrained_model(self):
        p = DiagnosticPipeline(LogisticRegression())
        with self.assertRaises(RuntimeError):
            p.diagnose({})


if __name__ == "__main__":
    unittest.main()
