from pipeline.diagnostic import DiagnosticPipeline


class PipelineBuilder:
    """Design Pattern Builder."""

    def __init__(self):
        self._model = None
        self._params = {}

    def with_model(self, model_class):
        self._model = model_class
        return self

    def with_parameters(self, **params):
        self._params = params
        return self

    def build(self):
        if self._model is None:
            raise ValueError("Choisir un modele")
        model = self._model(**self._params)
        return DiagnosticPipeline(model)
