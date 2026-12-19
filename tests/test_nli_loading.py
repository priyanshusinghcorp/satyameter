import sys
from types import ModuleType, SimpleNamespace

from satyameter.verification.nli import NLIModel


def _package(name):
    module = ModuleType(name)
    module.__path__ = []
    return module


def test_deberta_v2_uses_its_explicit_sequence_class(monkeypatch):
    calls = {}

    class FakeTorch(ModuleType):
        def set_num_threads(self, value):
            calls["threads"] = value

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(name):
            calls["config_name"] = name
            config = SimpleNamespace(model_type="deberta-v2")
            calls["config"] = config
            return config

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(name):
            calls["tokenizer_name"] = name
            return object()

    class FakeModel:
        config = SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
        )

        @classmethod
        def from_pretrained(cls, name, config=None):
            calls["model_name"] = name
            calls["model_config"] = config
            return cls()

        def eval(self):
            calls["eval"] = True
            return self

    fake_torch = FakeTorch("torch")
    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoConfig = FakeAutoConfig
    fake_transformers.AutoTokenizer = FakeTokenizer

    fake_models = _package("transformers.models")
    fake_deberta_v2 = _package("transformers.models.deberta_v2")
    fake_modeling = ModuleType(
        "transformers.models.deberta_v2.modeling_deberta_v2"
    )
    fake_modeling.DebertaV2ForSequenceClassification = FakeModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.models", fake_models)
    monkeypatch.setitem(sys.modules, "transformers.models.deberta_v2", fake_deberta_v2)
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.deberta_v2.modeling_deberta_v2",
        fake_modeling,
    )

    model = NLIModel("cross-encoder/nli-deberta-v3-base", cpu_threads=3)
    model._load()

    assert calls["threads"] == 3
    assert calls["config_name"] == "cross-encoder/nli-deberta-v3-base"
    assert calls["tokenizer_name"] == "cross-encoder/nli-deberta-v3-base"
    assert calls["model_name"] == "cross-encoder/nli-deberta-v3-base"
    assert calls["model_config"] is calls["config"]
    assert calls["eval"] is True
    assert model._labels == {
        "contradiction": 0,
        "entailment": 1,
        "neutral": 2,
    }
