import importlib
import pickle
import sys
import types
from unittest.mock import patch

import numpy as np


def _build_stub_modules(hidden_size=768):
    class _LoadStatus:
        def expect_partial(self):
            return self

    class _FakeDense:
        def __init__(self, units):
            self.units = units
            self.built = False
            self._weights = []

        def build(self, input_shape):
            in_dim = input_shape[-1]
            self._weights = [
                np.zeros((in_dim, self.units), dtype=np.float32),
                np.zeros((self.units,), dtype=np.float32),
            ]
            self.built = True

        def __call__(self, inputs):
            if not self.built:
                self.build(inputs.shape)
            return np.zeros((inputs.shape[0], self.units), dtype=np.float32)

        def get_weights(self):
            return list(self._weights)

    class _FakeTransformer:
        def __init__(self):
            self.config = types.SimpleNamespace(hidden_size=hidden_size)
            self.saved_dir = None

        def save_pretrained(self, save_dir):
            self.saved_dir = save_dir

    class _FakeSentenceModel:
        def __init__(self, transformer_base, embedding_size=640):
            self.transformer = _FakeTransformer()
            self.postTransformation = _FakeDense(embedding_size)
            self.loaded_weights_path = None

        def load_weights(self, weights_path):
            self.loaded_weights_path = weights_path
            if self.postTransformation.built:
                in_dim = self.transformer.config.hidden_size
                units = self.postTransformation.units
                self.postTransformation._weights = [
                    np.ones((in_dim, units), dtype=np.float32),
                    np.full((units,), 2.0, dtype=np.float32),
                ]
            return _LoadStatus()

    class _FakeTokenizer:
        def save_pretrained(self, save_dir):
            self.saved_dir = save_dir

    fake_training_model = types.ModuleType("TrainingModel")
    fake_training_model.SentenceModelWithLinearTransformation = _FakeSentenceModel

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: _FakeTokenizer()
    )
    fake_transformers.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: _FakeTransformer()
    )

    return fake_training_model, fake_transformers


def test_split_and_store_builds_post_transformation_and_saves_weights(tmp_path):
    fake_training_model, fake_transformers = _build_stub_modules(hidden_size=768)
    with patch.dict(
        sys.modules,
        {
            "TrainingModel": fake_training_model,
            "multilingual_clip.TeacherLearning.TrainingModel": fake_training_model,
            "transformers": fake_transformers,
        },
    ):
        sys.modules.pop(
            "multilingual_clip.TeacherLearning.ConvertTrainingModelToPT", None
        )
        module = importlib.import_module(
            "multilingual_clip.TeacherLearning.ConvertTrainingModelToPT"
        )

        save_base = str(tmp_path / "mclip-test")
        module.splitAndStoreTFModelToDisk(
            transformerBase="xlm-roberta-large",
            weightsPath="dummy.weights",
            visualDimensionSpace=512,
            saveNameBase=save_base,
        )

    pkl_path = tmp_path / "mclip-test-Linear-Weights.pkl"
    assert pkl_path.exists()
    with pkl_path.open("rb") as fp:
        weights = pickle.load(fp)

    assert len(weights) == 2
    assert weights[0].shape == (768, 512)
    assert weights[1].shape == (512,)
    assert np.all(weights[0] == 1.0)
    assert np.all(weights[1] == 2.0)
