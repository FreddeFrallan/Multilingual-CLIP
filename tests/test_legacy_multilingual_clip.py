import importlib
import pickle
import sys
import types
from unittest.mock import patch

import numpy as np


def _build_stub_modules():
    class _FakeTensor:
        def __init__(self, array):
            if isinstance(array, _FakeTensor):
                array = array._array
            self._array = np.asarray(array)

        def float(self):
            return _FakeTensor(self._array.astype(np.float32))

        def t(self):
            return _FakeTensor(self._array.T)

        @property
        def shape(self):
            return self._array.shape

    class _FakeParameter(_FakeTensor):
        pass

    class _FakeModule:
        def __init__(self):
            pass

    class _FakeLinear:
        def __init__(self, in_features, out_features):
            self.in_features = in_features
            self.out_features = out_features
            self.weight = _FakeParameter(np.zeros((out_features, in_features)))
            self.bias = _FakeParameter(np.zeros((out_features,)))

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(
        Module=_FakeModule,
        Linear=_FakeLinear,
        Parameter=_FakeParameter,
    )
    fake_torch.tensor = lambda data: _FakeTensor(data)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()
    )
    fake_transformers.AutoModel = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: object()
    )

    return fake_torch, fake_transformers


def _load_legacy_module():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        fake_torch, fake_transformers = _build_stub_modules()
        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "transformers": fake_transformers},
        ):
            sys.modules.pop("multilingual_clip.legacy_multilingual_clip", None)
            return importlib.import_module(
                "multilingual_clip.legacy_multilingual_clip"
            )
    else:
        return importlib.import_module("multilingual_clip.legacy_multilingual_clip")


def _write_head_weights(path, in_features, out_features):
    weights = [
        np.zeros((in_features, out_features), dtype=np.float32),
        np.zeros((out_features,), dtype=np.float32),
    ]
    with open(path, "wb") as fp:
        pickle.dump(weights, fp)


def test_vit_b_config_and_clip_head_out_features(tmp_path):
    legacy_module = _load_legacy_module()

    vit_config = legacy_module.AVAILABLE_MODELS["M-BERT-Base-ViT-B"]
    assert vit_config.get("out_features") == 512

    head_file = tmp_path / vit_config["head_name"]
    _write_head_weights(head_file, in_features=768, out_features=512)

    with (
        patch.object(
            legacy_module.transformers.AutoTokenizer,
            "from_pretrained",
            return_value=object(),
        ),
        patch.object(
            legacy_module.transformers.AutoModel,
            "from_pretrained",
            return_value=object(),
        ),
    ):
        model = legacy_module.MultilingualClip(
            **vit_config, weights_dir=f"{tmp_path}/"
        )

    assert model.clip_head.in_features == 768
    assert model.clip_head.out_features == 512
    assert tuple(model.clip_head.weight.shape) == (512, 768)
    assert tuple(model.clip_head.bias.shape) == (512,)


def test_load_head_syncs_clip_head_dimensions_when_omitted(tmp_path):
    legacy_module = _load_legacy_module()

    head_name = "custom-vit.pkl"
    _write_head_weights(tmp_path / head_name, in_features=768, out_features=512)

    with (
        patch.object(
            legacy_module.transformers.AutoTokenizer,
            "from_pretrained",
            return_value=object(),
        ),
        patch.object(
            legacy_module.transformers.AutoModel,
            "from_pretrained",
            return_value=object(),
        ),
    ):
        model = legacy_module.MultilingualClip(
            model_name="M-CLIP/M-BERT-Base-ViT-B",
            tokenizer_name="M-CLIP/M-BERT-Base-ViT-B",
            head_name=head_name,
            weights_dir=f"{tmp_path}/",
        )

    assert model.clip_head.in_features == 768
    assert model.clip_head.out_features == 512
    assert tuple(model.clip_head.weight.shape) == (512, 768)
    assert tuple(model.clip_head.bias.shape) == (512,)
