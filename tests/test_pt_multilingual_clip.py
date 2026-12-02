import importlib
import sys
import types
from unittest.mock import patch


def _build_stub_modules():
    class _FakeTensor:
        def __init__(self, data):
            self.data = data

        def unsqueeze(self, dim):
            assert dim == 2
            return _FakeTensor([[[v] for v in row] for row in self.data])

        def __mul__(self, other):
            return _FakeTensor(
                [
                    [
                        [x * m[0] for x in token_vec]
                        for token_vec, m in zip(seq, mask_seq)
                    ]
                    for seq, mask_seq in zip(self.data, other.data)
                ]
            )

        def sum(self, dim):
            assert dim == 1
            if isinstance(self.data[0][0], list):
                dim_size = len(self.data[0][0])
                return _FakeTensor(
                    [
                        [sum(tok[d] for tok in seq) for d in range(dim_size)]
                        for seq in self.data
                    ]
                )
            return _FakeTensor([sum(row) for row in self.data])

        def __getitem__(self, item):
            assert item == (slice(None), None)
            return _FakeTensor([[v] for v in self.data])

        def __truediv__(self, other):
            return _FakeTensor(
                [[x / d[0] for x in row] for row, d in zip(self.data, other.data)]
            )

        @property
        def shape(self):
            if not self.data:
                return (0,)
            if isinstance(self.data[0], list):
                return (len(self.data), len(self.data[0]))
            return (len(self.data),)

    class _FakeLinear:
        def __init__(self, in_features, out_features):
            self.in_features = in_features
            self.out_features = out_features

        def __call__(self, x):
            return _FakeTensor([[0.0] * self.out_features for _ in x.data])

    fake_torch = types.ModuleType("torch")
    fake_torch.nn = types.SimpleNamespace(Linear=_FakeLinear)

    class _FakePretrainedConfig:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

    class _FakePreTrainedModel:
        def __init__(self, config, *args, **kwargs):
            self.config = config

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return object()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.PretrainedConfig = _FakePretrainedConfig
    fake_transformers.PreTrainedModel = _FakePreTrainedModel
    fake_transformers.AutoModel = _FakeAutoModel

    return fake_torch, fake_transformers, _FakeTensor


def _load_pt_module():
    try:
        import torch
        import transformers  # noqa: F401
    except ImportError:
        fake_torch, fake_transformers, fake_tensor_cls = _build_stub_modules()
        with patch.dict(
            sys.modules,
            {"torch": fake_torch, "transformers": fake_transformers},
        ):
            sys.modules.pop("multilingual_clip.Config_MCLIP", None)
            sys.modules.pop("multilingual_clip.pt_multilingual_clip", None)
            module = importlib.import_module("multilingual_clip.pt_multilingual_clip")
            return module, fake_tensor_cls
    else:
        module = importlib.import_module("multilingual_clip.pt_multilingual_clip")
        return module, torch.tensor


def test_forward_truncates_sequences_exceeding_max_length():
    pt_module, tensor_factory = _load_pt_module()

    config = pt_module.Config_MCLIP.MCLIPConfig(
        modelBase="stub-model", transformerDimSize=4, imageDimSize=3
    )
    with patch.object(
        pt_module.transformers.AutoModel, "from_pretrained", return_value=object()
    ):
        model = pt_module.MultilingualCLIP(config)

    max_len = 512
    long_seq_len = 514

    class _FakeTransformer:
        def __call__(self, input_ids, attention_mask):
            seq_len = input_ids.shape[1]
            if seq_len > max_len:
                raise IndexError(
                    f"Sequence length {seq_len} exceeds maximum length {max_len}"
                )
            embs = tensor_factory([[[1.0] * 4 for _ in range(seq_len)]])
            return (embs,)

    model.transformer = _FakeTransformer()

    recorded_calls = []

    def fake_tokenizer(txt, **kwargs):
        recorded_calls.append(kwargs)
        seq_len = max_len if kwargs.get("truncation") else long_seq_len
        return {
            "input_ids": tensor_factory([[1] * seq_len]),
            "attention_mask": tensor_factory([[1] * seq_len]),
        }

    long_text = ["word " * 600]
    output = model.forward(long_text, fake_tokenizer)

    assert len(recorded_calls) == 1
    assert recorded_calls[0].get("truncation") is True
    assert tuple(output.shape) == (1, 3)
