import re
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import outlines
from outlines.models.mlxlm import MLXLM
from outlines.types import Regex

try:
    import mlx_lm
    import mlx.core as mx

    HAS_MLX = mx.metal.is_available()
except ImportError:
    HAS_MLX = False


TEST_MODEL = "mlx-community/SmolLM-135M-Instruct-4bit"


@pytest.fixture(scope="session")
def model():
    model, tokenizer = mlx_lm.load(TEST_MODEL)
    return outlines.from_mlxlm(model, tokenizer)


@pytest.mark.skipif(not HAS_MLX, reason="MLX tests require Apple Silicon")
def test_mlxlm_batch_output_type(model):
    result = model.batch(
        ["Respond with one digit.", "Respond with one digit."],
        Regex(r"[0-9]"),
    )
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(re.fullmatch(r"[0-9]", item) for item in result)


def test_mlxlm_batch_output_type_forwards_to_batch_generate():
    model = object.__new__(MLXLM)
    model.model = MagicMock()
    model.mlx_tokenizer = MagicMock()
    model.mlx_tokenizer.bos_token = None
    model.mlx_tokenizer.encode.side_effect = [[1], [2]]
    model.type_adapter = MagicMock()
    model.type_adapter.format_input.side_effect = lambda item: item
    model.type_adapter.format_output_type.side_effect = [
        ["processor-1"],
        ["processor-2"],
    ]

    fake_batch_generate = MagicMock(
        return_value=SimpleNamespace(texts=["1", "2"])
    )
    fake_module = ModuleType("mlx_lm")
    fake_module.batch_generate = fake_batch_generate

    with patch.dict("sys.modules", {"mlx_lm": fake_module}):
        result = model.generate_batch(
            ["prompt-1", "prompt-2"],
            output_type=MagicMock(),
            max_tokens=5,
        )

    assert result == ["1", "2"]
    assert model.type_adapter.format_output_type.call_count == 2
    fake_batch_generate.assert_called_once_with(
        model.model,
        model.mlx_tokenizer,
        [[1], [2]],
        logits_processors=[["processor-1"], ["processor-2"]],
        max_tokens=5,
    )
