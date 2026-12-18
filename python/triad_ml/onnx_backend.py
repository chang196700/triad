"""Export and run the same ONNX artifacts on CPU and NVIDIA CUDA."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .encoding import DECK_CARD_SIZE, DECK_CONTEXT_SIZE, HAND_SIZE, POSITION_SIZE, SCHEMA_VERSION
from .models import DEFAULT_RISK_ALPHA, DeckModel, MoveModel

MOVE_FILENAME = "move.onnx"
DECK_FILENAME = "deck.onnx"
MOVE_INPUTS = ("features",)
MOVE_RISK_INPUTS = (*MOVE_INPUTS, "risk_alpha")
DECK_INPUTS = ("own_cards", "opponent_cards", "context")


def _export(
    model: torch.nn.Module,
    path: Path,
    model_kind: str,
    inputs: tuple[torch.Tensor, ...],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
) -> None:
    batch = torch.export.Dim("batch", min=1)
    torch.onnx.export(
        deepcopy(model).cpu().eval(),
        inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        opset_version=18,
        dynamo=True,
        dynamic_shapes=tuple({0: batch} for _ in inputs),
        external_data=False,
        verbose=False,
    )
    exported = onnx.load(path)
    properties = {
        "triad.schema_version": str(SCHEMA_VERSION),
        "triad.model": model_kind,
        "triad.architecture": "ResMLP" if model_kind == "move" else "DeepSets + ResMLP",
        "triad.wdl": "win,draw,loss",
        "triad.action": "slot*9+cell (zero-based)",
    }
    if input_names == MOVE_RISK_INPUTS:
        properties["triad.risk_alpha"] = "draw weight in [0,1]"
        properties["triad.risk_alpha_default"] = str(DEFAULT_RISK_ALPHA)
    onnx.helper.set_model_props(exported, properties)
    onnx.checker.check_model(exported)
    onnx.save(exported, path)


def export_models(move_model: MoveModel, deck_model: DeckModel, directory: str | Path) -> tuple[Path, Path]:
    """Export portable, float32 graphs with a shared dynamic batch dimension."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        move_path = Path(staging) / MOVE_FILENAME
        deck_path = Path(staging) / DECK_FILENAME
        move_inputs = (torch.zeros((2, POSITION_SIZE)),)
        move_names = MOVE_INPUTS
        if move_model.risk_conditioned:
            move_inputs += (torch.full((2, 1), DEFAULT_RISK_ALPHA),)
            move_names = MOVE_RISK_INPUTS
        _export(
            move_model,
            move_path,
            "move",
            move_inputs,
            move_names,
            ("policy_logits", "wdl_logits"),
        )
        _export(
            deck_model,
            deck_path,
            "deck",
            (
                torch.zeros((2, HAND_SIZE, DECK_CARD_SIZE)),
                torch.zeros((2, HAND_SIZE, DECK_CARD_SIZE)),
                torch.zeros((2, DECK_CONTEXT_SIZE)),
            ),
            DECK_INPUTS,
            ("wdl_logits",),
        )
        return move_path.replace(directory / MOVE_FILENAME), deck_path.replace(directory / DECK_FILENAME)


def _float_array(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(value, dtype=np.float32)


def _risk_array(value, batch_size: int) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    alpha = np.asarray(value)
    if alpha.dtype.kind not in "iuf" or not np.isfinite(alpha).all() or (alpha < 0).any() or (alpha > 1).any():
        raise ValueError("risk_alpha must be finite and in [0, 1]")
    if alpha.ndim == 0:
        alpha = np.full((batch_size, 1), alpha, dtype=np.float32)
    elif alpha.shape == (batch_size,):
        alpha = alpha.reshape(batch_size, 1)
    elif alpha.shape != (batch_size, 1):
        raise ValueError("risk_alpha needs one draw weight per position")
    return np.ascontiguousarray(alpha, dtype=np.float32)


class OnnxModels:
    """Run exported move and deck models and return logits as NumPy arrays."""

    def __init__(self, directory: str | Path, device: str = "cpu"):
        directory = Path(directory)
        parsed = torch.device(device)
        if parsed.type == "cpu":
            provider = "CPUExecutionProvider"
            providers = [provider]
        elif parsed.type == "cuda":
            provider = "CUDAExecutionProvider"
            if provider not in ort.get_available_providers():
                raise RuntimeError("CUDA inference requires the cuda extra and a working NVIDIA driver")
            providers = [(provider, {"device_id": parsed.index or 0, "use_tf32": "0"}), "CPUExecutionProvider"]
        else:
            raise ValueError(f"unsupported ONNX device {device!r}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.move_session = self._load(directory / MOVE_FILENAME, "move", options, providers, provider)
        self.move_input_names = tuple(value.name for value in self.move_session.get_inputs())
        if self.move_input_names not in (MOVE_INPUTS, MOVE_RISK_INPUTS):
            raise ValueError(f"incompatible move input signature in {directory / MOVE_FILENAME}")
        self.risk_conditioned = self.move_input_names == MOVE_RISK_INPUTS
        self.deck_session = self._load(directory / DECK_FILENAME, "deck", options, providers, provider)
        self.provider = provider

    @staticmethod
    def _load(path, kind, options, providers, provider):
        session = ort.InferenceSession(path, sess_options=options, providers=providers)
        if session.get_providers()[0] != provider:
            raise RuntimeError(f"could not initialize {provider} for {path}")
        session.disable_fallback()
        metadata = session.get_modelmeta().custom_metadata_map
        if metadata.get("triad.schema_version") != str(SCHEMA_VERSION) or metadata.get("triad.model") != kind:
            raise ValueError(f"incompatible feature schema or model type in {path}")
        return session

    def move_inputs(self, features: torch.Tensor | np.ndarray, risk_alpha=None) -> dict[str, np.ndarray]:
        encoded = _float_array(features)
        if encoded.ndim != 2:
            raise ValueError("move features must have a batch and feature dimension")
        inputs = {"features": encoded}
        if self.risk_conditioned:
            alpha = DEFAULT_RISK_ALPHA if risk_alpha is None else risk_alpha
            inputs["risk_alpha"] = _risk_array(alpha, len(encoded))
        elif risk_alpha is not None:
            _risk_array(risk_alpha, len(encoded))
        return inputs

    def move(self, features: torch.Tensor | np.ndarray, risk_alpha=None) -> tuple[np.ndarray, np.ndarray]:
        policy, wdl = self.move_session.run(None, self.move_inputs(features, risk_alpha))
        return policy, wdl

    def deck(
        self,
        own_cards: torch.Tensor | np.ndarray,
        opponent_cards: torch.Tensor | np.ndarray,
        context: torch.Tensor | np.ndarray,
    ) -> np.ndarray:
        inputs = {
            name: _float_array(value)
            for name, value in zip(DECK_INPUTS, (own_cards, opponent_cards, context), strict=True)
        }
        return self.deck_session.run(None, inputs)[0]
