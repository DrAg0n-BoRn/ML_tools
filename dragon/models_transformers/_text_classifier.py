from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self, cast

import pandas as pd
import torch
from torch import nn

from ..models._base_save_load import _ArchitectureHandlerMixin

from ..keys._keys import MLTaskKeys
from .._core import get_logger

from ._text_data import _TextDatasets


_LOGGER = get_logger("Dragon Text Classifier")
_CHECKPOINT = "distilbert/distilbert-base-uncased"


# transformers dependency
try:
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoTokenizer, DistilBertConfig, DistilBertModel
except ImportError as exc:
    message = "DragonTextClassifier requires Dragon's [transformers] extra."
    _LOGGER.error(message)
    raise ImportError(message) from exc


__all__ = [
    "DragonTextClassifier",
]


class DragonTextClassifier(_ArchitectureHandlerMixin):
    """
    Binary or multiclass classification of one text per example using DistilBERT.
    
    Standalone class compatible with DragonTrainer and DragonTextClassificationInference.

    The classification head learns the labels in the training dataset. The
    encoder is trainable by default. 
    
    A Dragon FinalizedFile contains the trained weights, encoder configuration, and tokenizer for offline inference.
    
    Example:
    
    ```python
    model = DragonTextClassifier(num_classes=1, max_length=64)
    classes = {"negative": 0, "positive": 1}
    dataset = model.make_dataset(pandas_df=df,
                                 text_column="review",
                                 target_column="sentiment", 
                                 class_map=classes)
                                 
    # Use dataset.train_dataset, dataset.validation_dataset and model.kind with DragonTrainer.
    ```
    """
    def __init__(self,
                 num_classes: int,
                 *,
                 weights: str | Path | None = None,
                 max_length: int = 128,
                 freeze_backbone: bool = False,
                 _architecture: dict[str, Any] | None = None):
        """
        Args:
            num_classes (int):
                Number of output logits. Use 1 for binary classification or the
                number of classes for multiclass classification.
            weights (str | Path | None):
                Local DistilBERT checkpoint directory containing the configuration,
                fast tokenizer, and safetensors weights. By default, Hugging Face
                loads distilbert/distilbert-base-uncased from its cache or the Hub.
            max_length (int):
                Number of tokens per example, including the classification and
                separator tokens. Longer texts are truncated and shorter texts
                are padded on the right. Must leave room for at least one text
                token and fit the encoder's position limit.
            freeze_backbone (bool):
                If True, train only the classification head. Defaults to False.
            _architecture (dict | None):
                Used internally by Dragon's architecture and finalized-file loaders.
                They supply the saved encoder configuration and tokenizer here to
                reconstruct the model offline. Omit when creating a model for training.
        """
        super().__init__()

        if type(num_classes) is not int or num_classes < 1:
            message = "num_classes must be a positive integer."
            _LOGGER.error(message)
            raise ValueError(message)
        if type(max_length) is not int or max_length < 3:
            message = "max_length must allow at least 3 tokens (CLS, text and SEP)."
            _LOGGER.error(message)
            raise ValueError(message)
        if weights is not None and _architecture is not None:
            message = "Pass either a pretrained checkpoint or a saved architecture."
            _LOGGER.error(message)
            raise ValueError(message)

        local_only = weights is not None
        source = _CHECKPOINT if weights is None else str(Path(weights).expanduser().resolve())
        tokenizer = None
        if _architecture is None:
            if local_only and not Path(source).is_dir():
                message = f"Expected a local Transformers checkpoint directory, got '{weights}'."
                _LOGGER.error(message)
                raise ValueError(message)

            try:
                config = AutoConfig.from_pretrained(source, local_files_only=local_only, trust_remote_code=False)
            except Exception as exc:
                _LOGGER.error(f"Could not load the model configuration from '{source}': {exc}")
                raise
            if not isinstance(config, DistilBertConfig):
                message = f"Expected a DistilBERT checkpoint, got '{config.model_type}'."
                _LOGGER.error(message)
                raise ValueError(message)

            try:
                tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, local_files_only=local_only,
                                                          trust_remote_code=False)
            except Exception as exc:
                _LOGGER.error(f"Could not load the tokenizer from '{source}': {exc}")
                raise
            if not tokenizer.is_fast or None in (tokenizer.pad_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id):
                message = "DistilBERT requires a fast tokenizer with PAD, CLS, and SEP tokens."
                _LOGGER.error(message)
                raise ValueError(message)
            self._tokenizer = tokenizer.backend_tokenizer
        else:
            if (not isinstance(_architecture, dict)
                    or not isinstance(_architecture.get("backbone"), dict)
                    or not isinstance(_architecture.get("tokenizer_json"), str)):
                message = "The saved text classifier requires a backbone configuration and tokenizer JSON."
                _LOGGER.error(message)
                raise ValueError(message)
            try:
                config = DistilBertConfig.from_dict(_architecture["backbone"])
                self._tokenizer = Tokenizer.from_str(_architecture["tokenizer_json"])
            except Exception as exc:
                _LOGGER.error(f"Could not restore the saved DistilBERT configuration or tokenizer: {exc}")
                raise

        special_count = self._tokenizer.num_special_tokens_to_add(False)
        if not special_count < max_length <= config.max_position_embeddings:
            message = (f"max_length must be between {special_count + 1} and {config.max_position_embeddings} "
                       f"for this tokenizer and encoder, got {max_length}.")
            _LOGGER.error(message)
            raise ValueError(message)

        if tokenizer is not None:
            self._tokenizer.enable_truncation(max_length=max_length, direction=tokenizer.truncation_side)
            self._tokenizer.enable_padding(length=max_length, direction="right",
                                           pad_id=tokenizer.pad_token_id, pad_token=tokenizer.pad_token)
            empty = self._tokenizer.encode("")
            special_ids = [idx for idx, attend in zip(empty.ids, empty.attention_mask) if attend]
            if (not special_ids or special_ids[0] != tokenizer.cls_token_id
                    or special_ids[-1] != tokenizer.sep_token_id or tokenizer.sep_token_id == tokenizer.pad_token_id):
                message = "The tokenizer must enclose each text in classification and separator tokens."
                _LOGGER.error(message)
                raise ValueError(message)

        padding = self._tokenizer.padding
        truncation = self._tokenizer.truncation
        if (not padding or padding["length"] != max_length or padding["direction"] != "right"
                or not truncation or truncation["max_length"] != max_length):
            message = "The tokenizer's padding and truncation must match max_length."
            _LOGGER.error(message)
            raise ValueError(message)
        if padding["pad_id"] != config.pad_token_id:
            message = "The tokenizer and DistilBERT checkpoint must use the same padding ID."
            _LOGGER.error(message)
            raise ValueError(message)
        vocabulary = self._tokenizer.get_vocab()
        if not vocabulary or max(vocabulary.values()) >= config.vocab_size:
            message = "The tokenizer needs a nonempty vocabulary with IDs inside the encoder's embedding table."
            _LOGGER.error(message)
            raise ValueError(message)

        if _architecture is None:
            try:
                loaded = DistilBertModel.from_pretrained(
                    source, config=config, local_files_only=local_only, use_safetensors=True,
                    dtype=torch.float32, output_loading_info=True,
                )
            except Exception as exc:
                _LOGGER.error(f"Could not load DistilBERT weights from '{source}': {exc}")
                raise
            # Transformers also returns a loading report when output_loading_info is enabled.
            self.backbone, loading = cast(tuple[DistilBertModel, dict[str, Any]], loaded)
            # A checkpoint may include a task head in addition to the encoder.
            for key in ("missing_keys", "mismatched_keys", "error_msgs"):
                if loading.get(key):
                    message = f"Incomplete DistilBERT backbone ({key}): {loading[key]}"
                    _LOGGER.error(message)
                    raise ValueError(message)
        else:
            try:
                self.backbone = DistilBertModel(config)
            except (ValueError, TypeError, RuntimeError) as exc:
                _LOGGER.error(f"Could not reconstruct the saved DistilBERT encoder: {exc}")
                raise

        self.pad_token_id = padding["pad_id"]
        self.max_length = max_length
        self.num_classes = num_classes
        self.backbone.requires_grad_(not freeze_backbone)
        self.head = nn.Sequential(
            nn.Linear(config.dim, config.dim),
            nn.ReLU(),
            nn.Dropout(config.seq_classif_dropout),
            nn.Linear(config.dim, num_classes),
        )
        self.train(self.training)

    @property
    def kind(self) -> str:
        """Classification task to pass to DragonTrainer for this output head."""
        return MLTaskKeys.BINARY_CLASSIFICATION if self.num_classes == 1 else MLTaskKeys.MULTICLASS_CLASSIFICATION

    def _tokenize(self, texts: str | Sequence[str]) -> torch.Tensor:
        """
        Encode one text or a batch using the model's tokenizer.

        Args:
            texts (str | Sequence[str]): One string per example.

        Returns:
            torch.Tensor: CPU int64 token IDs of shape (batch_size, max_length).
        """
        if isinstance(texts, str):
            texts = [texts]
        if (not isinstance(texts, Sequence) or isinstance(texts, (bytes, bytearray))
                or not all(isinstance(text, str) for text in texts)):
            message = "texts must be a string or a sequence of strings."
            _LOGGER.error(message)
            raise TypeError(message)
        # Bound temporary tokenizer allocations even when encoding a complete DataFrame.
        batch_size = 1024
        input_ids = torch.empty((len(texts), self.max_length), dtype=torch.long)
        for start in range(0, len(texts), batch_size):
            encodings = self._tokenizer.encode_batch(list(texts[start:start + batch_size]))
            input_ids[start:start + batch_size] = torch.tensor([encoding.ids for encoding in encodings], dtype=torch.long)
        return input_ids

    def make_dataset(self,
                     pandas_df: pd.DataFrame,
                     text_column: str,
                     target_column: str,
                     class_map: dict[str, int],
                     validation_size: float | None = 0.2,
                     test_size: float | None = 0.1,
                     random_state: int = 42,
                     stratify: bool = True,
                     verbose: int = 2) -> _TextDatasets:
        """
        Prepare training, validation and test datasets from a labeled DataFrame.

        Both fractions refer to the original row count and round up independently.
        Test rows are selected first, then validation rows. At least one training
        row must remain. With both splits disabled, training retains the input order.

        Args:
            pandas_df (pd.DataFrame): Nonempty frame with unique, single-level column
                names. Extra columns are ignored.
            text_column (str): Column containing one non-blank string per row.
            target_column (str): Column of raw class names or integer IDs from class_map (mapping will be applied internally).
            class_map (dict[str, int]): Names mapped to consecutive IDs starting at zero.
                A single binary logit requires two classes. Otherwise supply one class per logit.
            validation_size (float | None): Validation fraction. Use None or zero to disable.
            test_size (float | None): Test fraction. Use None or zero to disable.
            random_state (int): Seed for reproducible row selection.
            stratify (bool): Preserve class proportions as closely as possible. Raises if an enabled split
                cannot represent every observed class.
            verbose (int): Warn about ignored columns at level 1 and report split sizes at level 2.

        Returns:
            NamedTuple: A named tuple with train_dataset, validation_dataset and test_dataset.
                Each dataset yields (token IDs, class ID) and exposes the original row positions in .indices and pandas index labels in .row_index. Disabled
                splits are empty datasets. DragonTrainer.fit() needs nonempty validation.

        Example:
        ```python
        train, validation, test = model.make_dataset(
            df, "review", "sentiment", {"negative": 0, "positive": 1},
            validation_size=0.2, test_size=0.3, stratify=True
        )
        ```
        """
        return _TextDatasets.from_dataframe(
            pandas_df=pandas_df, text_column=text_column, target_column=target_column,
            class_map=class_map, validation_size=validation_size, test_size=test_size,
            random_state=random_state, stratify=stratify, verbose=verbose,
            tokenize=self._tokenize, num_classes=self.num_classes, vocab_size=self.backbone.config.vocab_size
        )

    def train(self, mode: bool = True) -> Self:
        """Disable encoder dropout when all backbone parameters are frozen."""
        super().train(mode)
        if mode and not any(parameter.requires_grad for parameter in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Compute class logits from the classification token, ignoring trailing padding.

        Args:
            input_ids (torch.Tensor): Integer token IDs of shape (batch_size, sequence_length).

        Returns:
            torch.Tensor: Raw logits of shape (batch_size, num_classes).
        """
        if not isinstance(input_ids, torch.Tensor) or input_ids.dtype not in (torch.int32, torch.int64):
            message = ("DistilBERT expects an int32 or int64 tensor of token IDs. For raw text, "
                       "use model.make_dataset() for training or handler.predict_text() for inference.")
            _LOGGER.error(message)
            raise TypeError(message)
        if input_ids.ndim != 2 or not 1 <= input_ids.shape[1] <= self.max_length:
            message = f"Expected (batch, tokens) IDs with 1 to {self.max_length} positions."
            _LOGGER.error(message)
            raise ValueError(message)
        if input_ids.shape[0] == 0:
            return self.head(next(self.head.parameters()).new_empty((0, self.backbone.config.dim)))
        # A literal PAD token in the text is attended. The final SEP distinguishes it from right padding.
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        lengths = torch.where(input_ids != self.pad_token_id, positions + 1, 0).amax(dim=1, keepdim=True)
        result = self.backbone(input_ids=input_ids, attention_mask=positions < lengths, return_dict=True)
        return self.head(result.last_hidden_state[:, 0])

    def get_architecture_config(self) -> dict[str, Any]:
        """Include the vocabulary, normalization, special tokens, padding and truncation rules."""
        config = self.backbone.config.to_dict()
        config.pop("_name_or_path", None)
        return {
            "num_classes": self.num_classes,
            "max_length": self.max_length,
            "freeze_backbone": not any(parameter.requires_grad for parameter in self.backbone.parameters()),
            "_architecture": {"backbone": config, "tokenizer_json": self._tokenizer.to_str()},
        }

    @classmethod
    def _prepare_config_for_load(cls, config: dict[str, Any]) -> dict[str, Any]:
        """Require the embedded configuration and tokenizer for offline reconstruction."""
        if not isinstance(config.get("_architecture"), dict):
            message = "The saved text classifier is missing its backbone or tokenizer configuration."
            _LOGGER.error(message)
            raise ValueError(message)
        return config

    def _get_finetune_components(self) -> dict[str, nn.Module]:
        """Expose the encoder and classification head to DragonFinetuner."""
        return {"backbone": self.backbone, "head": self.head}
