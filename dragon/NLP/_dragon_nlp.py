from collections.abc import Generator
from numbers import Integral
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
import polars as pl
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from ..schema import DragonEmbedding
from ..serde import deserialize_object, serialize_object_filename

from .._core import get_logger
from .._helpers._filenames import _validate_filename
from ..IO import save_json, save_list_strings

from ._embedding_source import (
    embedding_directory,
    hub_revision,
    model_origin,
    normalize_embedding_model,
)
from ._state_validation import _fitted_text_widths, _statistic_names, validate_saved_state

_LOGGER = get_logger("NLP Embedder")


# Main dependency
try:
    from sentence_transformers import SentenceTransformer

    from ._embedding_fingerprint import embedding_fingerprint
except ImportError:
    _LOGGER.error("NLP dependencies missing. Install them using the extra 'dragon-ml-toolbox[nlp]'.")
    raise


__all__ = [
    "DragonNLP"
]


class DragonNLP:
    """
    Transforms raw text columns into tabular numerical format suitable for machine learning.
    
    This pipeline performs:
    1. Statistical Feature Extraction (lengths, word counts, punctuation).
    2. TF-IDF (Bag-of-Words) vectorization.
    3. TruncatedSVD (compact features learned from TF-IDF term weights).
    4. Dense NLP Embeddings (Semantic context via sentence-transformers).
    
    ### Note:
    
    - Output contains only generated float32 features and preserves pandas indexes.
    - Input columns and feature order are learned once per successful fit.
    - Additional inference columns are ignored; missing required columns fail. 
    - A failed refit leaves the previously fitted artifacts intact.
    - The encoder can truncate long text at its token limit (`max_seq_length`).
      Statistics and TF-IDF still use the full text.
    - get_embedding_metadata() describes the fitted features for FeatureSchema.
      DragonDataset uses this metadata to skip already standardized columns.

    ### Example:
    
    ```python
    from dragon.schema import finalize_feature_schema

    nlp = DragonNLP(text_columns=["review"], embedding_model=Path("models/encoder.zip"))
    nlp.initialize_embedding_model()
    features = nlp.fit_transform(train_df, batch_size=64)
    schema = finalize_feature_schema(features, None, embedding_features=nlp.get_embedding_metadata())
    nlp.save(directory="results")

    # Use a local copy of the same model on another machine.
    restored = DragonNLP.load("results/dragon_nlp.joblib",
                                embedding_model=Path("models/encoder"),
                                initialize_embeddings=True)
    test_features = restored.transform(test_df, batch_size=8)
    ```
    """
    def __init__(self,
                 text_columns: Union[list[str], tuple[str, ...], None],
                 embedding_model: Union[str, Path] = "all-MiniLM-L6-v2",
                 svd_components: int = 30,
                 strategy: Literal["concat", "independent"] = "concat",
                 scale_statistics: bool = True,
                 random_state: Optional[int] = 42,
                 empty_vocabulary: Literal["skip", "raise"] = "raise",
                 max_features: Optional[int] = 10000,
                 tfidf_dtype: Literal["float32", "float64"] = "float32"):
        """
        Initializes the NLP Vectorizer pipeline.
        
        Args:
            text_columns (list[str] | tuple[str, ...] | None): Explicit ordered columns, or None to discover all String columns during fitting.
            embedding_model (str | Path): Hugging Face model ID such as 'all-MiniLM-L6-v2'
                or 'BAAI/bge-large-en-v1.5', a local model directory, or a trusted ZIP
                containing one complete model. All sources require a SentenceTransformer
                modules.json file. Pass a Path for an unambiguously local source.
                Call initialize_embedding_model() before fitting.
            svd_components (int): Maximum number of lexical features per text group,
                from 1 to 100 inclusive. For two or more fitted terms,
                the SVD width is the smallest of this limit, the training row count,
                and the vocabulary size minus one. A one-term vocabulary yields its
                single TF-IDF column. Empty vocabularies follow empty_vocabulary.
            strategy (str): 'concat' to join all text columns into one before processing, or 'independent' to process each column separately.
            scale_statistics (bool): If True, standardize counts in DragonNLP. If
                False, return raw counts and mark them for scaling by DragonDataset
                when feature_scaler="fit".
            random_state (int | None): Random state for reproducible results.
            empty_vocabulary (str): 'skip' to ignore empty vocabulary, 'raise' to raise an error.
            max_features (int | None): Optional positive TF-IDF vocabulary limit.
            tfidf_dtype (str): Internal TF-IDF/SVD computation dtype. Generated output
                features always use float32, including when computation uses float64.
            
        ### Note:
        
        - With 'concat', the SVD limit applies once to the combined text. With
          'independent', it applies separately to each selected text column.
        - With 'concat', all columns in a row share the encoder's token limit.
          A long first column can leave no room for later columns in the embedding.
        - With 'independent', each column gets its own token limit. Text is
          converted to Python lists one column at a time to reduce peak memory
          use, although the final output contains more features.
        """
        # Validate the original argument before converting it.
        if text_columns is not None:
            self._validate_columns(text_columns)

        self._text_columns = None if text_columns is None else tuple(text_columns)
        self.embedding_model = normalize_embedding_model(embedding_model)
        self.svd_components = svd_components
        self.strategy = strategy
        self._scale_statistics = scale_statistics
        self.random_state = random_state
        self._empty_vocabulary = empty_vocabulary
        self._max_features = max_features
        self.tfidf_dtype = tfidf_dtype
        self._validate_config()

        self._tf_idf_vectorizers = {}
        self._svd_transformers = {}
        self._statistics_scaler = None
        self._embedding_model = None
        self._initialized_source = None
        self._encoder_metadata = {}
        self._fitted_state = None
        self._is_fitted = False
    
    @staticmethod
    def _positive_integer(name, value, allow_none=False):
        if allow_none and value is None:
            return
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            suffix = " or None" if allow_none else ""
            _LOGGER.error(f"{name} must be a positive integer{suffix}. Got: {value}")
            raise ValueError()

    @staticmethod
    def _validate_svd_components(value):
        if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= int(value) <= 100:
            _LOGGER.error(f"svd_components must be an integer from 1 to 100 inclusive. Got: {value!r}.")
            raise ValueError()

    @staticmethod
    def _validate_columns(columns):
        if not isinstance(columns, (list, tuple)):
            _LOGGER.error("text_columns must be a list or tuple of names.")
            raise ValueError()
        if not columns or any(not isinstance(c, str) or not c.strip() for c in columns):
            _LOGGER.error("text_columns must contain at least one nonempty string name.")
            raise ValueError()
        if len(set(columns)) != len(columns):
            _LOGGER.error("text_columns must contain unique names.")
            raise ValueError()

    def _validate_config(self):
        if self._text_columns is not None:
            self._validate_columns(self._text_columns)
        if self.strategy not in ("concat", "independent"):
            _LOGGER.error("strategy must be 'concat' or 'independent'.")
            raise ValueError()
        if self._empty_vocabulary not in ("skip", "raise"):
            _LOGGER.error("empty_vocabulary must be 'skip' or 'raise'.")
            raise ValueError()
        if self.tfidf_dtype not in ("float32", "float64"):
            _LOGGER.error("tfidf_dtype must be 'float32' or 'float64'.")
            raise ValueError()
        self._validate_svd_components(self.svd_components)
        self._positive_integer("max_features", self._max_features, allow_none=True)
        if self.random_state is not None and (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or not 0 <= self.random_state < 2**32
        ):
            _LOGGER.error("random_state must be None or an integer in [0, 2**32).")
            raise ValueError()
        if not isinstance(self._scale_statistics, bool):
            _LOGGER.error("scale_statistics must be a boolean.")
            raise ValueError()
    
    def _config(self):
        return {
            "text_columns": list(self._text_columns) if self._text_columns is not None else None,
            "embedding_model": self.embedding_model,
            "svd_components": int(self.svd_components),
            "strategy": self.strategy,
            "scale_statistics": self._scale_statistics,
            "random_state": None if self.random_state is None else int(self.random_state),
            "empty_vocabulary": self._empty_vocabulary,
            "max_features": None if self._max_features is None else int(self._max_features),
            "tfidf_dtype": self.tfidf_dtype
        }
    
    def initialize_embedding_model(self, device: str = "cpu") -> None:
        """
        Load the configured encoder and verify its identity against any fitted state.

        Local directories and ZIP archives load offline. ZIPs can contain the model
        at the root or in a subdirectory. They are extracted temporarily and limited
        to 10,000 entries, 32 GiB uncompressed and a 4 MiB modules.json.
        Use trusted models only.
        
        Plain Transformers checkpoints without modules.json raise ValueError.

        The fingerprint covers model settings, tokenizer, prompts, weights and buffers.
        It is computed once per initialization. An incompatible encoder raises
        ValueError before replacing the current encoder.

        Args:
            device (str): Device to load the embedding model on ('cpu', 'cuda', 'mps').
        """
        source = normalize_embedding_model(self.embedding_model)
        fitted = self._fitted_state["artifacts"] if self._fitted_state is not None else None
        _LOGGER.info(f"Loading SentenceTransformer model: {source} on {device}")
        try:
            with embedding_directory(source) as directory:
                if directory is None:
                    repo = source if "/" in source else f"sentence-transformers/{source}"
                    revision = None
                    if fitted is not None and fitted["embedding_model_repo_id"] == repo:
                        revision = fitted["embedding_model_revision"]
                    revision = hub_revision(repo, revision)
                    model = SentenceTransformer(repo, device=device, revision=revision, trust_remote_code=False)
                else:
                    repo, revision = model_origin(directory)
                    if repo is None and fitted is not None:
                        repo, revision = fitted["embedding_model_repo_id"], fitted["embedding_model_revision"]
                    model = SentenceTransformer(str(directory), device=device,
                                                local_files_only=True, trust_remote_code=False)
                    # SentenceTransformer applies this override only when given the Hub ID.
                    if repo in ("hkunlp/instructor-base", "hkunlp/instructor-large", "hkunlp/instructor-xl"):
                        model.set_pooling_include_prompt(False)
                fingerprint = embedding_fingerprint(model)
                max_seq_length = model.max_seq_length
        except Exception as e:
            _LOGGER.error(f"Error loading SentenceTransformer model '{source}': {e}")
            raise

        if fitted is not None and fingerprint != fitted["embedding_model_fingerprint"]:
            message = (f"Embedding model fingerprint mismatch for '{source}'. "
                       "Use the encoder used during fitting or fit a new DragonNLP instance.")
            _LOGGER.error(message)
            raise ValueError(message)

        self.embedding_model = source
        self._initialized_source = source
        self._embedding_model = model
        self._encoder_metadata = {
            "embedding_model_fingerprint": fingerprint,
            "embedding_model_repo_id": repo,
            "embedding_model_revision": revision,
            "max_seq_length": (
                int(max_seq_length) if isinstance(max_seq_length, Integral) and max_seq_length > 0 else None
            ),
        }
        if self._fitted_state is not None:
            # Only a verified override becomes the default for subsequent saves.
            self._fitted_state["config"]["embedding_model"] = source
            self._fitted_state["artifacts"].update(self._encoder_metadata)

    def _require_embedding_model(self):
        if self._embedding_model is None:
            _LOGGER.error(
                "Embedding model is not initialized. Call initialize_embedding_model() before fitting or transforming nonempty data."
            )
            raise RuntimeError()
        if self._initialized_source != self.embedding_model:
            _LOGGER.error("embedding_model changed. Call initialize_embedding_model() before fitting or transforming.")
            raise ValueError()
        return self._embedding_model
    
    def _require_fitted(self):
        if not self._is_fitted or self._fitted_state is None:
            _LOGGER.error("DragonNLP is not fitted. Call fit_transform() first.")
            raise RuntimeError()
        return self._fitted_state
    
    def _prepare_text_frame(self, df, columns=None):
        """Select and normalize only the requested fields, in their fixed order."""
        if not isinstance(df, (pd.DataFrame, pl.DataFrame)):
            _LOGGER.error("df must be a pandas or Polars DataFrame.")
            raise TypeError()
        
        is_pandas = isinstance(df, pd.DataFrame)
        
        if is_pandas and not df.columns.is_unique:
            _LOGGER.error("Input pandas DataFrame column names must be unique.")
            raise ValueError()
        
        columns = self._text_columns if columns is None else tuple(columns)
        
        if is_pandas and columns is None and any(not isinstance(c, str) for c in df.columns):
            _LOGGER.error("Automatic text-column selection requires string column names.")
            raise TypeError()
        
        if columns is not None:
            self._validate_columns(columns)
            missing = [c for c in columns if c not in df.columns]
            if missing:
                _LOGGER.error(f"Missing required text columns: {missing}.")
                raise ValueError()
            
        # Avoid converting unrelated pandas object columns during inference.
        if isinstance(df, pd.DataFrame):
            selected = df.loc[:, list(columns)] if columns is not None else df
            pl_df = pl.from_pandas(selected)
        else:
            pl_df = df
        if columns is None:
            columns = tuple(c for c, dtype in pl_df.schema.items() if dtype == pl.String)
            if not columns:
                _LOGGER.error("No string columns found in the DataFrame. Provide text_columns explicitly.")
                raise ValueError()
            
        self._validate_columns(columns)
        normalized = {}
        for name in columns:
            # Some Polars Series methods internally use the Series name as an
            # expression selector. A safe temporary name prevents regex names
            # such as '^text$' from being interpreted as selectors.
            values = pl_df.get_column(name).alias("__dragon_text")
            string_type = values.dtype.base_type() in (pl.String, pl.Null, pl.Categorical, pl.Enum)
            if not string_type and values.null_count() != len(values):
                _LOGGER.error(f"Text column {name!r} has dtype {values.dtype}. Convert non-null values to strings explicitly.")
                raise TypeError()
            normalized[name] = values.cast(pl.String).fill_null("").alias(name)
            
        return is_pandas, pl.DataFrame(normalized)

    @staticmethod
    def _iter_text_groups(text_df: pl.DataFrame, strategy: str) -> Generator[tuple[str, list[str]], None, None]:
        """Materialize only the current text group, preserving column and row order."""
        if strategy == "concat":
            yield "concat_text", text_df.select(
                pl.concat_str(pl.all(), separator=" ").alias("text")
            ).get_column("text").to_list()
        else:
            for column in text_df.iter_columns():
                yield column.name, column.to_list()
    
    def _extract_statistical_features(self, text_df: pl.DataFrame) -> pl.DataFrame:
        """
        Internal helper to calculate fast statistical features (character counts, 
        word counts, punctuation ratios, etc.) for the target text columns.
        """
        features = []
        for name in text_df.columns:
            values = text_df.get_column(name).alias("__dragon_text")
            features.extend([
                values.str.len_chars().alias(f"{name}_char_count"),
                values.str.count_matches(r"\w+").alias(f"{name}_word_count"),
                values.str.count_matches(r"[^\w\s]").alias(f"{name}_punct_count"),
            ])
        return pl.DataFrame(features)
    
    @staticmethod
    def _float32_frame(values, names):
        """Normalize an output block before assembly, including overflow checks."""
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(values).astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            _LOGGER.error("Generated features contain non-finite values after float32 conversion.")
            raise ValueError()
        return pl.DataFrame(values, schema=names, orient="row")

    @staticmethod
    def _scale_statistical_features(statistics, scaler, *, fit=False):
        """Scale only the statistics block, preserving names and column order.

        A fresh scaler is fitted locally during fit_transform. Inference always
        reuses the committed scaler; its result is independent of batch size or
        the other rows in an inference batch. None preserves unscaled counts,
        represented as float32 along with all other generated features.
        """
        if scaler is None:
            return statistics.cast(pl.Float32)

        values = statistics.to_numpy().astype(np.float64, copy=False)
        values = (
            scaler.fit_transform(values)
            if fit
            else scaler.transform(values)
        )

        if not np.isfinite(values).all():
            _LOGGER.error("Statistics scaling produced non-finite values.")
            raise ValueError()

        return DragonNLP._float32_frame(values, statistics.columns)
    
    def _generate_embeddings(self, col_name, text_list, verbose, batch_size, expected_dim=None):
        model = self._require_embedding_model()
        if verbose > 2:
            _LOGGER.info(f"Generating dense embeddings for: {col_name}")
            
        embeddings = np.asarray(model.encode(
            text_list,
            batch_size=int(batch_size),
            show_progress_bar=verbose > 1,
            convert_to_numpy=True,
        ))
        
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(text_list)
            or embeddings.shape[1] == 0
            ):
            _LOGGER.error(f"Encoder returned an invalid embedding shape for {col_name!r}: {embeddings.shape}.")
            raise ValueError()
        
        if expected_dim is not None and embeddings.shape[1] != expected_dim:
            _LOGGER.error(
                f"Embedding dimension changed for {col_name!r}: expected {expected_dim}, got {embeddings.shape[1]}. Refit the model."
            )
            raise ValueError()
        
        if embeddings.dtype.kind not in "fiu":
            _LOGGER.error(f"Encoder embeddings must be numeric. Got dtype: {embeddings.dtype}.")
            raise TypeError()
        
        embeddings = embeddings.astype(np.float32, copy=False)
        
        if not np.isfinite(embeddings).all():
            _LOGGER.error(f"Encoder embeddings contain non-finite values for {col_name!r}.")
            raise ValueError()
        
        names = [f"{col_name}_emb_{i}" for i in range(embeddings.shape[1])]
        
        return pl.DataFrame(embeddings, schema=names, orient="row")
    
    @staticmethod
    def _unique_feature_names(names):
        # Reserve natural names before choosing suffixes for duplicate names.
        reserved, used, result = set(names), set(), []
        for name in names:
            candidate, suffix = name, 2
            if candidate in used:
                while True:
                    candidate = f"{name}__{suffix}"
                    suffix += 1
                    if candidate not in reserved and candidate not in used:
                        break
            used.add(candidate)
            result.append(candidate)
        return tuple(result)
    
    @classmethod
    def _assemble_features(cls, blocks, height, fitted_schema=None):
        if any(block.height != height for block in blocks):
            _LOGGER.error("Feature blocks do not preserve the input row count.")
            raise ValueError()
        
        raw_names = tuple(name for block in blocks for name in block.columns)
        if fitted_schema is None:
            names = cls._unique_feature_names(raw_names)
        else:
            if raw_names != tuple(fitted_schema["raw_feature_names"]):
                _LOGGER.error("Generated features no longer match the fitted schema; refit.")
                raise ValueError()
            names = tuple(fitted_schema["feature_names"])
            
        renamed, offset = [], 0
        for block in blocks:
            updated = block.clone()
            updated.columns = list(names[offset:offset + block.width])
            renamed.append(updated)
            offset += block.width
            
        result = pl.concat(renamed, how="horizontal")
        
        if fitted_schema is not None and dict(result.schema) != fitted_schema["dtypes"]:
            _LOGGER.error("Generated feature dtypes no longer match the fitted schema; refit.")
            raise ValueError()
        return result, raw_names
    
    @staticmethod
    def _restore_output(final_df, original, is_pandas):
        if is_pandas:
            result = final_df.to_pandas()
            result.index = original.index.copy()
            return result
        return final_df
    
    def _commit_fitted_state(self, state):
        self._tf_idf_vectorizers = state["artifacts"]["tf_idf_vectorizers"]
        self._svd_transformers = state["artifacts"]["svd_transformers"]
        self._statistics_scaler = state["artifacts"]["statistics_scaler"]
        
        self.text_columns_ = tuple(state["schema"]["text_columns"])
        self.feature_names_out_ = tuple(state["schema"]["feature_names"])
        
        self._fitted_state = state
        self._is_fitted = True
        
    def _single_term_frame(self, matrix, vectorizer, col_name):
        """Return the one TF-IDF column when the vocabulary is too small for SVD."""
        if matrix.shape[1] != 1:
            _LOGGER.error(f"Expected exactly one fitted term for {col_name!r}. Refit DragonNLP.")
            raise ValueError()
        term = vectorizer.get_feature_names_out()[0]
        values = matrix.astype(np.float32, copy=False).toarray()
        return self._float32_frame(values, [f"{col_name}_tfidf_{term}"])

    def fit_transform(self,
                      df: Union[pd.DataFrame, pl.DataFrame],
                      verbose: int = 2,
                      batch_size: int = 32) -> Union[pd.DataFrame, pl.DataFrame]:
        """
        Fits the TF-IDF and SVD transformers on the training data, generates the dense embeddings, 
        calculates statistical features, and concatenates them all into a final numerical DataFrame.
        
        Args:
            df (pd.DataFrame | pl.DataFrame): The raw training DataFrame containing the text columns.
            verbose (int): Verbosity level
                - 0: Silent
                - 1: Warnings
                - 2: Standard Info
                - 3: Detailed information
            batch_size (int): Maximum number of texts per dense embedding batch.
                Must be a positive integer. Defaults to 32 for each call.

        Returns:
            df (pd.DataFrame | pl.DataFrame): A numerical DataFrame with float32 columns.
        """
        self._validate_config()
        self._positive_integer("batch_size", batch_size)
        self._require_embedding_model()
        
        is_pandas, text_df = self._prepare_text_frame(df)
        
        if text_df.height == 0:
            _LOGGER.error("Cannot fit DragonNLP on empty data.")
            raise ValueError()
        
        if verbose > 1:
            _LOGGER.info("Fitting text statistics, lexical features, and embeddings.")
            
        statistics_scaler = (
            StandardScaler()
            if self._scale_statistics
            else None
        )

        statistics = self._scale_statistical_features(
            self._extract_statistical_features(text_df),
            statistics_scaler,
            fit=True,
        )

        blocks = [statistics]
        
        vectorizers, svds, modes, embedding_dimensions = {}, {}, {}, {}
        for name, text_list in self._iter_text_groups(text_df, self.strategy):
            vectorizer = TfidfVectorizer(
                max_features=self._max_features, dtype=np.dtype(self.tfidf_dtype).type
            )
            try:
                matrix = vectorizer.fit_transform(text_list)
            except ValueError as exc:
                if "empty vocabulary" not in str(exc).lower():
                    _LOGGER.error(f"TF-IDF fitting failed for {name!r}: {exc}")
                    raise ValueError() from exc
                if self._empty_vocabulary == "raise":
                    _LOGGER.error(f"TF-IDF for {name!r} has an empty vocabulary.")
                    raise ValueError() from exc
                modes[name] = "disabled"
                if verbose >= 1:
                    _LOGGER.warning(f"Skipping empty TF-IDF vocabulary for {name!r}.")
            else:
                vectorizers[name] = vectorizer
                if matrix.shape[1] >= 2:
                    n_components = min(
                        int(self.svd_components), matrix.shape[0], matrix.shape[1] - 1
                    )
                    svd = TruncatedSVD(n_components=n_components, random_state=self.random_state)
                    reduced = svd.fit_transform(matrix)
                    names = [f"{name}_svd_{i}" for i in range(reduced.shape[1])]
                    blocks.append(self._float32_frame(reduced, names))
                    del reduced
                    svds[name], modes[name] = svd, "svd"
                else:
                    blocks.append(self._single_term_frame(matrix, vectorizer, name))
                    modes[name] = "tfidf"
                del matrix
                    
            embeddings = self._generate_embeddings(name, text_list, verbose, batch_size)
            blocks.append(embeddings)
            embedding_dimensions[name] = embeddings.width
            del text_list, embeddings
            
        final_df, raw_names = self._assemble_features(blocks, text_df.height)
        fitted_text_columns = tuple(text_df.columns)
        del blocks, statistics, text_df
        
        output = self._restore_output(final_df, df, is_pandas)
        
        state = {
            "config": self._config(),
            "artifacts": {
                "tf_idf_vectorizers": vectorizers,
                "svd_transformers": svds,
                "lexical_modes": modes,
                "embedding_dimensions": embedding_dimensions,
                **self._encoder_metadata,
                "statistics_scaler": statistics_scaler,
            },
            "schema": {
                "text_columns": fitted_text_columns,
                "raw_feature_names": raw_names,
                "feature_names": tuple(final_df.columns),
                "dtypes": dict(final_df.schema),
            },
        }
        
        self._commit_fitted_state(state)
        
        return output

    def transform(self,
                  df: Union[pd.DataFrame, pl.DataFrame],
                  verbose: int = 2,
                  batch_size: int = 32) -> Union[pd.DataFrame, pl.DataFrame]:
        """
        Transforms unseen test data or live inference data using the pre-fitted 
        TF-IDF and SVD artifacts, and generates dense embeddings.
        
        Args:
            df (pd.DataFrame | pl.DataFrame): Unseen DataFrame containing the text columns.
            verbose (int): Verbosity level
                - 0: Silent
                - 1: Warnings
                - 2: Standard Info
                - 3: Detailed information
            batch_size (int): Maximum number of texts per dense embedding batch.
                Must be a positive integer.

        Returns:
            df (pd.DataFrame | pl.DataFrame): The processed DataFrame with float32 columns.
        """
        state = self._require_fitted()
        self._positive_integer("batch_size", batch_size)
        
        # Fail early for nonempty input, before running any feature extraction.
        if isinstance(df, (pd.DataFrame, pl.DataFrame)) and len(df):
            self._require_embedding_model()
        is_pandas, text_df = self._prepare_text_frame(df, columns=state["schema"]["text_columns"])
        if text_df.height == 0:
            empty = pl.DataFrame(schema=state["schema"]["dtypes"])
            return self._restore_output(empty, df, is_pandas)
        
        if verbose > 1:
            _LOGGER.info("Transforming text statistics, lexical features, and embeddings.")
            
        artifacts = state["artifacts"]
        statistics = self._scale_statistical_features(
            self._extract_statistical_features(text_df),
            artifacts["statistics_scaler"],
        )

        blocks = [statistics]
        
        for name, text_list in self._iter_text_groups(text_df, state["config"]["strategy"]):
            mode = artifacts["lexical_modes"][name]
            if mode != "disabled":
                vectorizer = artifacts["tf_idf_vectorizers"][name]
                matrix = vectorizer.transform(text_list)
                if mode == "svd":
                    reduced = artifacts["svd_transformers"][name].transform(matrix)
                    names = [f"{name}_svd_{i}" for i in range(reduced.shape[1])]
                    blocks.append(self._float32_frame(reduced, names))
                    del reduced
                else:
                    blocks.append(self._single_term_frame(matrix, vectorizer, name))
                del matrix
            blocks.append(self._generate_embeddings(
                name, text_list, verbose, batch_size, expected_dim=artifacts["embedding_dimensions"][name]
            ))
            del text_list
            
        final_df, _ = self._assemble_features(blocks, text_df.height, state["schema"])
        del blocks, statistics, text_df
        
        return self._restore_output(final_df, df, is_pandas)
    
    def get_feature_names(self) -> np.ndarray:
        """Return a copy of the fitted numerical feature names, in output order as a NumPy array."""
        state = self._require_fitted()
        return np.asarray(state["schema"]["feature_names"], dtype=object).copy()

    def get_embedding_metadata(self, embeddings_only: bool = False) -> DragonEmbedding:
        """
        Describe the fitted text features for finalize_feature_schema().

        The "concat" strategy produces one source named "concat_text" containing
        statistics for all input columns. The "independent" strategy produces
        one source per input column. Each source carries the fitted encoder's
        fingerprint. This also works after load() without initializing the encoder.

        Args:
            embeddings_only (bool): If True, describe only the dense columns for
                DragonPrototypeClassifier. Select these columns from the feature
                frame using list(metadata.feature_names). Otherwise, pass the
                full frame to finalize_feature_schema() to preserve model order.

        Returns:
            DragonEmbedding: Text sources with dense, lexical and statistical
                column names. Only lexical features and unscaled statistics
                request downstream scaling. The metadata marks all generated
                columns as fixed for optimization.

        Raises:
            RuntimeError: If the pipeline has not been fitted or loaded.
            TypeError: If embeddings_only is not a boolean.
        """
        state = self._require_fitted()
        if not isinstance(embeddings_only, bool):
            message = "embeddings_only must be a boolean."
            _LOGGER.error(message)
            raise TypeError(message)

        config = state["config"]
        names = state["schema"]["feature_names"]
        statistics = _statistic_names(state["schema"]["text_columns"])
        offset = len(statistics)
        sources = {}
        for name, lexical_width, embedding_width in _fitted_text_widths(state):
            # Statistics precede all text groups. Each group's lexical columns
            # immediately precede its dense vector in the fitted frame.
            start = offset + lexical_width
            lexical = tuple(names[offset:start]) if not embeddings_only else ()
            counts = ()
            if not embeddings_only:
                counts = statistics if config["strategy"] == "concat" else _statistic_names((name,))
            offset = start + embedding_width
            sources[name] = {
                "source": "text",
                "embeddings": names[start:offset],
                "lexical": lexical,
                "statistics": counts,
                "scale_features": lexical if config["scale_statistics"] else counts + lexical,
                "encoder_fingerprint": state["artifacts"]["embedding_model_fingerprint"]
            }
        return DragonEmbedding(sources)

    def get_feature_groups(self) -> dict[str, list[str]]:
        """
        Group the fitted feature names by role across all text sources.

        Works after fit_transform() or load(), even before the encoder is initialized.
        Use get_embedding_metadata() to include source and scaling information
        when building a FeatureSchema.

        Returns:
            dict[str, list[str]]: Independent lists in fitted order within each group.
                "embeddings" contains dense encoder features, "lexical" contains SVD
                or single-term TF-IDF features, and "statistics" contains text counts.
                The lexical list is empty if all vocabularies were skipped.

        Raises:
            RuntimeError: If the pipeline has not been fitted or loaded.
        """
        groups: dict[str, list[str]] = {"statistics": [], "lexical": [], "embeddings": []}
        for source in self.get_embedding_metadata().values():
            groups["statistics"].extend(source["statistics"])
            groups["lexical"].extend(source["lexical"])
            groups["embeddings"].extend(source["embeddings"])
        return groups

    def save(self, 
             directory: Union[str, Path], 
             filename: str = "dragon_nlp",
             verbose: bool = True) -> None:
        """
        Save fitted artifacts and schema, plus an informational JSON sidecar.

        Use a filename without dots, apart from the optional .joblib extension.
        The state stores the last verified embedding source, its fingerprint and
        the Hub revision when available. Encoder weights and ZIP contents stay
        external. The JSON file is informational and is not needed for loading.
        Its max_seq_length field reports the encoder's input limit in tokens,
        including special tokens, or null if the encoder reports no finite limit.
        """
        _validate_filename(filename, ".joblib")
        state = self._require_fitted()
        
        serialize_object_filename(
            obj=state, 
            save_dir=directory, 
            filename=filename,
            verbose=False, 
            raise_on_error=True,
        )
        
        info = {
            "description": "DragonNLP Serialized State",
            "output_dtype": "float32",
            "embedding_model": state["config"]["embedding_model"],
            "embedding_model_fingerprint": state["artifacts"]["embedding_model_fingerprint"],
            "embedding_model_repo_id": state["artifacts"]["embedding_model_repo_id"],
            "embedding_model_revision": state["artifacts"]["embedding_model_revision"],
            "max_seq_length": state["artifacts"].get("max_seq_length"),
            "embedding_dimensions": state["artifacts"]["embedding_dimensions"],
            "fitted_columns": list(state["schema"]["text_columns"]),
            "feature_names": list(state["schema"]["feature_names"]),
            "lexical_modes": state["artifacts"]["lexical_modes"],
            "svd_components": state["config"]["svd_components"],
            "strategy": state["config"]["strategy"],
            "scale_statistics": state["config"]["scale_statistics"],
            "statistics_scaler": (
                "StandardScaler"
                if state["config"]["scale_statistics"]
                else None
            ),
        }
        
        save_json(
            data=info, 
            directory=directory,
            filename=filename.removesuffix(".joblib") + "_info.json", 
            verbose=False,
        )
        
        if verbose:
            _LOGGER.info(f"Saved DragonNLP state to '{directory}'.")
    
    @classmethod
    def _validate_saved_state(cls, state):
        validate_saved_state(cls, state)

    @classmethod
    def load(cls, 
             file_path: Union[str, Path],
             verbose: bool = True,
             initialize_embeddings: bool = False,
             device: str = "cpu",
             embedding_model: Optional[Union[str, Path]] = None) -> 'DragonNLP':
        """
        Load a trusted fitted state, optionally selecting a new location for the same encoder.

        A supplied source replaces the saved location before any model files are
        accessed. Verification runs during initialization, including when deferred
        until initialize_embedding_model(). Re-saving uses the new location only
        after verification. Older states without a fingerprint require refitting.
        
        Args:
            file_path (str | Path): Path to the serialized DragonNLP state.
            verbose (bool): If True, prints loading information.
            initialize_embeddings (bool): If True, initializes the SentenceTransformer model on the specified device.
            device (str): Device to load the embedding model on ('cpu', 'cuda', 'mps').
            embedding_model (str | Path | None): Optional Hub ID, local directory
                or ZIP archive. Omit to reuse the saved source.
            
        Returns:
            DragonNLP: A DragonNLP instance with the fitted state loaded.
        """
        state = deserialize_object(
            filepath=file_path,
            expected_type=dict,
            verbose=False,
        )

        # Validate the format, schema, and fitted artifacts.
        cls._validate_saved_state(state)

        # Reconstruct the instance using the successful fit's configuration.
        try:
            config = state["config"].copy()
            if embedding_model is not None:
                config["embedding_model"] = embedding_model
            instance = cls(**config)
        except (TypeError, ValueError) as exc:
            _LOGGER.error(f"Failed to reconstruct DragonNLP instance from saved configuration: {exc}")
            raise ValueError() from exc

        # Restore artifacts, learned columns, output names, and fitted status.
        instance._commit_fitted_state(state)

        # Encoder weights are loaded separately from the serialized state.
        if initialize_embeddings:
            instance.initialize_embedding_model(device=device)

        if verbose:
            _LOGGER.info(f"Loaded DragonNLP state from '{file_path}'.")

        return instance
    
    def save_feature_names(
        self,
        directory: Union[str, Path],
        filename: str = "dragon_nlp_features",
        save_as: Literal["txt", "json"] = "txt",
        verbose: bool = True,
    ) -> None:
        """
        Saves all fitted feature names in output order to a text file or JSON file.
        
        Args:
            directory (str | Path): Directory to save the feature names file.
            filename (str): Name of the file to save the feature names.
            save_as ("txt" | "json"): Format to save the feature names in.
            verbose (bool): If True, prints a saving confirmation message.
        """
        names: list[str] = self.get_feature_names().tolist()
        
        if save_as not in ("txt", "json"):
            _LOGGER.error("save_as must be either 'txt' or 'json'.")
            raise ValueError()
        
        if save_as == "txt":
            if any("\n" in name or "\r" in name or name != name.strip() for name in names):
                _LOGGER.warning("Feature names containing line breaks or leading/trailing whitespace cannot be saved as a text file. Saving as JSON instead.")
                save_as = "json"
            else:
                save_list_strings(
                    list_strings=names,
                    directory=directory,
                    filename=filename,
                    verbose=False
                )
        
        # JSON default
        if save_as == "json":
            save_json(
                data=names,
                directory=directory,
                filename=filename,
                verbose=False,
            )
            
        if verbose:
            _LOGGER.info(f"Saved DragonNLP feature names to '{directory}'.")

