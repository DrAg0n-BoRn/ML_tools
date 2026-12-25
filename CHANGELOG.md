# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)

## [30.0.1] 2026-12-25

### Fixed

- evaluation
    - `shap_summary_plot()` and `DragonTrainer.explain_shap()` now export one mean absolute SHAP value per feature for multiclass classification with both list and array outputs. The dot plot averages absolute contributions across classes for each sample, and the bar plot shows each class separately.

## [30.0.0] 2026-12-24

### Changed

- schema
    - `FeatureSchema` and `finalize_feature_schema()` replace `embedding_feature_names` with `embedding_features: Optional[DragonEmbedding]`. Each source records dense, lexical and statistical columns, scaling and optimization choices, and an optional encoder fingerprint.
    - `FeatureSchema.scalable_feature_names` and `scalable_indices` identify ordinary continuous columns and generated columns listed in each source's `scale_features`, in schema order.
    - `finalize_feature_schema()` accepts pandas and Polars feature frames and the NumPy names returned by `DragonNLP.get_feature_names()`. Passing `DragonEmbedding` as `categorical_mappings` now raises a `TypeError`.
    - Schema dictionaries and JSON preserve the metadata. Feature extraction and text exports include all generated columns in schema order.
    - Categorical indices must match the positions of the declared categorical features. Loading rejects conflicting cardinalities and repeated indices, including integer and string keys that resolve to the same position. Complete label mappings can supply cardinalities when the index map is absent.

- datasetmaster
    - `DragonDataset`, `DragonDatasetMulti` and both sequence datasets fit the feature scaler on training rows using the schema's selected columns. Generated features pass through unchanged unless their source requests scaling. Setting `feature_scaler="none"` still disables feature scaling.
    - Supplied and restored feature scalers must match the full schema's ordered scaling indices, including scaled sequence targets. Loading a dataset bundle also checks the saved input column order.

- ML_finalize_handler
    - FinalizedFile v2 preserves `DragonEmbedding` sources, column roles, processing policies and encoder fingerprints. Saving and loading validate the feature groups through `FeatureSchema`.
    - Enabled feature scalers must match `schema.scalable_indices` in order. An explicitly supplied model with a `FeatureSchema` must match the saved schema, including its embedding metadata.

- models
    - Tabular models and both autoencoders build categorical layers in numeric feature order. Sorting JSON keys such as `"10"` and `"2"` no longer changes predictions or autoencoder fingerprints. Check older weights trained with manually ordered categorical layers before reuse.
    - **Breaking change**. `DragonNodeModel`, `DragonGateModel` and `DragonTabNet` reject schemas with precomputed embeddings. Their learned categorical embeddings remain supported.
    - `DragonAutoInt` and `DragonTabularTransformer` project each dense source into one token. Lexical features and statistics use the numerical path. `DragonAutoInt` warns when only one token is available for attention.
    - `DragonNodeModel` validates `max_features` against the input width after categorical embedding. Setting it equal to that width now works for multiple layers during initialization and prediction.

- models_diffusion
    - **Breaking change**. `DragonAutoencoder` and `DragonAutoencoderV2` reject schemas with precomputed embeddings. The tabular DiT pipeline continues to use latent tokens from these autoencoders.

- models_sequence
    - **Breaking change**. In `DragonSequenceLSTM` and `DragonSequenceTransformer`, rename `nlp_project_dim` to `embedding_projection_dim` and `nlp_dropout` to `embedding_dropout` in keyword arguments and saved architecture configurations. The defaults remain 16 and 0.0.
    - Both sequence models project each dense embedding source at every time step and apply dropout to the projections. Lexical features and statistics remain scalar inputs. Exogenous models resolve column positions after removing targets.

- ensemble_training and ensemble_inference
    - XGBoost, LightGBM and CatBoost accept `DragonEmbedding` metadata. Training and inference use the generated columns as numeric predictors in schema order.

- chain and inference
    - Direct inference constructors and `from_finalizedfile()` validate the model's `FeatureSchema` against the saved schema before loading weights.
    - When loading standalone weights, `DragonInferenceHandler` uses `model.schema` for feature names and embedding metadata when available. This enables column alignment and embedding checks in chains. Models without a schema retain positional input.
    - `derive_next_step_schema()` preserves all embedding metadata when appending predictions. `DragonChainInference` accepts reordered inputs and subsets, and checks shared columns for matching sources, roles, encoder fingerprints and processing policies before prediction. Chains with precomputed embeddings require named inputs.

- VIF
    - **Breaking change**. Removed `include_embeddings` from `DragonVIF.compute_vif()`. Dense coordinates are always excluded. Lexical features and statistics are scored as continuous features and can be filtered with `use_columns` and `ignore_columns`.
    - `drop_vif_based()` removes dropped columns from source metadata and processing policies, preserves dense vectors and fingerprints, and updates categorical indices even when only cardinalities are available.

- GUI_schema
    - Manual tabular and ensemble forms reject schemas with precomputed embeddings. Pass prepared features directly to the inference handler.

- inference_sequence
    - When a checkpoint omits scaling flags, sequence handlers use `schema.scalable_feature_names` to determine which feature and target scalers are required. Explicit scaling flags retain precedence.

- optimization and optimization_tools
    - **Breaking change**. Removed the `schema` argument from both high-level optimizers. Use `DragonOptimizer(inference_handler, config)` or `DragonParetoOptimizer(inference_handler, config)`. The inference handler supplies the `FeatureSchema`. For a chain, Pareto uses the first handler's schema. A missing schema raises `ValueError` before the search starts.
    - `DragonOptimizer` and `DragonParetoOptimizer` exclude dense embedding coordinates from the search, returned solutions, CSV and SQLite exports. They warn that predictions use zeros in those input positions, which can affect the optimum.
    - Bounds templates and searches include continuous, lexical and statistical features in schema order. Supply bounds for each of these numerical columns. Categories retain their integer codes during evaluation. The built-in optimizers select variables by role regardless of `optimizable_features`.
    - `FitnessEvaluator` and `run_optimization()` accept the full `schema` for manual searches. They can also read the schema from a finalized inference handler.

### Added

- models_nlp
    - `DragonPrototypeClassifier` learns multiple prototypes per class from dense text embeddings. `embedding_projection_dim` sets the width of the projected embeddings and prototypes and defaults to 128. Use `DragonNLP.get_embedding_metadata(embeddings_only=True)` to select its inputs. Binary classification uses a single logit computed from the two class scores.
    - `DragonFusionClassifier` reads feature roles directly from the schema. It combines text sources by role, skips empty groups and gives ordinary continuous features their own branch. Removed the separate `feature_groups` argument.
    - Both models accept text sources and reject categorical features. `DragonInferenceHandler.from_finalizedfile()` reconstructs either classifier and its feature groups from the saved architecture. Precomputed features require only the `[ML]` extra.

- NLP
    - `DragonNLP.get_embedding_metadata()` builds `DragonEmbedding` from the fitted state, including the encoder fingerprint and one source per independent text column or one combined source for `"concat"`. Lexical features and raw statistics request dataset scaling. Dense embeddings and previously scaled statistics pass through unchanged.
    - `DragonNLP.get_feature_groups()` returns the fitted column names grouped by `embeddings`, `lexical` and `statistics`. It also works after loading a saved pipeline without initializing the encoder.

## [29.4.2] 2026-12-23

### Changed

- NLP
    - **Breaking change**. Pass `batch_size` to `DragonNLP.fit_transform()` and `DragonNLP.transform()` instead of the constructor. Each call defaults to 32 texts per dense embedding batch. The fitted state no longer stores this setting.
    - Refit and save `DragonNLP` before loading it with this version. Earlier `.joblib` files include `batch_size` in the constructor configuration.
    - With `strategy="independent"`, fitting and inference convert one text column at a time to a Python list, reducing peak memory use.

### Added

- NLP
    - The `DragonNLP` JSON report includes `max_seq_length`, the encoder's input limit in tokens. With `strategy="concat"`, all columns share that limit and later text can be truncated. With `"independent"`, the limit applies separately to each column. Statistics and TF-IDF use the full text in both modes.

## [29.4.1] 2026-12-23

### Added

- models_transformers
    - `DragonTextClassificationInference.predict_text()` accepts a pandas Series or a single-column DataFrame of strings. Results follow row position even with duplicate or unsorted index labels.

### Fixed

- Inference
    - PyTorch inference now splits inputs before preprocessing and device transfer to reduce peak memory use. `predict_batch()` and `predict_batch_numpy()` default to 24 samples for tabular data, chains, sequences and text, and 2 images for classification, segmentation and detection. Set `batch_size` per call to adjust this limit. Results retain input order.
    - `predict_batch()` and `predict_text()` keep tensor results on their original device by default. Use `output_device="cpu"` to move each completed batch to host memory. NumPy methods do this automatically. For large inputs, keep the source data on the CPU as well.
    - `DragonTextClassificationInference.predict_text()` tokenizes up to `batch_size` texts at a time. Image classification and segmentation stack only the current batch of same-sized images. Object detection retains one result per image, including images with no detections.

## [29.4.0] 2026-12-23

### Changed

- datasetmaster
    - `DragonDataset` now defaults to `stratify=True` for binary and multiclass classification. Each enabled split must contain every observed class. Set `stratify=False` to reproduce the previous random splits with the same seed. Regression, diffusion and autoencoder tasks ignore this parameter.

- models_transformers
    - **Breaking change**. `DragonTextClassifier.make_dataset()` now takes `pandas_df`, `text_column`, `target_column` and `class_map` in place of separate text and label sequences. It returns a named tuple of `train_dataset`, `validation_dataset` and `test_dataset`. Each split retains its source row positions and pandas index labels.
    - Validation and test fractions default to 0.2 and 0.1 of the original rows. Set either to `None` or zero for an empty split. Set both to `None` to keep an existing partition in input order. Class proportions are preserved by default with `stratify=True`.
    - The classifier validates labels and split sizes before tokenizing. `max_length` must leave space for at least one text token between the special tokens.

- NLP
    - **Breaking change**. Replace `embedding_model_name` with `embedding_model` in `DragonNLP`. Pass a Hugging Face ID, a local directory or a ZIP archive containing one SentenceTransformer model. All sources require `modules.json`. Plain Transformer checkpoints that rely on automatic pooling are rejected.
    - **Refitting required**. Older DragonNLP states lack the encoder fingerprint. Refit and save them with the new version before using `load()`.

### Added

- models_transformers
    - `DragonTextClassifier.kind` provides the binary or multiclass task for `DragonTrainer` based on the number of output logits.

- NLP
    - `DragonNLP.load(..., embedding_model=...)` can locate the same encoder on another computer. The original source can be unavailable. Local directories and ZIP archives load offline. ZIP extraction is temporary.
    - Saved states and their JSON reports include the verified source, embedding dimensions, SHA-256 fingerprint and Hub revision when available. Encoder weights stay external. Initialization checks the model configuration, tokenizer, prompts and weights against the fitted fingerprint, even when the source is unchanged. With `initialize_embeddings=False`, verification runs on `initialize_embedding_model()`.

## [29.3.2] 2026-12-22

### Added

- path_manager
    - `DragonPathManager()` uses the working directory at initialization. Pass `root_directory` to select an existing directory or keep `anchor_file=__file__` to use a module's directory. Supplying both raises `ValueError`.
    - In Kaggle notebooks, use `DragonPathManager(root_directory="/kaggle")` to register paths under both `input` and `working` with `strict_to_root=True`. Create output directories only under `working`.

### Fixed

- path_manager
    - File anchors now preserve the module's actual location in PyInstaller and Nuitka applications, including entry points and nested packages.
    - Fixed Nuitka bundle detection. `make_dirs()` skips paths inside either bundler's resource directory and allows external output directories even when the application is bundled.

## [29.3.1] 2026-12-21

### Fixed

- configuration
    - Removed the required `finalized_filename` parameter from `DragonTrainingConfig`. Call `trainer.finalize_model_training()` for automatic naming or pass a task-specific configuration such as `FinalizeRegression(filename="price")` for a custom name.

## [29.3.0] 2026-12-21

### Added

- configuration, trainer
    - PyTorch trainers accept `finalize_model_training()` without a configuration when Dragon can infer all required metadata. The method returns `None` and prints a single summary with the model, task, saved inference settings, file size and absolute path. Dragon still writes the detailed JSON inspection report.
    - All PyTorch finalization configurations default to `filename="auto"`. Generated names start with `DragonFinalizedFile-` followed by the model, task, target names and local timestamp. Tasks without targets use `no_target`. Explicit filenames retain their existing overwrite behavior.
    - Binary and multilabel tasks save and display the trainer's current classification threshold, initially `0.5` and updated by `evaluate()`. An explicit `classification_threshold` in the finalization configuration overrides it for that save only.

- inference, GUI
    - All `from_finalizedfile()` methods now accept a trusted directory as well as an explicit file path. Exactly one top-level file must start with `DragonFinalizedFile` and pass the loader's validation. Diffusion resolves the autoencoder and DiT paths independently.

- inference_diffusion
    - `DragonDiTGenerator` and `DragonDiTGuidedGenerator` now accept `from_finalizedfile(autoencoder_path, diffusion_path, device="cpu")` for V1 and V2 models. The loader checks the guidance mode, latent dimensions and autoencoder fingerprint before generation.

### Changed

- configuration, ML_finalize_handler
    - Put user-defined fields in `custom_metadata={...}`. For example, replace `FinalizeRegression("run", run_id=3)` with `FinalizeRegression("run", custom_metadata={"run_id": 3})`. Unknown, reserved and task-inappropriate arguments now raise an exception. Missing or conflicting inference metadata stops finalization before writing the file. Existing version 2 files remain readable.

- trainer, ML_finalize_handler
    - `FinalizeAutoencoder` and `FinalizeTabularDiffusion` now produce paired version 2 FinalizedFiles. The autoencoder supplies the schema and optional feature scaler. Guided DiTs also store the target name and optional target scaler. Custom datasets must supply missing scaling metadata for the relevant model. Additional metadata is available through `FinalizedFileHandler.custom_metadata`.
    - Existing constructors and `from_artifact_finder()` still support earlier artifacts. The two-file loader requires both models to be finalized in the new format.

## [29.2.0] 2026-12-19

### Changed

- schema
    - `validate_schema_match()` now defaults to `order="strict"`. Features must come first in schema order, so leading or interleaved extra columns now fail validation. Use `order="first"` to allow any order within the first N feature columns or `order="any"` to allow features anywhere. Validation leaves the DataFrame unchanged.
    - `reorganize_columns_to_schema()` now drops undeclared columns by default. Use `extra_cols=["Y"]` to require and keep a column after the features. Pass `drop_unexpected_cols=False` to append all remaining columns in their original order as before.
    - Renamed `targets` to `extra_cols` in `apply_feature_schema()` and `reconstruct_from_schema()`. Update keyword calls from `targets=["Y"]` to `extra_cols=["Y"]`. Positional calls are unchanged.

- excel
    - `load_excel_with_schema()` now requires features first in schema order by default (`order="strict"`). Use `order="first"` to accept reordered features in the first N columns or `order="any"` to accept features anywhere. Both pandas and Polars outputs drop undeclared columns. Use `extra_cols` to retain targets and other required columns. A requested `source_sheet_column` is always retained, even when omitted from `extra_cols`.
    - `ExcelProcessor.validate()` now uses the shared schema checker for worksheet headers. The default accepts extra columns and any order. `strict=True` requires exactly the expected columns in order. Empty expected names now raise `ValueError` before workbook inspection.

- utilities
    - `load_dataframe_with_schema()`, `save_dataframe_with_schema()`, `load_parquet_with_schema()` and `save_parquet_with_schema()` now require features first in schema order by default (`order="strict"`). Use `order="first"` for the previous first-N ordering rule or `order="any"` for features anywhere in the input.
    - These four functions now drop every column outside the schema unless explicitly listed in `extra_cols`. Pass `extra_cols=["Y"]` on both save and load to retain a target named `Y`. Declared columns are required and follow the features in the requested order. Both loaders now accept `verbose`, defaulting to `3`.
    - Schema-aware CSV and Parquet operations reject duplicate column names. `load_dataframe()` now checks the entire UTF-8 CSV before pandas or Polars selects any columns. Blank or duplicate column names, invalid quoting and inconsistent field counts raise `ValueError`. Column selection reuses the validated header.
    - `load_dataframe()` still requires data rows by default. Translation mappings and optimizer plots use `allow_header_only=True` to accept empty templates and skip plots when there are no results.
    - Separated per-target dataset preparation from CSV processing and DataFrame merges. Keep importing `distribute_dataset_by_target()`, `train_dataset_orchestrator()` and `train_dataset_yielder()` from `dragon.utilities`. The private `dragon.utilities._utility_tools` module now contains only the merge functions.
    - Documented how the dataset helpers handle missing values. `distribute_dataset_by_target()` drops rows missing the current target, `train_dataset_orchestrator()` skips empty subsets, and `train_dataset_yielder()` retains every row.

- translation, utilities
    - Moved `translate_dataframe_columns()`, `create_translation_template()` and `audit_column_translation()` from `dragon.utilities` to `dragon.translation`. Update imports to the new module. Function signatures and mapping formats are unchanged.
    - Pickled objects that reference functions in `dragon.utilities._translate` may fail to load. Recreate those references using `dragon.translation` before saving the objects again.

- ETL_engineering, models
    - Split ETL transformers by input type and tabular model layers by function and model family. Public imports from `dragon.ETL_engineering` and `dragon.models` remain unchanged.
    - Removed the private modules `dragon.ETL_engineering._transforms` and `dragon.models._models_advanced_helpers`. Older pickled recipes and full models that reference these paths may fail to load. For affected models, save the architecture and weights separately using the original package version before upgrading.

- ETL_cleaning, data_exploration
    - Basic cleaning now shares completeness checks and missing-value summaries with data exploration. 

- GUI_tabular, GUI_ensemble
    - The tabular and ensemble GUIs now share the prediction form and event handling.

- callbacks
    - Regular and distributed callbacks now use the same logic to look up monitored metrics, including combined training and validation loss.

- NLP
    - Moved validation of saved `DragonNLP` configurations, feature schemas, and fitted components into a separate module.

- SQL, serde, NLP, ensemble_training
    - `DragonSQL` and the joblib writers, including `DragonNLP.save()` and ensemble `finalize()`, now reject dots in base names before creating files or directories. The optional `.db` and `.joblib` extensions and dots in parent directories remain valid. Errors suggest a valid name such as `sales_v2.db` or `run_v2.joblib`.

- models_sequence
    - `DragonSequenceLSTM` and `DragonSequenceTransformer` now reject dotted target names before building any layers. The error identifies the target and suggests a valid name, such as `a_b` for `a.b`.

- inference_sequence
    - `decode_predictions()` now requires every model target, rejects duplicate column names and returns columns in model target order. Extra columns are dropped with a warning. To display a subset, decode the complete predictions before selecting targets.

- vision_utilities
    - `merge_masks_with_inferred_class()` now accepts tasks without a Background mask. All unannotated pixels retain the inferred class ID.
    - `merge_masks()` and `merge_masks_with_inferred_class()` now raise `ValueError` before writing any masks if a label is missing from `class_map`. Labels must match keys exactly, including capitalization. A Background mask requires its own entry.

- loss
    - `DiceLoss`, `GeneralizedDiceLoss`, `DiceFocalLoss`, `TverskyLoss` and `FocalTverskyLoss` now accept `score_classes` in place of `include_background`. The default `None` scores all output channels. To reproduce `include_background=False` for a three-class model, use `score_classes=[1, 2]`.
    - Renamed `ignore_index` to `ignore_pixel_value` in all six segmentation losses, including `SegmentationFocalLoss`. The default is `None`. Use `ignore_pixel_value=255` to exclude pixels labeled 255 from the loss and gradients.
    - In `DiceFocalLoss`, `score_classes` selects the classes for Dice only. `ignore_pixel_value` applies to both components.

- Packaging, documentation
    - Declared SciPy directly in the `ML`, `ensemble`, and `mice` extras. The README now lists `inference_diffusion` under the `ML` extra.

### Fixed

- SQL, optimization
    - `DragonSQL` now quotes table, column and index names consistently when creating tables, inserting rows, reading schemas and creating indexes. Tables such as `order`, `yield-strength` and `2026_runs` and columns such as `a"b` work without manual quoting. Existing table-name normalization is unchanged.
    - `DragonOptimizer` uses the same quoting rules when reading saved SQLite results for plots. Existing databases require no migration.

- path_manager, utilities, serde
    - `safe_move()` rejects identical paths and overlapping directory trees. When overwriting, it stages the replacement before removing the previous copy.
    - `find_duplicate_files()` compares file contents by hash and keeps separate duplicate groups even when filenames match. `make_fullpath()` respects `enforce` when creating dotted directories and files without extensions.
    - CSV, Parquet, and joblib writers now publish completed files atomically, preserving the previous file if writing fails.

- utilities
    - CSV readers now preserve blank records after the header in single-column files, including missing values written by Polars. In multicolumn files, a blank record raises `ValueError` with the line number. Use explicit empty fields such as `,` for a two-column row. Leading blank lines and line breaks inside quoted fields remain valid.
    - CSV validation now rejects NUL bytes in column names and values before a reader can silently truncate them. Header-only checks still stop after the header.
    - With `all_strings=True` and `empty_as_nan=False`, `load_dataframe()` and `load_dataframe_with_schema()` now preserve empty strings and literal text such as `NA`, `NULL` and `001` in pandas.
    - `save_dataframe_filename()` and its wrappers validate the temporary CSV before replacing the destination. If validation fails, the previous file stays intact. This adds one sequential read per save.
    - `distribute_dataset_by_target()` and `train_dataset_yielder()` now reject duplicate feature or target names in DataFrames before yielding any results.
    - `load_dataframe_header()` now uses Python's `csv` reader to validate the original header. Blank or duplicate column names raise `ValueError`. Translation templates, translation audits and dataset output planning share this check. A header alone is valid and data rows are skipped. Use uncompressed UTF-8 CSV files because the reader no longer infers compression from the filename.
    - `load_dataframe_with_schema()`, `DragonMICE`, `DragonVIF` and `DragonImputationEvaluator` now share CSV validation through `load_dataframe()`. This prevents pandas from silently using excess fields as an index and shifting values into the wrong columns. An empty final field still requires a trailing comma.
    - `merge_dataframes_horizontal()` handles unequal lengths when the longest DataFrame comes after the first. `train_dataset_orchestrator()` checks for filename collisions across directories before writing and skips empty target subsets.
    - `merge_dataframes_horizontal()` now raises `ValueError` before aligning rows if column names repeat within a DataFrame or overlap across inputs. The error lists the conflicting names.
    - `merge_dataframes_vertical()` now rejects duplicate column names in each input before merging, in both strict and non-strict modes. The error identifies the DataFrame and repeated names.

- translation
    - Blank translations leave column names unchanged. Duplicate output names and ambiguous reverse mappings now raise an error.
    - CSV mappings preserve both columns as text. Repeated identical mappings are accepted. Conflicting translations for the same source name raise `ValueError` in either direction.

- ETL_cleaning, outlier_detection
    - `DragonFaultyEntryManager.apply_fix()` updates the DataFrame and active entry IDs together. A failed assignment leaves both unchanged. Entry fixes and outlier replacement preserve fractional values in integer columns.

- ETL_engineering
    - `MolecularFormulaTransformer` sums repeated symbols, so `CH3COOH` yields two carbon, four hydrogen, and two oxygen atoms. With `drop_empty_columns=False`, blank and empty batches retain their input row count.
    - `MolecularFormulaTransformer` now uses an explicit `Float64` schema for all 118 elements. Elements first appearing after the first 100 rows previously disappeared or received a quantity of zero. With `drop_empty_columns=True`, recipes that specify output names may need additional names in periodic table order.
    - `AutoDummifier` distinguishes missing values from the literal category `"null"` in both `drop_first` modes.
    - Wildcard imports now include `binarize_single_text_column()`, `binarize_text_columns()`, and `binarize_merge_text_columns()`.
    - Text binarization now validates CSV headers and record lengths before Polars loads the file. Short rows raise `ValueError`. Selected labels such as `"001"` keep their spelling and other columns retain type inference.

- data_exploration, schema
    - `plot_categorical_vs_target()` now sizes each chart using its displayed categories. Previously, the last column checked determined the width of every chart.
    - `reconstruct_binary()` and `reconstruct_multibinary()` now map Boolean columns to their requested labels. Plain Boolean values could previously become missing labels in pandas.
    - Categorical encoding reserves a unique label for missing values. Feature and target encoders reject distinct values that produce the same string label. Explicit class orders must list each class exactly once.
    - `finalize_feature_schema()` requires unique, nonempty feature names and retains only mappings for selected features. Schema errors identify missing or overlapping columns. `extract_embedding_features()` preserves the row index when no embeddings are defined.
    - `validate_schema_match()` allows extra columns by default wherever the selected order permits them and rejects them when `allow_extra_cols=False`. Duplicate column names now fail validation in every mode.
    - `reorganize_columns_to_schema()` now raises `ValueError` for duplicate names in the DataFrame, schema or `extra_cols` before pandas can repeat columns during selection.
    - `apply_feature_schema()` and `reconstruct_from_schema()` now reject duplicate names in the DataFrame, schema or `extra_cols` before encoding or decoding. Both preserve declared extra columns in the requested order and drop undeclared columns.

- datasetmaster
    - `DragonDataset` now raises `ValueError` for missing features or duplicate column names before inferring the target and splitting the data. Autoencoders still ignore extra columns and now warn when `verbose >= 1`.
    - `DragonDatasetMulti` now rejects empty target lists and duplicate names in the DataFrame, schema or `target_columns` before splitting. A single target remains valid. Features follow schema order and labels follow the requested target order.
    - `DragonDatasetSequenceAutoregressive` and `DragonDatasetSequenceExogenous` now reject duplicate names in the DataFrame, schema or `targets` before splitting. Duplicate columns could silently shift labels to the wrong feature. Both datasets still ignore columns outside the schema and now warn when `verbose >= 1`.

- chain, models
    - `DragonMLP`, `DragonAttentionMLP` and `DragonMultiHeadAttentionNet` now keep independent lists of hidden layer sizes. Omitting `hidden_layers` or passing `None` selects the same default architecture of `[256, 128]`.
    - `augment_dataset_with_predictions()` and `augment_dataset_with_predictions_multi()` now select each model's saved features in training order before inference. Shuffled columns could previously change predictions silently. Unused columns remain in the output, and handlers without saved feature names retain positional input order.
    - Both chain augmentation functions reject missing required features or targets, duplicate input or target names, and prediction names that would overwrite existing columns or other predictions. All models in a multi-model call use the original dataset.
    - `derive_next_step_schema()` now uses the same prediction name checks as both augmentation functions. It rejects repeated prediction names and collisions with existing features before they can overwrite categorical mappings.
    - `prepare_chaining_dataset()` now rejects duplicate column names in the DataFrame, `all_targets` or `target_subset`. An empty `target_subset` raises `ValueError` in both `dropna_how` modes.
    - `DragonChainOrchestrator` now rejects duplicate dataset columns and target names at initialization. It copies `all_targets` so later edits to the caller's list cannot expose ground truth targets as model inputs.
    - Tabular embedding layers report the feature name for invalid category codes. `DragonNodeModel` checks tree thresholds before prediction. Call `data_aware_initialization()` on the training split or load initialized weights.

- ensemble_training
    - `DragonEnsembleTrainer.fit()` now validates the entire uncompressed UTF-8 CSV before pandas loads it. Blank or duplicate column names and malformed records raise `ValueError`, preventing excess fields from shifting predictors and targets. Raw category and class label handling is unchanged.
    - With a supplied schema, `DragonEnsembleTrainer.fit()` now checks all required predictors and the target before splitting the data. Missing columns are reported before split errors can obscure them. Predictors still follow schema order and extra columns are ignored.

- GUI_sequence
    - `DragonSequenceGUI.predict()` and `forecast()` now validate the structure of each entire uncompressed UTF-8 CSV. Blank or duplicate column names and malformed records raise `ValueError`, even outside the selected window. History is still read in chunks and only the first `n_steps` future rows are used.

- inference
    - In standard multitarget regression, `DragonInferenceHandler.predict_batch()` now checks for one output row per input sample before inverse scaling. This also protects the final handler in a chain.
    - `DragonInferenceHandler.predict_batch()` now checks multitarget distribution outputs against the target ID count before splitting or inverse scaling. Without IDs, each sample must still have an equal, nonzero number of means and variance logits. Previously, scaling could silently reuse one variance for multiple targets.
    - `DragonInferenceHandler.predict_batch()` now checks single-target regression outputs before splitting, inverse scaling or flattening them. Each sample must have one prediction in standard mode or one mean and one variance logit in distribution mode. Extra outputs could previously appear as additional samples or be silently discarded.
    - `DragonInferenceHandler.quick_predict()` now rejects empty or duplicate target ID lists, mismatched prediction, label or variance counts, and generated variance keys that would overwrite a target's prediction.
    - `DragonChainInference` now selects each handler's saved features in training order, including earlier `pred_<target_id>` columns. Previously, a different feature order could silently change predictions. Pass the initial inputs in the first handler's training order. Handlers without saved feature names retain positional input. If the first handler has no saved names, the entire chain uses positional input.
    - `DragonInferenceHandler.set_target_ids()` and `DragonChainInference` now copy the supplied lists. Editing the original lists or the list returned by `chain.target_ids` no longer changes prediction labels. If a handler's target IDs or feature order change, prediction raises `ValueError` before any model runs. Rebuild the chain after making those changes.
    - `DragonChainInference` now raises `ValueError` at initialization if a target ID repeats within or across handlers. Previously, the last prediction for a repeated ID overwrote earlier results after a warning.
    - `DragonChainInference.predict_batch()` now raises `ValueError` if a handler's prediction or label count differs from its target ID count. Previously, a mismatch could silently drop outputs or raise `IndexError`.
    - `DragonChainInference.predict()` and `predict_numpy()` now reject batches before running the chain. Previously, they silently returned only the first row's predictions. Use `predict_batch()` or `predict_batch_numpy()` for multiple samples.

- inference_sequence
    - `DragonSequenceAutoregressiveHandler.forecast()` and `DragonSequenceExogenousHandler.forecast()` now reject duplicate column names in `future_exogenous` before running the model. Both methods accept columns in any order and ignore extra columns with unique names.
    - `decode_predictions()` now returns a single row for scalar predictions from `predict()` and `predict_numpy()` in both sequence-to-value handlers.

- loss
    - `FocalTverskyLoss` now gives zero loss terms a zero gradient when `0 < gamma < 1`. Fully ignored masks previously produced NaN gradients.
    - `DiceLoss`, `GeneralizedDiceLoss`, `TverskyLoss` and `FocalTverskyLoss` now restore the single channel when both binary logits and masks have shape `[N, H, W]`. Both vision trainers keep their existing input shapes for weighted BCE and custom losses.

- trainer, trainer_parallel, callbacks, ML_utilities
    - All five DDP trainers now release process groups they create if initialization fails or when `fit()` exits, including early stopping and exceptions. Callers that initialize their own group retain responsibility for shutting it down.
    - On rank zero, `plot_training_history()` now works after a successful or early-stopped DDP run even while a caller's group remains active. It skips plotting before, during or after a failed run.
    - `DragonTrainer` and `DragonTrainerDDP` now align single-target regression predictions and labels shaped `[N]` or `[N, 1]` before computing training and validation losses. Previously, broadcasting could compare each prediction with every label in the batch. Mismatched batch sizes and target counts now raise `ValueError`. Multiple targets require matching `[N, T]` shapes.
    - `DragonDistributionTrainer` and `DragonDistributionTrainerDDP` now check for one mean and one variance logit per target before computing the loss. The check uses the batch's target tensor and works with standard PyTorch datasets. The same check runs during evaluation.
    - Both sequence trainers check for missing output heads and mismatched label widths before computing losses.
    - `DragonScheduler` now directs users of `ReduceLROnPlateau` to `DragonPlateauScheduler`. `validate_torch_device()` accepts uppercase device names such as `"CPU"`.

- scaler, resampling
    - `DragonScaler.fit()` and `fit_tensor()` use a scale of one for constant features and preserve small positive standard deviations.
    - Resampling now honors the shuffle flag and seed. Invalid sampling ratios, quantiles, and class or label-combination limits raise an error before filtering.

- MICE, imputation, VIF
    - `DragonMICE` now checks for missing schema features and duplicate names before imputation in both `impute_targets` modes. It rejects duplicate CSV headers before pandas can rename them. Target handling and column order are unchanged.
    - Both MICE workflows verify the row count and index of each completed dataset. `DragonImputationEvaluator` logs skipped features and returns an empty report with the expected columns when no comparisons are possible.
    - `DragonImputationEvaluator` now aligns imputed columns to the original order and still requires identical row indices in the same order. It rejects missing or unexpected columns, duplicate names in either DataFrame or CSV header, and categorical declarations that refer to absent columns.
    - `DragonVIF.compute_vif()` flags linearly dependent predictors, scores requested embeddings, and returns an empty result with the expected columns when no predictors qualify.
    - `DragonVIF.compute_vif()` now tracks the source of each dummy column. Features such as `city_size` and `city_B` no longer get grouped with the categorical feature `city`.
    - `DragonVIF.compute_vif()` now raises `ValueError` for missing selected features and duplicate column names. Excluded features may be absent. `DragonVIF` checks CSV headers before pandas can rename duplicates.

- evaluation, evaluation_captum
    - Regression radar charts retain negative R² and explained variance scores and label undefined values. Distribution metrics require matching array shapes and finite, strictly positive variances.
    - Captum restores the model's original device and each submodule's training mode after attribution, including when attribution fails.

- ML_utilities, models_diffusion
    - `DragonArtifactFinder` and `find_model_artifacts_multi()` now exclude `scaler_*.pth` files from model weight candidates even when `load_scaler=False`.
    - `from_artifact_finder()` now loads autoencoders and guided diffusion models without a scaler when scaling is disabled. All diffusion loaders raise `FileNotFoundError` if the architecture is missing or a single weights file cannot be identified.

- models_diffusion, inference_diffusion
    - Guided and unguided generation require a positive integer step count. `DragonDiTGuidedGenerator.generate_multi()` excludes the endpoint for ascending and descending decimal ranges and rejects steps that cannot advance toward it.

- optimization, optimization_tools
    - Continuous bounds must be finite and ordered. Equal endpoints are allowed.
    - `run_optimization()` and `DragonOptimizer.run()` now honor `save_format` for every repetition count. Each repetition saves one solution. The third item returned by `run_optimization()` is now the path to `Optimization.db` for `"sqlite"`. It remains the results CSV path for `"csv"` and `"both"`.
    - Distribution and correlation plots now read accumulated solutions from the target's SQLite table for `"sqlite"` and from the results CSV for `"csv"` and `"both"`. An unrelated CSV can no longer affect SQLite-only runs. The optional first-repetition log remains a separate CSV under `EvolutionLogs`.
    - `DragonOptimizerConfig` and `run_optimization()` now reject unsupported formats and require a positive integer for `repetitions` before a search starts.
    - Optimization CSV appends now reject blank names, NUL bytes in names and names that become duplicates in CSV, even on the first write to a new or empty file.
    - Each optimization run validates the entire existing results CSV before its first append. Later repetitions check only the header. Each call to `DragonParetoOptimizer.save_solutions()` with `csv_if_exists="append"` checks the full file. Failed checks raise `ValueError` before writing. Appends match columns by name and write a header for new or empty files.

- vision_transformers, vision_utilities
    - Offline augmentation validates recipes and image encoders before processing and uses the TIFF encoder for `save_format="TIF"`. Augmentation and mask counting reject duplicate filename stems to prevent results from overwriting one another.
    - `merge_masks()` and `merge_masks_with_inferred_class()` now apply masks in `class_map` insertion order, including Background. The last matching label at each pixel takes precedence regardless of file order or class ID.
    - Both mask mergers now reject ambiguous filenames before writing any masks. A trailing `-1` denotes a mask index. Use `Area_1` in the filename and class map when the number belongs to the label.

### Deprecated

- inference
    - `multi_inference_regression()` and `multi_inference_classification()` have been deprecated.


## [29.1.0] 2026-11-28

### Added

- models_transformers
    - Added `DragonDINOClassifier` for binary and multiclass RGB image classification with `DragonVisionTrainer`. It uses a pretrained DINOv3 ViT-S/16 backbone, frozen by default. Set `freeze_backbone=False` to fine-tune the encoder.
    - Added `DragonTextClassifier` for binary and multiclass classification of labeled text with DistilBERT. `make_dataset()` tokenizes one text per example and pairs it with its class label for `DragonTrainer`. The encoder is trainable by default.
    - Added `DragonTextClassificationInference` for offline prediction of the model `DragonTextClassifier`. `predict_text()` accepts one string or a batch and returns class IDs, probabilities, and class names using the tokenizer saved during training.
    - Added the optional `transformers` extra. Install `dragon-ml-toolbox[ML,transformers]` to use the new classifiers.

- models
    - Added `DragonTabularTransformer.data_aware_initialization()` to fit piecewise-linear numerical embeddings from quantiles of the preprocessed training split. Call it before creating the optimizer. `n_bins` controls the maximum number of intervals per numerical feature and defaults to 16.
    - Fitted bin boundaries are saved with the model architecture and restored for inference. Fourier embeddings remain the default when data-aware initialization is omitted.

- ML_finalize_handler
    - Added automatic reconstruction of `DragonDINOClassifier` and `DragonTextClassifier` from FinalizedFiles. Both restore offline, and existing model types can still be saved and loaded without installing Transformers.

### Fixed

- models
    - Fixed a shape mismatch in `DragonTabularTransformer` when numerical features use Fourier embeddings with an odd embedding dimension that is divisible by the number of attention heads.


## [29.0.1] 2026-11-21

### Fixed

- ETL_cleaning, data_exploration
    - Fixed the pruning order in `basic_clean_drop()`, `drop_macro_polars()`, and `drop_macro()`. Checking rows before removing sparse columns could discard every row in a dataset that still had usable features.
    - Each pass now checks columns first, measuring each column’s completeness across eligible rows. It then checks each row across the retained feature columns, excluding targets. Both checks use the same `threshold` and repeat until the dataset dimensions stabilize.
    - When pruning produces an empty DataFrame, the Polars cleaner now logs and raises a `ValueError` identifying the step that emptied it. The pandas cleaner logs the final dimensions and threshold when it returns an empty DataFrame.


## [29.0.0] 2026-11-20

### Added

- ETL_engineering
    - Added `binarize_single_text_column()`, `binarize_text_columns()`, and `binarize_merge_text_columns()` for categorical data. Keyword lists match whole values case-insensitively. A `BinaryTransformer` supports regex patterns and can map matches to either `1` or `0`.
    - The text functions support `none_as` and preserve CSV labels with leading zeros, such as `"001"`. The merge function sets the output to `1` if any column matches. Set `drop_originals=False` to retain the individual binary flags.

- ensemble_training, ensemble_inference
    - Added `DragonEnsembleTrainer` in `dragon.ensemble_training` and `DragonEnsembleInference` in `dragon.ensemble_inference` for single-target tabular regression and classification with XGBoost, LightGBM, and CatBoost.
    - The trainer can compare multiple backends on the same validation split, reserve a separate test split, and apply optional class balancing to training rows. It accepts a `FeatureSchema` or learns one from the training rows. A supplied schema supports both raw category labels and previously encoded inputs.
    - Added held-out evaluation reports, learning curves, and tree SHAP feature importance. `finalize()` saves the selected estimator and its prediction metadata in one joblib FinalizedFile. `DragonEnsembleInference.from_finalizedfile()` restores it for single-row or batch prediction. For classification, `predict_batch_with_proba()` returns the estimator's predicted labels alongside probabilities keyed by the original class labels.

- GUI_ensemble, GUI_tabular, GUI_sequence, GUI_vision
    - Added four desktop inference classes. Create one from a saved model with `from_finalizedfile(path)` or from a loaded handler with `from_inference(handler)`. Call `run()` to open the window or `predict()` for programmatic inference.
    - `DragonEnsembleGUI` and `DragonTabularGUI` build their input fields from the saved `FeatureSchema`. Classification displays the probability of the predicted label. The PyTorch tabular form also supports multiple outputs and reports variance for distribution regression.
    - `DragonSequenceGUI` predicts from the saved history window or a user-supplied history table. It supports multi-step forecasts with future exogenous inputs and can display the original labels for categorical targets. The window clears stale results when inputs change and reports invalid submissions in the status line.
    - `DragonVisionGUI` predicts on a single image and returns an overlay with the task results. Classification reports confidence for the displayed label. Segmentation returns masks and per-class pixel counts, and object detection returns boxes in the original image coordinates.

- GUI_schema
    - Added `DragonGUISchema` to customize feature and target labels, units, inclusive numeric ranges, and category display names on ensemble and PyTorch tabular forms. The optional `presentation` argument accepts a settings object or a path to its saved JSON file (`GUIPresentation.json` by default when saving to a directory).
    - `DragonGUIGroup` can present existing indicator columns as a single-choice one-hot control with an optional all-zero baseline, or as independent binary choices. The form submits values in the model's saved feature order.

- ML_finalize_handler, inference, inference_sequence, inference_vision
    - Added FinalizedFile format v2 for supported tabular, distribution, sequence, and vision models. One `.pth` file stores the model architecture and weights together with the applicable schema, fitted scalers, class labels, thresholds, sequence metadata, and vision inference transform recipe.
    - Added `from_finalizedfile()` to the supported inference handlers and `DragonArtifactFinder.find_finalizedfile()` to locate the bundle. Custom architectures can be registered with `FinalizedFileHandler.register_model()` or supplied through `model=` when loading. The new class method requires a v2 bundle. Older files can still be opened through the existing constructors.

- vision_utilities, inference_vision
    - Added `DragonTiler` to plan, save, resume, validate, and reconstruct tile projects. Its `tiling_manifest.json` records source dimensions, tile coordinates, padding, paired masks, skipped tiles, and file checksums. Background-only mask tiles can be omitted for training. Reconstruction and tiled inference require the retained tiles to cover every source pixel.
    - Added `predict_from_tiles()` for classification, segmentation, and object detection. Classification predicts one label for the reconstructed source image. Segmentation averages probabilities across overlapping tiles and counts each source pixel once. Detection restores boxes to source coordinates and can suppress duplicate detections within each class.

- plot_fonts
    - Added `configure_simplified_chinese_fonts()`, `configure_traditional_chinese_fonts()`, `configure_japanese_fonts()`, and `configure_korean_fonts()`. Each selects an installed Matplotlib font for the requested language and returns its family name, or `None` if no candidate is installed.

### Changed

- data_exploration, ETL_cleaning
    - Breaking change. `threshold` now means the minimum proportion of available values in `drop_rows_with_missing_data()`, `drop_columns_with_missing_data()`, `drop_macro()`, `basic_clean_drop()`, and `drop_macro_polars()`. A threshold of `0.6` keeps rows or columns with at least 60% available data. Row completeness is calculated over feature columns. Values exactly at the cutoff are kept.
    - The four functions with a default now use `0.6`. To preserve the previous default cutoffs, pass `0.3` to the pandas functions or `0.2` to `basic_clean_drop()`. `drop_macro_polars()` still requires an explicit threshold. To migrate an explicitly configured missing-data cutoff, use its complementary available-data proportion.

- ETL_engineering
    - Breaking change. `binarize_single_column()` now requires `threshold` to be provided.
    - `binarize_columns()` and `binarize_merge_columns()` now require a numeric cutoff for every entry in `columns_thresholds`. Replace `None` with `0` wherever the implicit zero cutoff was intended.

- ETL_cleaning
    - Expanded the replacement rules used by `basic_clean()` and `basic_clean_drop()` to cover Unicode Roman numerals (`Ⅳ` → `IV`, `ⅳ` → `iv`), circled and parenthesized numbers (`⑫` → `12`, `⑴` → `(1)`), and common metric symbols (`㎏` → `kg`).
    - Added mappings for more full-width, half-width, and vertical punctuation forms, including brackets, dashes, and quotation marks. Characters such as `背` retain their original spelling.

- configuration
    - Finalization configurations now infer available metadata from Dragon trainers, datasets, and models. Custom components can supply missing metadata explicitly. Conflicting settings are validated before saving.

- datasetmaster
    - Sequence datasets now select feature and target columns before constructing sliding windows. Overlapping windows share storage, reducing memory use for long sequences.

- evaluation, packaging
    - Ensemble training now uses the shared classification and regression reports in `dragon.evaluation` without importing PyTorch. Ensemble inference can be imported independently of the trainer and its evaluation tools.
    - Added CatBoost to the `ensemble` and `gui-boost` extras and Plotly to the `ensemble` extra.
    - The `gui-boost` extra now uses the same Python-specific scikit-learn constraints as `ensemble`. The `gui-torch` extra includes torchvision, Pillow, Matplotlib, and seaborn for the tabular, sequence, and vision GUIs.

- NLP
    - Breaking change. `DragonNLP.svd_components` now accepts integers from `1` to `100` and defaults to `30`. Multi-term TF-IDF vocabularies use truncated SVD, bounded by the available training rows and vocabulary size. A one-term vocabulary keeps its single TF-IDF feature. Refit older artifacts created with `svd_components=None`.

- scaler
    - `DragonScaler` accepts `float32` and `float64` tensor inputs. `transform()` and `inverse_transform()` return `float32` on the input device.

- vision_transformers
    - Tiled inference now uses the saved inference transform recipe. Geometry tracking and coordinate restoration live in `vision_transformers`, where new geometric transforms can supply their own adapters.

- Third-party licenses
    - Added CatBoost, Kaleido, socksio, and SciPy to the license inventory. Identified Transformers as an indirect NLP dependency and removed the obsolete OmegaConf entry.
    - Corrected upstream links for imbalanced-learn, XGBoost, tqdm, openpyxl, and miceforest. Included the copyright notices and MIT terms for code adapted from PyTorch Tabular, NODE, pytorch-widedeep, and pytorch-fm.

### Fixed

- datasetmaster, models_vision
    - Object detection now keeps images with empty annotations and identifies the offending image and JSON file when a box or label is invalid. Bounding boxes use source-image pixels in `[left, top, right, bottom]` order.
    - Detection datasets now return unnormalized image tensors by default. `DragonFastRCNN` handles normalization, supports grayscale and RGBA inputs, and saves its normalization settings in the FinalizedFile. When normalizing in the dataset explicitly, set the model's `image_mean` to zeros and `image_std` to ones for every channel.
    - Fixed Faster R-CNN construction with pretrained weights and with non-RGB MobileNet backbones. Training from scratch works offline.

- trainer, trainer_parallel, evaluation
    - Detection validation computes loss without updating BatchNorm statistics or applying dropout. Invalid losses stop training before the optimizer step. Distributed validation excludes padded samples.
    - Detection evaluation writes overall and per-class COCO precision and recall with the actual foreground IDs, including sparse IDs. The `ML` extra now installs the COCO metrics backend.

- inference_vision, GUI_vision
    - Detection on PIL images, files, directories, and tiles uses the saved inference transforms to return boxes in source-image pixels. Overlays and the vision GUI use the same coordinates and class names. Tensor prediction methods return boxes in input-tensor pixels.

- SQL
    - `DragonSQL` now commits pending work on successful context exit and rolls it back on exceptions, including DataFrame writes. Failed bulk or DataFrame writes roll back to a savepoint, preserving earlier pending work when the caller handles the error.
    - `insert_many()` now matches values by column name even when dictionaries use different key orders. Rows with missing or extra keys are rejected before insertion.

- ETL_cleaning, data_exploration
    - Fixed pandas row filtering with duplicate index labels. Repeated pruning now respects protected target columns, including constant targets. Polars cleaning treats floating-point `NaN` as missing and normalizes it to null. Completeness thresholds are validated in the inclusive range `0` to `1`.
    - `DragonColumnCleaner.preview()` preserves configured range checks after a failed numeric preview. `DragonDataFrameCleaner` rejects invalid `rule_batch_size` values. `DragonFaultyEntryManager` skips missing target columns without modifying the caller's dictionary.

- ETL_cleaning
    - Tabs, newlines, and zero-width spaces between words now collapse to one space. Both `North\tEast` and `North \n East` clean to `North East`.
    - Full-width Latin letters retain their case when `all_lowercase=False` (`ａＢ` → `aB`).
    - Preserved joiners and variation selectors within text and emoji, keeping sequences such as `👩‍🔬` intact. Cells containing only these marks or whitespace become null.

- ETL_engineering
    - Fixed `binarize_single_column()` so the binary result replaces the requested column under its original name.
    - Fixed `binarize_merge_columns()` so skipped nonnumeric columns are preserved and `drop_originals=True` retains the merged output when its name matches an input column.

- datasetmaster, models_sequence, inference_sequence
    - Fixed validation and test leakage in sequence-to-sequence datasets. Each target window now falls entirely within its own split. A requested holdout with fewer than `sequence_length` rows raises `ValueError`. Increase the holdout size or reduce `sequence_length` to produce a full window. Loading an older dataset trims windows that crossed a split boundary.
    - Fixed LSTM and Transformer feature indexing for exogenous inputs with embedding features. Column selection now follows the actual input layout after target columns are excluded.
    - Sequence inference now respects the saved feature- and target-scaling settings, including intentionally unscaled continuous inputs or targets.

- evaluation, trainer
    - Sequence-to-sequence classification and regression metrics now use every evaluated target position. Only large overall regression plots are sampled, using a fixed seed.
    - Mixed-target sequence evaluation now matches predictions to targets by name and inverse-transforms continuous values in the original target-column order. Categorical labels retain their class IDs.
    - Classification evaluation now aligns probability columns with class IDs when classes are absent or IDs are nonconsecutive. Ambiguous mappings raise an error. Single-class ROC AUC and Youden thresholds are reported as unavailable. Multilabel average precision is `1.0` for all-positive labels and `0.0` when there are no positives.

- trainer, trainer_parallel, callbacks
    - Training now detects empty or unusable loaders before optimizer updates. Distributed training checks batch counts across ranks and handles uneven validation partitions, including ranks with no local validation samples.
    - Distributed checkpoints now save and restore learning-rate scheduler state when configured. Checkpoints and v2 FinalizedFiles are published atomically so an interrupted write preserves the previous file.

- scaler, loss
    - `DragonScaler.fit_tensor()` rejects empty tensors and uses a standard deviation of one for single-sample or constant features.
    - `SegmentationFocalLoss` now excludes ignored class-index pixels from the mean denominator and returns a differentiable zero when every pixel is ignored.

- models_vision, inference_vision
    - `DragonFCN` and `DragonDeepLabv3` now load pretrained weights before adapting the classifier to the requested class count. Training uses the main segmentation head. Initializing without pretrained weights also skips the backbone download.
    - Binary classification overlays now show the probability of the displayed class. For example, a positive-class probability of `0.08` displays as `Negative (0.92)` when the negative class is predicted.

- vision_utilities
    - `inspect_folder()` now skips `tiling_manifest.json` and `inference_manifest.json` when counting non-image or corrupted files.

- outlier_detection, imputation, resampling
    - Isolation Forest and Local Outlier Factor now assign outlier flags by row position, preserving alignment when pandas index labels repeat.
    - `DragonImputationEvaluator` now verifies that original and imputed DataFrames have identical row indices in the same order before calculating metrics.
    - `DragonMultiResampler` now preserves input columns whose names collide with its temporary label-combination column.

### Removed

- GUI_tools, schema
    - Removed `dragon.GUI_tools`, including `DragonGUIFactory`, `DragonGUIConfig`, `DragonFeatureMaster`, `DragonGUIHandler`, and `catch_exceptions()`. Import the GUI class for your task from `dragon.GUI_ensemble`, `dragon.GUI_tabular`, `dragon.GUI_sequence`, or `dragon.GUI_vision`.
    - Removed `create_guischema_template()` and `make_multibinary_groups()` from `dragon.schema`. When migrating an old `GUISchema.json`, omit `presentation` to use the model's defaults, or recreate your display settings with `dragon.GUI_schema.DragonGUISchema`.

- ensemble_learning, ensemble_evaluation, ensemble_optimization, ensemble_inference
    - Removed the legacy training, evaluation, and optimization modules, including the PyTorch-based PSO optimizer. Replace `run_ensemble_pipeline()` with `DragonEnsembleTrainer.fit()` and use `evaluate()`, `learning_curve()`, or `shap_importance()` as needed.
    - `dragon.ensemble_inference` replaced `DragonEnsembleInferenceHandler` and `model_report()` with `DragonEnsembleInference`. The new loader requires an ensemble FinalizedFile produced by `DragonEnsembleTrainer.finalize()`. Legacy standalone estimator files use a different format.

- vision_utilities
    - Removed `make_tiled_dataset()`, `make_tiled_inference()`, and `reconstruct_mask_overlapped_tiles()`. Use `DragonTiler` for tile creation and reconstruction.

- plot_fonts
    - Removed `configure_cjk_fonts()`. Use the helper for the language being plotted.


## [28.6.0] 2026-11-09

### Added

- data_exploration:
    - `filter_subset_regex()`: New function to filter DataFrame rows based on regex patterns for specified columns, supporting case-insensitive matching and multiple patterns per column.


## [28.5.0] 2026-11-06

### Changed

- Renamed module `excel_handler` to `excel` and reorganized its implementation into focused, task-specific scripts.
- Consolidated workbook processing into `ExcelProcessor`, supporting validation, splitting, unmerging, vertical stacking, positional concatenation, and key-based joins.
- Made file discovery deterministic, optionally recursive, and aware of supported file formats.
- Standardized sheet selection, column ordering, missing-value handling, and type validation across pandas and Polars outputs.

### Added

- `load_dataframe_excel()` with sheet selection by name or index, multi-sheet concatenation, strict/union schemas, and optional source tracking.
- `load_workbook_dataframes()` and `yield_dataframes_from_excel()` for separate or sequential worksheet loading.
- `load_excel_header()`, `load_excel_with_schema()`, and `list_excel_sheets()`.
- `save_dataframe_excel()` and `save_workbook_dataframes()` with formatting options and worksheet append/replacement support.
- `ExcelReader` for reusable workbook access and `ExcelReadOptions` for shared configuration.
- `ExcelValidationReport` and `ExcelValidationIssue` for programmatic validation results.
- Standalone `unmerge_excel_cells()` and `split_excel_sheets()` utilities.
- Atomic file writes, explicit overwrite controls, and output collision checks.
- `python-calamine` and `xlsxwriter` dependencies in the Excel extra; raised the minimum `openpyxl` version to `3.1.5`.

### Fixed

- Schema validation checking the active worksheet instead of the first worksheet.
- Legacy `.xls` files being routed to an incompatible reader.
- Duplicate-column suffixes colliding with existing column names.

### Deprecated

- Legacy merge, validation, and unmerge/split functions in favor of `ExcelProcessor`.


## [28.4.2] 2026-11-02

### Fixed

- inference:
  - Safely copy read-only NumPy inputs before tensor conversion in tabular and chained inference, preventing PyTorch warnings and unsafe memory sharing.
  - Handle NumPy views with negative strides by copying them before conversion.

- inference_sequence:
  - Safely convert read-only and negative-stride NumPy inputs during batch prediction and autoregressive/exogenous forecasting.
  - Copy future exogenous inputs before in-place scaling to prevent unintended changes to source DataFrames.


## [28.4.1] 2026-10-31

### Fixed

- Added missing dependency `socksio` to the [NLP] extra group. To support huggingface model downloads.


## [28.4.0] 2026-10-30

### Changed

- models:
    - Updated `Embedding1dLayer` and `Embedding2dLayer` in `_models_advanced_helpers.py` to natively support NLP embeddings via dedicated linear projections, bypassing Batch Normalization.
    - Modified `_FeatureTokenizer` in `_dragon_tabular.py` to isolate NLP features, preventing them from being processed by Gaussian Fourier Features which would destroy their semantic geometry.
    - Updated `__init__`, `forward` methods across `DragonNodeModel`, `DragonAutoInt`, `DragonGateModel`, and `DragonTabNet` to correctly intercept, project, and concatenate NLP embedding tensors with standard tabular features.
    - Updated `data_aware_initialization` in `DragonNodeModel` to account for projected NLP features when calculating the input feature dimension for the first layer.
    - Updated `_get_finetune_components` in `DragonTabNet` to explicitly expose the new NLP projection layers, ensuring full compatibility with the `DragonFinetuner`.

- models_sequence:
    - Added `nlp_project_dim` and `nlp_dropout` parameters to `DragonSequenceLSTM` and `DragonSequenceTransformer` initialization.
        - Implemented a dedicated `nlp_projection` block (`Linear -> ReLU -> Dropout`) to compress dense text embeddings before they merge with the main sequence backbone, preventing high-dimensional NLP features from dominating the sequence models.
        - Updated `self.in_features` calculation to account for the projected NLP dimensions rather than the raw column count.
        - Modified `_get_finetune_components` in both models to explicitly expose the new NLP projection layers, ensuring full compatibility with the `DragonFinetuner`.

- schema:
    - Added `embedding_feature_names: Optional[tuple[str, ...]]` to the `FeatureSchema` NamedTuple to formally separate dense NLP embeddings from standard continuous features.
    - Modified `finalize_feature_schema` in `_schema_ops.py` to accept an `embedding_columns` argument, routing these specific features to the new schema attribute.
    - Updated `prepare_schema_from_json` in `_schema_load_ops.py` to safely load the new `embedding_feature_names` attribute while defaulting to `None` for backward compatibility with older saved models.
    - Added `save_embedding_features` method to the `FeatureSchema` class to save the NLP feature artifacts independently.
    - Updated `enforce_schema_dtypes` to include the new `embedding_feature_names` attribute when validating and enforcing schema compliance on DataFrames.

- chain:
    - Updated `derive_next_step_schema` in `_update_schema.py` to correctly retain and pass `embedding_feature_names` to the new `FeatureSchema`, preventing the loss of embedding tracking during multi-step model chaining.

- inference_sequence:
    - Optimized `forecast` methods in `_autoregressive_inference.py` and `_exogenous_inference.py` to bypass full-width zero-padded dummy tensors during scaling. 
    - The scaling logic now selectively applies transformations only to explicitly mapped continuous exogenous features, preventing redundant computations on high-dimensional NLP embeddings and significantly improving inference speed.

- optimization_tools:
    - Updated `create_optimization_bounds` in `_optimization_bounds.py` to automatically clamp the upper and lower bounds of embedding features to `[0.0, 0.0]`. 
    - This freezes embeddings during EvoTorch genetic optimization, preventing invalid mutations to individual vector dimensions and preserving their semantic context.

- VIF:
    - Added an `include_embeddings` flag (default `False`) to `compute_vif()` in `_dragon_vif.py`, allowing users to optionally exclude high-dimensional embeddings from computationally expensive correlation matrix inversions.
    - Fixed a bug in `drop_vif_based` to ensure `embedding_feature_names` are properly retained when instantiating the updated `FeatureSchema` after dropping collinear features.

- trainer:
    - Added the keyword-only `plot_n_best: Optional[int] = 20` parameter to `explain_captum` across standard, sequence, and distribution trainers, and to `explain_shap` in `DragonTrainer`.
    - Forwarded `plot_n_best` to the corresponding evaluation functions while preserving compatibility with existing positional arguments.

- evaluation:
    - Added `plot_n_best` to `shap_summary_plot` and the deprecated `multi_target_shap_summary_plot`, controlling the number of top features displayed in bar and dot plots through SHAP's native `max_display` parameter.
    - Defaulted to the top 20 features, with `None` explicitly displaying all features. Added validation requiring a positive integer or `None`.
    - Preserved full-feature SHAP calculations and complete CSV reports regardless of the plot limit.

- evaluation_captum:
    - Replaced the hard-coded top-20 bar chart limit with `plot_n_best` in `captum_feature_importance` and `captum_sequence_feature_importance`.
    - Applied the same per-target feature selection to sequence heatmap rows and global bar charts, ranking features by mean absolute attribution.
    - Defaulted to the top 20 features, with `None` displaying all features. Added validation requiring a positive integer or `None`.
    - Preserved complete CSV reports, attribution calculations, and percentage denominators across all features. Sequence temporal lag plots continue to aggregate all features independently of the plot limit.

- datasetmaster:
    - Optimized random splitting in `_base_datasetmaster.py` to split row indices before selecting dataframe subsets, preserving the existing random seed, split sizes, and row order.
    - Replaced the full temporary tensor dataset used for feature-scaler fitting with batched dataframe access, preserving the existing `DragonScaler` algorithm and fitting batch size.
    - Added chunked feature and target transformations into preallocated tensors, reducing temporary memory allocations while preserving scaling rules, output shapes, and task-specific label dtypes.
    - Updated `DragonDataset` and `DragonDatasetMulti` in `_datasetmaster.py` to reuse prepared tensors without additional full-data copies and release construction intermediates earlier.
    - Updated `_BaseSequenceDataset` in `_base_sequence_dataset.py` to reuse internally owned float32 tensor storage through NumPy views, avoiding redundant conversions while preserving chronological splitting and sequence-window behavior.
    - Made `last_dataset_sequence` an independent copy of the final window, preventing it from retaining the entire source dataframe.
    - Preserved public constructor signatures, dataset metadata, and access through `train_dataset`, `validation_dataset`, and `test_dataset`.

### Added

- schema:
    - Added `extract_embedding_features()` to `_schema_ops_b.py` to subset a DataFrame to include only the embedding features defined in a `FeatureSchema`. This function complements the existing continuous and categorical feature extractors.

- New module: "NLP"
    - Added `DragonNLP` to convert raw text columns into numerical features for tabular and sequence models, combining text statistics, TF-IDF with optional TruncatedSVD, and SentenceTransformer embeddings.
    - Added consistent float32 output across `fit_transform()`, `transform()`, and empty-input results, with matching fitted-schema and saved-state validation.
    - Retained configurable internal TF-IDF computation precision through `tfidf_dtype`, independently of the float32 output format.
    - Reduced peak memory usage by converting lexical features to float32 before dense output assembly and releasing intermediate matrices before embedding generation.
    - Included pandas and Polars support, fitted-state serialization, and feature-name export.


## [28.3.0] 2026-10-21

### Changed

- Modules renamed:
    - 'ML_callbacks' -> 'callbacks'
    - 'ML_chain' -> 'chain'
    - 'ML_datasetmaster' -> 'datasetmaster'
    - 'ML_evaluation' -> 'evaluation'
    - 'ML_evaluation_captum' -> 'evaluation_captum'
    - 'ML_finetune' -> 'finetune'
    - 'ML_inference' -> 'inference'
    - 'ML_inference_diffusion' -> 'inference_diffusion'
    - 'ML_inference_sequence' -> 'inference_sequence'
    - 'ML_inference_vision' -> 'inference_vision'
    - 'ML_loss' -> 'loss'
    - 'ML_models' -> 'models'
    - 'ML_models_diffusion' -> 'models_diffusion'
    - 'ML_models_sequence' -> 'models_sequence'
    - 'ML_models_vision' -> 'models_vision'
    - 'ML_optimization' -> 'optimization'
    - 'ML_scaler' -> 'scaler'
    - 'ML_trainer' -> 'trainer'
    - 'ML_trainer_parallel' -> 'trainer_parallel'
    - 'ML_vision_transformers' -> 'vision_transformers'
    - 'ML_vision_utilities' -> 'vision_utilities'
    - 'IO_tools' -> 'IO'

- outlier_detection:
    - Isolation Forest and Local Outlier Factor:
        - Renamed `continuous_columns` and `categorical_columns` arguments to `treat_as_continuous` and `treat_as_categorical` in the mixed data wrapper functions and helper.
        - Implemented heuristic-first column inference for mixed data: undeclared columns are now automatically categorized as continuous or categorical based on their pandas data types.
        - Updated `_prepare_numeric_data` to explicitly coerce user-provided columns to numeric types using `pd.to_numeric(errors='coerce')` instead of dropping non-numeric inputs.

- IO (IO_tools):
    - `compare_lists()` moved to module `utilities`.

### Fixed

- optimization (ML_optimization):
    - Fixed a bug in the `DragonOptimizer` and `DragonParetoOptimizer` classes where the `treat_as_categorical` parameter was not being passed correctly to the `plot_value_distributions()` function.


## [28.2.0] 2026-10-17

### Added

- ML_loss:
    - `OrdinalEMDLoss`: A new loss function for ordinal classification tasks. 

### Changed

- data_exploration:
    - `encode_classification_target()`: Now accepts an optional `explicit_order` parameter to allow users to specify a strict order for ordinal categories, preventing incorrect alphabetical sorting.

### Fixed

- Core:
    - Fixed a bug in the `ClassNameMixin` where the `class_name` property was not correctly returning the class name for subclasses. The property now accurately retrieves the class name for any object that inherits from `ClassNameMixin`.


## [28.1.0] 2026-10-16

### Added

- utilities:
    - Added new functions for Parquet file handling:
        - `load_parquet_dataframe()`: Loads a Parquet file into a Pandas or Polars DataFrame.
        - `load_parquet_header()`: Loads only the header of a Parquet file and returns the column names as a tuple.
        - `load_parquet_with_schema()`: Loads a Parquet file into a Pandas DataFrame while enforcing a specified schema.
        - `save_parquet_dataframe_filename()`: Saves a Pandas or Polars DataFrame to a Parquet file with an optional filename suffix.
        - `save_parquet_dataframe()`: Saves a Pandas or Polars DataFrame to a Parquet file at a specified path.
        - `save_parquet_with_schema()`: Saves a Pandas or Polars DataFrame to a Parquet file while enforcing a specified schema.

### Changed

- utilities:
    - `save_dataframe_filename()`: Using 'empty_as_nan=True' now transforms empty strings to `np.nan` before saving, but only for columns with string data types. This prevents edge-case errors when trying to convert non-string object columns.


## [28.0.0] 2026-10-16

Updated package to support Python 3.13, Python 3.14.

Updated third-party licenses references.

Updated README.md to reflect the changes.

Added base dependencies for the package:
    - "numpy>=2.0",
    - "pandas>=3.0",
    - "polars>=2.0",
    - "pyarrow",
    - "joblib",
    - "colorlog"

### Changed

- data_exploration:
    - `encode_classification_target()`: Replaced the `save_dir` and `suffix` parameters with a single `save_path` parameter to specify the exact file path for saving the class map JSON. This change simplifies the function signature and provides more flexibility in specifying the output location.
    - Added `is_bool_dtype()` checks to all functions that validate numeric columns in DataFrames. This ensures that boolean columns are not mistakenly treated as numeric.
    - Cast all numeric columns to `float` before plotting in functions that generate histograms, boxplots, and correlation heatmaps. This prevents errors when using Pandas nullable types (e.g., `Int64`, `Float64`) with Seaborn and Matplotlib.
    - `plot_value_distributions()`: Replaced the `categorical_columns` parameter with `treat_as_categorical`, which allows users to explicitly specify columns to be treated as categorical, bypassing auto-detection individually without affecting other columns.

- ML_configuration:
    - `DragonTrainingConfig`:
        - Split `target` and `targets` properties to retrieve the target column name(s) for training.
        - Added `to_dict()` method to return a dictionary representation of the configuration, converting `Path` and `FeatureSchema` objects to strings for easier serialization and logging.

### Added

- ML_datasetmaster:
    - Added `number_of_classes` property to `DragonDataset` to retrieve the number of classes in classification tasks. This property returns the length of the `class_map` and provides a warning if accessed for non-classification tasks.
    - Added `kind` property to the base class `_BaseDragonDataset`, this is also saved and loaded in the bundle.

## [27.1.1] 2026-10-14

### Fixed

- Set pyarrow version to <26.0.0 to maintain compatibility with Numpy 1.x versions.


## [27.1.0] 2026-10-14

### Changed

- schema:
    - Updated `finalize_feature_schema()` to accept `list` or `tuple` for the `features` argument in addition to `pd.DataFrame`.
    - Added `null_as: Optional[int]` parameter to `apply_feature_schema()` to safely isolate and manage original null values during encoding.
    - Added `unknown_label: str` parameter to `reconstruct_from_schema()` to decode unmapped integers without overwriting original nulls.
    - Added strict validation in `reconstruct_from_schema()` to raise a `ValueError` if feature and target lists overlap.


## [27.0.0] 2026-09-23

### Changed

- ML_callbacks:
    - Extended `DragonPatienceEarlyStopping` to accept `"both"` as a `monitor` metric to track the sum of training and validation losses.
    - Extended `DragonPlateauScheduler` to accept `"both"` as a `monitor` metric to track the sum of training and validation losses.
    - `DragonModelCheckpoint`
        - Renamed checkpoint files saved during training.
        - The `best_score` saved in the checkpoint now reflects the global best score so far, rather than the current epoch's score.

- ML_trainer:
    - Reorganized the order of callbacks in the base trainer to ensure that state-mutating callbacks (like early stopping and learning rate schedulers) are executed before checkpointing and history recording.
    - Minor optimizations to reduce code duplication and improve maintainability.

### Added

- ML_configuration:
    - `DragonDDPConfig`: New configuration class to initialize the new distributed data parallel trainer class.

- ML_callbacks: 
    - Added private callback classes to use internally with the new DDP trainer:
        - `DDPProgressBar`,
        - `DDPHistory`,
        - `DDPModelCheckpoint`,
        - `DDPPatienceEarlyStopping`,
        - `DDPPlateauScheduler`

- New module: "ML_trainer_parallel" for distributed data parallel training with PyTorch DDP.
    - `_BaseParallelTrainer`: Base class for DDP training, handling model, optimizer, and configuration.
    - `DragonTrainerDDP`, for tabular and general tasks.
    - `DragonDistributionTrainerDDP`, for distributional regression tasks.
    - `DragonSequenceTrainerDDP`, for sequence prediction tasks.
    - `DragonVisionTrainerDDP`, for segmentation and image classification tasks.
    - `DragonDetectionTrainerDDP`, for object detection tasks.

### Fixed

- ML_trainer:
    - Fixed a bug in the `_validation_step()` method of `DragonDetectionTrainer` where BatchNorm and Dropout layers were not properly set to evaluation mode during validation. This was also added to the `_validation_step()` method of `DragonDetectionTrainerDDP` to ensure consistent behavior across both single-GPU and distributed training scenarios.

### Removed

- ML_trainer:
    - Removed the `extra_callbacks` parameter from the `__init__()` method of all trainer classes. All future callback implementations will be explicitly added and handled.


## [26.12.1] 2026-09-12

### Fixed

- ETL_engineering:
    - Updated all transformer classes to use latest Polars syntax and enhance robustness.


## [26.12.0] 2026-09-12

### Changed

- ETL_engineering:
    - `DragonTransformRecipe.add()`: Updated to allow `transform` to be `None`. This enables users to keep the column as is or perform simple column renaming without specifying a transformation function.

### Added

- ETL_engineering:
    - `DragonTransformRecipe.recipe_status()`: New method to provide a summary of the expected transformation steps in the recipe for the input columns.
    - Binarization functions based on Polars backend:
        - `binarize_single_column()`: Binarizes a single numeric column based on a specified threshold.
        - `binarize_columns()`: Binarizes multiple numeric columns in a DataFrame based on individual thresholds.
        - `binarize_merge_columns()`: Binarizes multiple numeric columns and merges them into a single output column, optionally dropping the original columns.

- utilities:
    - `load_dataframe_as_dict()`: Loads a CSV file and converts it into a dictionary containing only non-null values for each column.

### Fixed

- ETL_engineering:
    - `DragonTransformRecipe.add()`: Will block duplicate input columns in the recipe. Such cases should be handled by creating a custom function that chains multiple transformations together or by using several DragonProcessor pipeline stages.


## [26.11.0] 2026-09-11

### Added

- ETL_cleaning:
    - `DragonFaultyEntryManager`: New class to manage and clean DataFrames by tracking faulty entries. It provides methods to locate specific cell values, apply fixes, or drop invalid rows and columns while maintaining synchronized state tracking. This class works on single-level indexed DataFrames with unique indices to ensure accurate tracking of faulty entries.

- utilities:
    - `load_dataframe_header()`: New function to efficiently read only the header of a CSV file without loading the entire dataset into memory. Returns a tuple containing the list of column names and the number of columns. This function is useful for quickly inspecting the structure of large CSV files.

### Changed

- utilities:
    - `create_translation_template()`, `audit_column_translation()`: Updated to use `load_dataframe_header()` when the input is a file path, allowing for efficient retrieval of column names without loading the full dataset into memory.

### Fixed

- ETL_engineering
    - Moved docstrings from class to __init__() method in several transformer classes to improve documentation.


## [26.10.0] 2026-09-09

### Added

- ETL_cleaning:
    - `DragonColumnCleaner`: New parameter `verify_numerical`, checks if column is numerical, also allowing nulls. It works only with the `preview()` method. It is automatically used when `verify_continuous_range` is passed.

### Changed:

- ETL_cleaning:
    - `DragonColumnCleaner`
        - Parameter `case_insensitive` has been renamed to `regex_case_insensitive` for clarity.
        - Parameter `rules` has been renamed to `regex_rules` for clarity.

### Fixed

- ETL_cleaning:
    - `_basic_clean.py`: Added a check for empty DataFrames after the cleaning process. If the resulting DataFrame is empty or has zero width, an error is logged and a `ValueError` is raised to alert users to potential issues with input data or parameters.


## [26.9.0] 2026-09-09

### Added

- ML_evaluation_captum:
    - Added `wrap_text_width` parameter to `captum_feature_importance()` and `captum_sequence_feature_importance()` functions to allow users to control the maximum character width for feature names in plots. Longer names will be wrapped for better readability.

- ML_trainer:
    - Added `wrap_text_width` parameter to `explain_captum()` methods in `DragonTrainer`, `DragonSequenceTrainer`, and `DragonDistributionTrainer` classes to allow users to control the maximum character width for feature names in Captum feature importance plots. Longer names will be wrapped for better readability.

- utilities:
    - Added `empty_as_nan` parameter to `load_dataframe()`, `load_dataframe_with_schema()`, and `load_dataframe_greedy()` for consistent whitespace-to-null conversion across Pandas and Polars DataFrames.
    - Added `empty_as_nan` parameter to `save_dataframe()`, `save_dataframe_filename()`, and `save_dataframe_with_schema()` for consistent whitespace-to-null conversion across Pandas and Polars DataFrames.
    - Added `_validate_csv_columns()` private helper in `_utility_save_load.py` to efficiently pre-validate requested columns in `load_dataframe()` by reading only the CSV header.


## [26.8.0] 2026-09-08

### Added

- Core:
    - Added `ClassNameMixin` to provide a standardized way to retrieve the class name of any object using the property method `class_name`, enhancing introspection and logging capabilities across the package.

- ML_loss:
    - All loss classes now inherit from `ClassNameMixin`, enabling consistent retrieval of class names for logging and debugging purposes.

- ML_callbacks:
    - All callback classes now inherit from `ClassNameMixin`, allowing for standardized class name retrieval.

- ML_configuration:
    - Added "wrap_text_width" to the following configuration classes:
        - `FormatAutoencoderMetrics`
        - `FormatTabularDiffusionMetrics`
        - `FormatBinaryClassificationMetrics`
        - `FormatMultiClassClassificationMetrics`
        - `FormatBinaryImageClassificationMetrics`
        - `FormatMultiClassImageClassificationMetrics`
        - `FormatBinarySegmentationMetrics`
        - `FormatMultiClassSegmentationMetrics`

- ML_evaluation:
    - Added support for the `wrap_text_width` config parameter in the following functions:
        - `autoencoder_metrics()`
        - `dit_generation_metrics()`
        - `classification_metrics()`
        - `segmentation_metrics()`

### Changed

- ML_models:
    - `_ArchitectureHandlerMixin` now inherits from `nn.Module`, `ClassNameMixin`, and `ABC`, allowing all models that use this mixin to benefit from PyTorch's module functionalities and standardized class name retrieval.

- ML_trainer:
    - `.save_training_log()` method in all trainer classes now automatically attempts to save callback class names and criterion class names in the training log JSON file, providing additional context for the training configuration.

- IO_tools:
    - `train_logger()` now accepts an optional `extra_info` parameter, allowing users to include additional information in the training log JSON file.

- ML_inference_diffusion:
    - `DragonDiTGuidedGenerator.generate_multi()`, changed the "batch_per_step" parameter to "batch_size" to accept the total number of samples to generate across all targets, rather than per target. The function now automatically distributes the total batch size evenly across the specified target range, with any remainder distributed to the first few targets.

### Fixed

- ML_models_diffusion:
    - Fixed a `UserWarning` in `DragonAutoencoderV2` by explicitly setting `enable_nested_tensor=False` in the `TransformerEncoder` to resolve a conflict with `norm_first=True`.
    - Upgraded `DiTBlockFlashV2` to use PyTorch's native `nn.RMSNorm` instead of a custom implementation for improved performance and cleaner code.

- ML_trainer:
    - Fixed a crash in `DragonAutoencoderTrainer` when `use_torch_compile=True` by moving the V2 architecture type check to initialization, preventing the compiled module wrapper from breaking the forward pass logic.
    - `DragonTabularDiTTrainer`, the override of `to_device()` now accepts a `verbose` to mirror the base class signature.

- ML_evaluation:
    - Minor tweaks to enhance plot aesthetics and readability in `dit_generation_metrics()`, `autoencoder_metrics()`, and `regression_metrics()`.

### Removed

- Module "model_configuration" has been deprecated and removed.


## [26.7.0] 2026-09-07

### Added

- utilities:
    - `merge_dataframes_horizontal()`: Introduces independent `allow_varying_lengths` and `force_index_match` flags to strictly control row alignment and sentinel selection.
    - `merge_dataframes_vertical()`: Includes a `strict_mode` flag to safely handle datasets with varying column sets.

### Removed

- utilities:
    - `merge_dataframes()`: Replaced by the strictly directional horizontal and vertical functions to prevent ambiguous Pandas outer-join behaviors and improve overall robustness.


## [26.6.1] 2026-08-25

### Fixed

- ML_vision_utilities:
    - `count_mask_pixels_by_class()`: Fixed a bug where the image would be closed before the array was stored.


## [26.6.0] 2026-08-24

### Added

- New module: "ML_vision_utilities" for vision related tasks.
    - `count_mask_pixels_by_class()` to safely calculate class pixel distributions across "L" and "P" mode masks.
    - `convert_masks_mode()` to safely transition segmentation masks between "L" (grayscale) and "P" (palette) modes without data loss.

### Changed

- Moved functions from "ML_vision_transformers" to "ML_vision_utilities" for better modularity and separation of concerns:
    - `make_tiled_dataset()`
    - `make_tiled_inference()`
    - `reconstruct_mask_overlapped_tiles()`
    - `merge_masks()`
    - `merge_masks_with_inferred_class()`
    - `inspect_folder()`
    - Updated `merge_masks()` and `merge_masks_with_inferred_class()` to output standard "P" mode images with an embedded color palette for easier visual inspection.

- ML_datasetmaster:
    - `DragonDatasetSegmentation` Modified inner dataset class `_SegmentationDataset` loading pipelines to natively support "P" mode mask extraction, preventing destructive Pillow grayscale conversions and preserving exact class IDs.


## [26.5.0] 2026-08-23

### Added

- ML_datasetmaster:
    - Added `transform_recipe` attribute to `_BaseVisionDataset` to securely persist the transformation recipe in memory state.
    - Added `_populate_transform_recipe()` method to `_BaseVisionDataset` to assemble the recipe dictionary, including task names and pipelines.
    - Added `load_and_configure_transforms()` method to `_BaseVisionDataset` to load a JSON recipe, parse the configuration arguments, and dynamically apply them to the datasets with support for `**override_kwargs`.
    - Added `VisionTransformRecipeKeys.CONFIGURATION` to the saved recipe dictionary to capture and self-document the exact parameters used during configuration.
    - Added `save_dataset_manifest()` method to `_BaseVisionDataset` to securely persist the complete dataset state (relative source paths, split configurations, class maps, and transform recipes) to a JSON file.
    - Added `from_manifest()` class method to `DragonDatasetImageClassification`, `DragonDatasetObjectDetection`, and `DragonDatasetSegmentation` for exact and safe dataset reconstruction bypassing tensor serialization.
    - Added state tracking attributes (`_creation_mode`, `_source_paths`, `_split_config`, `_callable_requirements`) to `_BaseVisionDataset` to support robust manifest generation.
    - Added explicit validation in `DragonDatasetImageClassification.from_manifest()` to require and inject un-serializable callables (`pre_transforms`, `extra_train_transforms`) if the manifest indicates they were used during creation.
    - Added new property `image_channels` to `_BaseVisionDataset` to dynamically determine the number of channels in the dataset images, returning an integer value (1 for grayscale, 3 for RGB, etc.).

- ML_vision_transformers:
    - Added `_load_recipe()` helper function in `_core_transforms.py` to isolate JSON parsing from PyTorch object reconstruction.

### Changed

- ML_datasetmaster:
    - Streamlined `save_transform_recipe()` in `_BaseVisionDataset` to strictly handle file validation and saving of the populated `transform_recipe` attribute.
    - Promoted `configure_transforms()` to an abstract method in `_BaseVisionDataset` to enforce a unified configuration contract across subclasses.
    - Updated `configure_transforms()` in `DragonDatasetObjectDetection`, `DragonDatasetSegmentation`, and `DragonDatasetImageClassification` to capture parameters into `self._config_kwargs`.

- ML_vision_transformers:
    - Refactored `_load_recipe_and_build_transform()` in `_core_transforms.py` to call the new `_load_recipe()` helper internally, maintaining full backward compatibility.
    - `inspect_folder()`: Added `save_dir_log` parameter to allow users to specify a custom directory for saving the inspection log file. If not provided, the log will be saved at the same level as the inspected folder.

### Removed

- ML_datasetmaster:
    - Removed common method `images_per_dataset()` from `_BaseVisionDataset` and all subclasses. This method was redundant and not widely used, and its functionality can be easily achieved through standard dataset length checks.


## [26.4.0] 2026-08-22

### Added

- ML_trainer:
    - Added `use_torch_compile` parameter to the `fit()` method in all trainer classes. When set to `True`, the model will be compiled using `torch.compile()` for potential performance improvements. This feature is only available in PyTorch 2.0 and above, and is not supported on MPS devices. After the training loop, the model will be decompiled to ensure compatibility with subsequent operations.

- ML_callbacks:
    - `DragonModelCheckpoint`: Updated to always save the model's state dictionary from the base model (uncompiled) when `use_torch_compile=True` is used during training. This ensures that the saved checkpoint is compatible and avoids issues with compiled models.

## [26.3.2] 2026-08-22

### Changed

- ML_datasetmaster:
    - `DragonDatasetImageClassification`, `DragonDatasetObjectDetection`, and `DragonDatasetSegmentation`: removed self instance return from methods, removing chainable calls to favor explicit method calls and clearer code structure.

- ML_trainer:
    - The method `.fit()` in all trainer classes now requires strict keyword arguments. Removed default values for `epochs` and `batch_size`, must be explicitly provided.

### Fixed

- ML_loss:
    - All loss modules have been revamped to closely mirror standard implementations in well-known libraries like PyTorch and MONAI.

- ML_evaluation_captum:
    - `captum_segmentation_heatmap()`: Fixed a plot object return leak, the function now properly closes the figure after saving.


## [26.3.1] 2026-08-21

### Changed

- ML_evaluation:
    - `plot_losses()`: 
        - Forced the x-axis (epochs) to display only integer values using `MaxNLocator`.
        - Dynamically adjusted the x-axis starting limit based on the skipped epochs.
        - Implemented random selection from predefined color groups for the training loss, validation loss, and learning rate plots.


## [26.3.0] 2026-08-21

### Added

- ML_trainer:
    - Added a `_move_criterion_to_device` helper in `_BaseDragonTrainer` to automatically synchronize loss functions with the active device (e.g., CUDA, MPS) during `fit()` and `to_device()`.
    - Updated `DragonTrainer`, `DragonVisionTrainer`, `DragonDistributionTrainer`, and `DragonSequenceTrainer` to move their respective `criterion` to the target device upon initialization, ensuring hardware compatibility for custom loss modules with internal registered buffers.

### Changed

- ML_trainer:
    - Optimized `DragonSequenceTrainer` to resolve `"auto"` criterions into explicit PyTorch loss modules during initialization rather than evaluating them dynamically on every batch inside the `_compute_loss` loop.
    - Updated the `fit()` method in `_BaseDragonTrainer` (globally) to use `self.to_device(str(self.device))`. This ensures that the model, criterion, and optimizer states are fully synchronized to the target device before the training loop starts.


## [26.2.0] 2026-08-21

### Added

- New module: "ML_loss"
    - **Classification Losses**: `ClassificationFocalLoss`, `PolyLoss`, and `AsymmetricLoss`. Compatible with both binary and multi-class classification tasks for standard and image classification projects.
    - **Regression Losses**: `LogCoshLoss`, `QuantileLoss`, and `WingLoss`. Compatible with regression and multi-target regression tasks.
    - **Segmentation Losses**: `DiceLoss`, `GeneralizedDiceLoss`, `SegmentationFocalLoss`, `DiceFocalLoss`, `TverskyLoss`, and `FocalTverskyLoss`. Compatible only with multi-class image segmentation tasks.
    - **Internal Base Components**: `_BaseClassificationLoss`, `_BaseDiceLoss`, and reduction utility helpers.

- resampling:
    - `DragonResampler`: Added missing docstrings.

## [26.1.1] 2026-08-20

### Changed

- Module "imputation_tools" renamed to "imputation" for simplicity and clarity. All imports should now reference `dragon.imputation` instead of `dragon.imputation_tools`.
    - `DragonImputationEvaluator`:
        - methods `compute_continuous_metrics()` and `compute_categorical_metrics()` have been renamed to `evaluate_continuous()` and `evaluate_categorical()` and now require a `save_dir` parameter to specify where to save the evaluation metrics as a CSV file.
        - enhanced performance by using pandas native methods 'align()' and 'loc[]' where necessary.


## [26.1.0] 2026-08-19

### Added

- schema:
    - `FeatureSchema.categorical_indices`: New property to retrieve the indices of categorical features in the schema as a tuple.
    - Added `reorganize_columns_to_schema()` to reorder DataFrame columns to match a `FeatureSchema`.
    - Added a new script `_schema_ops_b.py` containing the following helper functions:
        - `validate_schema_match()`: Validates feature presence and explicit column order against the schema.
        - `extract_continuous_features()`: Subsets a DataFrame to include only continuous features.
        - `extract_categorical_features()`: Subsets a DataFrame to include only categorical features.
        - `enforce_schema_dtypes()`: Safely enforces column data types with a `categorical_as` parameter to control categorical casting ("int" or "str").

- New module: "imputation_tools" for evaluating imputation quality.
    - `DragonImputationEvaluator`: New class to evaluate the quality of imputed datasets against the original dataset. It provides methods to compute distributional and statistical metrics for both continuous and categorical features, allowing users to assess the effectiveness of their imputation strategies.


## [26.0.1] 2026-08-17

### Removed

- path_manager:
    - `DragonPathManager`: Removed the method `register_subdirs()` as it was redundant and not widely used.

### Fixed

- path_manager:
    - `DragonPathManager`: 
        - Robustness improvements for handling edge cases.
        - Added dunder methods to prevent deletion of registered paths via `del PM.key`.
    - Logging: Added quotes around directory paths to improve clarity in log messages all over the module functions.


## [26.0.0] 2026-08-14

### Changed

- **Breaking Change**: Renamed the root import directory from `ml_tools` to `dragon`. All package imports must now reference the `dragon` namespace (e.g., `from dragon.[module] import ...`).
- Updated package discovery in build configuration to target the new `dragon` directory.


## [25.6.0] 2026-08-13

### Added

- path_manager:
    - `list_files_by_extension_global()`: New function to recursively search for files with a specific extension across all subdirectories of a given directory. This function provides an optional 'depth' parameter to limit the search depth, and a 'verbose' parameter to control the level of logging output.
    - `get_file_hash()`: New function to compute the hash of a file using a specified algorithm.
    - `get_size()`: New function to calculate the size of a file or directory in a human-readable format or optionally as raw bytes.
    - `find_duplicate_files()`: New function to find duplicate files in a robust manner.

### Changed

- ML_utilities:
    - `DragonArtifactFinder`: No longer loads the `FeatureSchema` object. The `load_schema` parameter and the `feature_schema` property have been removed from the class. Users are now encouraged to load the `FeatureSchema` object directly using its own methods if needed. This change simplifies the artifact finder and reduces unnecessary dependencies on schema loading.

- ML_finetune:
    - `DragonFinetuner._set_requires_grad()`: Changed from a static method to an instance method for consistency with the class design.


## [25.5.0] 2026-08-11

### Changed

- ML_evaluation:
    - `sequence_to_sequence_regression_metrics()` and `sequence_to_sequence_classification_metrics()`, streamline the save directory structure by removing the redundant "overall_metrics" subdirectory. The overall metrics will now be saved directly in the specified `save_dir`, simplifying the directory hierarchy and making it easier to locate the overall evaluation results.

### Added

- ML_evaluation:
    - All metrics scripts now save the original `.txt` report with an additional `.csv` version for easier programmatic access and analysis. The CSV files contain the same information as the text reports, structured in a tabular format for convenient data manipulation and visualization.


## [25.4.3] 2026-08-10

### Fixed

- ML_evaluation:
    - `dit_generation_metrics()`, added "cut=0" to the `sns.kdeplot()` calls to prevent the visualization of nonexistent tails in the KDE plots, ensuring that the density plots accurately reflect the data distribution without misleading extensions beyond the actual data range.


## [25.4.2] 2026-08-10

### Fixed

- ML_evaluation:
    - Add subsampling strategy to `sequence_to_sequence_regression_metrics()`, and `sequence_to_sequence_classification_metrics()` to prevent the creation of massive SVG plot files.
    - Regression metrics, set an explicit "precision=2" in `pd.qcut()` and `pd.cut()` to avoid plots with excessive decimal places in the bin labels, improving readability and aesthetics.


## [25.4.1] 2026-08-09

### Changed

- ML_models_sequence:
    - `DragonSequenceTransformer`: 
        - Renamed the following parameters and attributes for clarity:
            - `nhead` -> `heads`
            - `d_model` -> `embedding_dim`
        - Explicitly set `enable_nested_tensor=False` in the `nn.TransformerEncoder` to ensure compatibility and avoid warnings about nested tensor support.

- data_exploration:
    - Enhanced logging in the functions `split_features_targets()` and `split_continuous_binary()`.
    - `plot_target_temporal_analysis()`: enhanced parameter validation and added the 'max_lag' value to the plot filename for better traceability.

### Fixed

- ML_evaluation_captum:
    - `captum_sequence_feature_importance()`: Fixed the x-ticks rotation logic to smartly rotate based on the number of sequence bins used, improving readability for plots with no bins.


## [25.4.0] 2026-08-08

### Added

- ML_trainer:
    - `.get_history_dict()` method added to all trainers, allowing users to retrieve the training history dictionary at any point during or after training. This method returns a dictionary containing metrics per epoch if training has occurred, else an empty dictionary.
    - `.save_training_log()` method added to all trainers, enabling users to quickly save the training configuration, model configuration, and training history to a JSON log.

- New module "model_configuration" for all model configuration classes.

#### Changed

- ML_trainer:
    - The `.fit()` method in all trainers now includes an optional `return_history_log` parameter, defaults to `False`. When set to `True`, the method will return a dictionary containing the training history log, which includes metrics for each epoch.

- IO_tools:
    - `train_logger()` relaxed to allow empty dictionaries for `train_config` and `model_parameters`, issuing a warning instead of raising an error. This change ensures that users can still save logs even if some configuration details are missing.

- ML_configuration -> model_configuration
    - Moved all model configuration classes from `ML_configuration` to the new module `model_configuration` for better modularity and separation of concerns.

- Updated public keys in "keys" module.


## [25.3.0] 2026-08-07

### Added

- data_exploration:
    - `plot_target_temporal_analysis()`: New function to visualize the temporal autocorrelation and partial autocorrelation of a target variable in time series datasets. This function provides insights into the temporal dependencies of the target variable, aiding in feature engineering and sequence length selection for sequence prediction tasks.

### Changed

- ML_evaluation_captum:
    - `captum_sequence_feature_importance()`:
        - Enhanced plot aesthetics.
        - Added `max_sequence_bins` parameter to allow users to control the maximum number of sequence bins in the temporal feature importance heatmap. The function will downsample the sequence length to this maximum for better visualization, while still preserving the overall trend of feature importance across time steps.

- ML_trainer:
    - `DragonSequenceTrainer`:
        - Updated the `explain_captum()` method to accept the new `max_sequence_bins` parameter.

- data_exploration -> schema
    - Moved FeatureSchema related functions to the 'schema' module:
        - `finalize_feature_schema()`
        - `apply_feature_schema()`
        - `reconstruct_from_schema()`

### Fixed

- ML_configuration:
    - Updated configuration classes related to sequence models to reflect changes made in the package update 25.2.0.

## [25.2.0] 2026-08-07

### Added

- New tasks for multivariate sequence prediction:
    - `EXOGENOUS_SEQUENCE_SEQUENCE` for multi-step sequence-to-sequence forecasting with exogenous variables.
    - `EXOGENOUS_SEQUENCE_VALUE` for multi-step sequence-to-value forecasting with exogenous variables.

- ML_configuration:
    - Added `FinalizeExogenousSequenceSequence` and `FinalizeExogenousSequenceValue` classes to the public API for finalizing models trained on the new exogenous sequence prediction tasks.
    - Added `FormatExogenousSequenceSequenceMetrics` and `FormatExogenousSequenceValueMetrics` classes to the public API for formatting evaluation metrics and plots for the new exogenous sequence prediction tasks.

### Changed

- Due to PyTorch's update, all `torch.load()` calls now explicitly specify `weights_only=False` to ensure that the entire custom objects are loaded in the Dragon ML pipeline.

- Renamed tasks:
    - `SEQUENCE_SEQUENCE` -> `AUTOREGRESSIVE_SEQUENCE_SEQUENCE`
    - `SEQUENCE_VALUE` -> `AUTOREGRESSIVE_SEQUENCE_VALUE`

- ML_datasetmaster:
    - Class `DragonDatasetSequence` has been split into two specialized classes:
        - `DragonDatasetSequenceAutoregressive`: For autoregressive sequence prediction tasks.
        - `DragonDatasetSequenceExogenous`: For exogenous sequence prediction tasks.

- ML_trainer:
    - `DragonSequenceTrainer`
        - Updated to support the new exogenous sequence prediction tasks. It now accepts `FinalizeExogenousSequenceSequence` and `FinalizeExogenousSequenceValue` configurations for finalizing models trained on these tasks.
        - The `evaluate()` method now accepts a `format_configuration` parameter that can be an instance of either `FormatAutoregressiveSequenceValueMetrics`, `FormatAutoregressiveSequenceSequenceMetrics`, `FormatExogenousSequenceValueMetrics`, or `FormatExogenousSequenceSequenceMetrics`. This allows for task-specific formatting of evaluation metrics and plots.

- ML_models_sequence:
    - `DragonSequenceLSTM` and `DragonSequenceTransformer` have been updated to support the new exogenous sequence prediction tasks.
    - `DragonSequenceTransformer`: Replaced absolute sinusoidal positional encodings with ALiBi (Attention with Linear Biases) masks to substantially improve sequence length generalization.
    - `DragonSequenceTransformer`: Upgraded the internal encoder layers to utilize Pre-Layer Normalization (`norm_first=True`) and GELU activations for enhanced training stability.
    - `DragonSequenceLSTM`: Refactored the recurrent backbone to unroll layers, injecting Layer Normalization and Dropout between individual LSTM layers to stabilize long-sequence hidden state dynamics.
    - `DragonSequenceLSTM`: Implemented explicit weight initialization strategies (Orthogonal initialization for hidden-to-hidden weights, Xavier Uniform for input-to-hidden weights) to mitigate vanishing/exploding gradients.
    - `DragonSequenceTransformer` & `DragonSequenceLSTM`: Updated the `_get_finetune_components()` mapping in both models to correctly expose the new structural layers to the `DragonFinetuner`.
    - `DragonSequenceLSTM`: Removed the `bidirectional` parameter from the constructor. The model will now automatically determine whether to use bidirectional LSTMs based on the prediction task:
        - For `AUTOREGRESSIVE_SEQUENCE_SEQUENCE`, the LSTM will be unidirectional to prevent information leakage.
        - For other tasks, the LSTM will be bidirectional to safely leverage both past and future context.
    - `DragonSequenceTransformer`: Similarly, the attribute `_is_causal` has been introduced to control the attention mask, ensuring that autoregressive sequence-to-sequence tasks are evaluated with masked attention to prevent look-ahead, while other tasks can utilize full bidirectional attention.

- ML_inference_sequence:
    - Class `DragonSequenceInferenceHandler` has been split into two specialized classes:
        - `DragonSequenceExogenousHandler`: For exogenous sequence prediction tasks.
        - `DragonSequenceAutoregressiveHandler`: For autoregressive sequence prediction tasks.

- ML_configuration:
    - Renamed sequence configurations:
        - `FinalizeSequenceSequencePrediction` -> `FinalizeAutoregressiveSequenceSequence`
        - `FinalizeSequenceValuePrediction` -> `FinalizeAutoregressiveSequenceValue`
        - `FormatSequenceSequenceMetrics` -> `FormatAutoregressiveSequenceSequenceMetrics`
        - `FormatSequenceValueMetrics` -> `FormatAutoregressiveSequenceValueMetrics`

### Fixed

- ML_trainer
    - `DragonSequenceTrainer`
        - Fixed a broadcasting `ValueError` in `._evaluate()` caused by mismatched dimensions between predictions and ground truth arrays (e.g., `(N, 1)` vs `(N,)`). Arrays are now properly squeezed to align shapes prior to metric calculation.
        - Made the `.compute_loss()` method more robust to handle edge cases where the model's output is a single tensor instead of a dictionary, ensuring that loss computation does not fail in such scenarios.

- ML_evaluation_captum
    - `captum_sequence_feature_importance()` and `captum_feature_importance()`
        - Fixed a `RuntimeError` when using `IntegratedGradients` on CUDA devices with LSTM and RNN models. The function now temporarily disables cuDNN to prevent non-deterministic behavior during attribution calculations.


## [25.1.1] 2026-08-06

### Fixed

- ML_trainer
    - `DragonSequenceTrainer`: Fixed `._compute_loss()` to properly support custom continuous and categorical loss modules. Tensor formatting (flattening and casting targets to `long`) is now correctly driven by the target's data type.


## [25.1.0] 2026-08-06

### Added

- ML_trainer:
    - `DragonSequenceTrainer`: Added a new `self.target_names` attribute to the trainer, which is initialized during the constructor. This attribute is used to store the names of the target variables for multi-target sequence prediction tasks.

- ML_datasetmaster:
    - Added `_BaseVisionDataset` abstract base class to centralize boilerplate code and unify the API for vision dataset classes.

### Changed

- ML_datasetmaster:
    - Refactored code and improved modularity in `_BaseDatasetMaker`, `DragonDataset`, `DragonDatasetMulti`, and `DragonDatasetSequence`.
    - Renamed `DragonDatasetVision` to `DragonDatasetImageClassification` for clarity and consistency with other vision dataset classes.
    - Refactored `DragonDatasetObjectDetection`, `DragonDatasetSegmentation`, and `DragonDatasetImageClassification`(previously `DragonDatasetVision`) to inherit from `_BaseVisionDataset`, removing duplicated methods and properties. 
        - Removed method `get_datasets()` from all dataset classes.
        - Removed `Resize` transform from the training pipeline in `DragonDatasetImageClassification`. The training pipeline relies on `RandomResizedCrop` instead.
        - Removed `CenterCrop` transform from the validation pipeline in `DragonDatasetImageClassification`.
        - Refactored `DragonDatasetSegmentation.configure_transforms()` to better handle aspect ratio issues. Added `apply_paired_square_aspect` parameter to allow users to enforce square inputs via a Paired-CenterCrop, while warning about potential loss of boundary context/mask data.

### Fixed

- ML_datasetmaster:
    - Fixed edge case and memory handling in `_ObjectDetectionDataset`.
    - Fixed edge case and memory handling in `_SegmentationDataset`.

## [25.0.1] 2026-08-04

### Fixed

- ML_trainer:
    - Fixed a bug in `DragonTrainer` where the checkpoint callback's save directory was not being set correctly, leading to potential issues with artifact organization. The save directory is now properly attached to the checkpoint callback during initialization.


## [25.0.0] 2026-08-04

### Changed

- data_exploration:
    - `plot_pairgrid_continuous_vs_target()`: Enhanced function to use parallel processing and optional lower triangle hexbin plots for large datasets.

- ML_utilities -> ML_evaluation:
    - Moved helper function `select_features_by_shap()` from `_inspection.py` to `_shap_helper.py` for better modularity and separation of concerns.

- ML_utilities -> ML_vision_transformers:
    - Moved `save_pretrained_transforms()` from `_core.py` to `_pretrained_transforms.py` for better modularity and separation of concerns.
    - `save_pretrained_transforms()`: Added `file_identifier` parameter to uniquely identify the model in the output filename, ensuring that multiple models can be saved without overwriting each other's transform files.

- ML_trainer:
    - Removed the `checkpoint_callback` parameter from all trainer constructors. Checkpointing is now managed via the `checkpoint_config` parameter, which accepts a `DragonCheckpointConfig` object or the special strings "default" or "No-Checkpoints". This change simplifies the API and standardizes checkpointing behavior across all trainers.

- ML_callbacks:
    - Refactored `DragonModelCheckpoint` to be an internal class, now managed via `DragonCheckpointConfig` in the public API. This change allows for more flexible and standardized checkpointing behavior across different trainers.

- Minor default parameter adjustments and logging improvements across the package.

### Added

- ML_models, ML_models_diffusion, ML_models_sequence, ML_models_vision:
    - Added `extra_repr()` method to all models to provide high-level architecture details for print() and PyTorch inspection.
    - All custom `__repr__()` methods have been removed in favor of the standardized `extra_repr()` method, ensuring consistent and informative model representations.
    - The `save_architecture()` method will automatically include a call to `ML_utilities.inspect_model_architecture()` to generate an additional detailed architecture report in the same directory.
    - Added `_get_finetune_components()` method to all models to return a list of semantic component names for fine-tuning, enabling users to easily identify and manipulate specific parts of the model during training.

- New module: "ML_finetune" for structured fine-tuning of model components.
    - Added `DragonFinetuner` class to provide a unified interface for freezing and unfreezing model components, including methods for freezing all parameters, unfreezing all parameters, and selectively freezing/unfreezing specific components by name. It works seamlessly with models having the `_get_finetune_components()` method.

- ML_configuration:
    - Added `DragonCheckpointConfig` to the public API, allowing users to configure checkpointing behavior in a structured and standardized manner.

### Removed

- ML_trainer:
    - `DragonTrainer.explain_attention()`: Removed the deprecated attention explanation method. Users are now encouraged to use `DragonTrainer.explain_captum()` for feature importance and attention visualization.
    - `DragonTrainer.explain_shap()`: Removed the deprecated SHAP explanation routing for multivariate models. This method only supports single-output models.

- ML_utilities:
    - `set_parameter_requires_grad()`: Removed the deprecated function for freezing model parameters. Users are now encouraged to use the new `DragonFinetuner` class for structured fine-tuning.

## [24.5.0] 2026-08-03

### Changed

- ML_datasetmaster:
    - Updated the `from_bundle()` class methods in both `_BaseDatasetMaker` and `DragonDatasetSequence` to include a `verbose` parameter that neatly logs the dataset's formatted `__repr__` upon successful loading.
    - ML_datasetmaster: Modified the `DragonDatasetSequence` initialization to automatically construct a nested `class_map` (`dict[str, dict[str, int]]`) for categorical targets by extracting mappings directly from the `FeatureSchema`, while deliberately keeping `classes` as an empty list to prevent multi-target ambiguity. Subset inherit the mapping.

- ML_utilities:
    - `DragonArtifactFinder`: Dropped the `strict` parameter and its corresponding method `set_strict_mode()`. The getter methods do not return 'None', instead they now raise an `AttributeError` if the requested artifact is missing, ensuring that users are immediately aware of any absent artifacts.
    - `build_optimizer_params()`: Revamped to get non-decaying parameters directly from the model's `_get_non_decaying_parameters()` method, allowing for more flexible and model-specific weight decay configurations.

- ML_models and ML_models_diffusion:
    - `_get_non_decaying_parameters()` implemented in all models directly or indirectly inheriting from `_ArchitectureHandlerMixin`. Case-by-case override has been applied for:
        - `DragonGateModel`
        - `DragonNodeModel`
        - `DragonTabularTransformer`
        - `DragonAutoencoder`
        - `DragonAutoencoderV2`
        - `DragonDiT`
        - `DragonDiTV2`
        - `DragonDiTGuided`
        - `DragonDiTGuidedV2`
    
- ML_optimization:
    - `DragonOptimizer`: Removed the internal `_plot_feature_vs_target()` method, fully delegating its visualization logic to the new `plot_pairgrid_continuous_vs_target()` from the `data_exploration` module.
    - `DragonOptimizer` and `DragonParetoOptimizer`: Upgraded feature distribution plotting by replacing `plot_optimal_feature_distributions_from_dataframe()` with `plot_value_distributions()`, leveraging the schema to neatly handle both continuous (Histogram + KDE) and categorical (Bar) variables.

- data_exploration:
    - `plot_continuous_vs_target()`: Changed the `palette` parameter to `color`.

### Added

- ML_datasetmaster:
    - Added automatic JSON report generation to the `save_dataset_bundle()` methods in `_BaseDatasetMaker` and `DragonDatasetSequence`. Dataset bundles will now be accompanied by a comprehensive JSON file detailing crucial metadata, including split sizes, feature/target counts, sequence lengths, dataset shapes, scaler presence, and class maps.

- data_exploration:
    - Added `plot_pairgrid_continuous_vs_target()` which automatically identifies the top 4 most correlated numeric features for each target and plots them in a mixed PairGrid (scatter plots, 2D KDE density plots, and histograms).

### Fixed

- ML_evaluation:
    - "True vs Predicted" scatter plot in regression will no longer use a hexbin density plot for large datasets, standardizing the output format.
    - "Error Boxplot" in regression will now dynamically adjust the figure width based on the number of bins, ensuring that all boxes are clearly visible and not cramped together.

### Removed

- optimization_tools:
    - Removed `_optimization_plots.py` entirely. Its core functions (`plot_optimal_feature_distributions` and `plot_optimal_feature_distributions_from_dataframe`) have been successfully superseded by the more robust visualization tools in the `data_exploration` module.

## [24.4.1] 2026-08-02

### Changed

- ML_configuration:
    - Decoupled `DragonTrainingConfig` from `_BaseModelParams` to function as an independent class.
        - Implemented a custom `to_log()` method in `DragonTrainingConfig` to ensure compatibility with `train_logger` and safe JSON serialization (string `Path` and `FeatureSchema` objects).
        - Added a custom `__repr__()` method to `DragonTrainingConfig` to maintain formatted, readable multi-line string representations.
        - Introduced the `_get_public_state()` private helper method to safely extract attributes, `**kwargs`, and initialized properties without triggering `ValueError` exceptions on unset optional parameters.

- keys:
    - Internal reorganization of `_keys.py` and `_config.py` to separate keys from internal configuration.

- ML_configuration:
    - `DragonSequenceLSTMParams`, updated to match the latest implementation of `DragonSequenceLSTM` model.

### Added

- ML_configuration:
    - Added `DragonSequenceTransformerParams` to the public API for sequence model configuration.

## [24.4.0] 2026-08-02

### Added

- ML_evaluation:
    - `_eval_regression.py`: Added new numeric metrics (Mean Absolute Percentage Error (MAPE), Max Error, and Explained Variance) to the regression reports.
    - `_eval_regression.py`: Added new visual diagnostics, including Q-Q Plots of Residuals, eCDF of Absolute Errors, and Absolute Error by Target Bin (Boxplots).
    - `_eval_regression.py`: Added Hexbin Density plot logic for True vs. Predicted visualizations to better handle overplotting in large datasets.

- ML_configuration:
    - `_config_metrics.py`: Added `boxplot_palette` to `_BaseRegressionFormat` and its children for perfect configuration consistency with the segmentation and autoencoder modules.

### Changed

- ML_evaluation:
    - `_eval_regression.py`: Refactored `regression_metrics` and `multi_target_regression_metrics` to use a shared engine of private helper functions, adhering to the DRY principle.
    - `_eval_regression.py`: Removed Y-axis tick values from the Residuals Histogram to focus the viewer's attention purely on the distribution shape.
    - `_eval_regression.py`: Universally removed line borders (`edgecolors='none'`) from all scatter-based plots (Residuals, True vs. Predicted, and Q-Q plots) to reduce visual clutter and improve the data-to-ink ratio.
    - `_eval_regression.py`: Integrated the `_get_consistent_palette` helper into the Error Boxplot to ensure stable, correctly ordered gradient mapping across categorical target bins.
    - `_eval_classification.py`: Refactored `classification_metrics` and `multi_label_classification_metrics` to share unified private helper functions for generating the Classification Heatmap, Confusion Matrix, ROC curve, PR curve, and Calibration plots.
    - `_eval_classification.py`: Standardized plot titles across all classification configurations to a consistent two-row format.

- Logging improvements and minor modular refactoring in the package.

### Fixed

- ML_evaluation:
    - `_eval_classification.py`: Fixed `UndefinedMetricWarning`s in edge cases by explicitly setting `zero_division=0` in metric and report calculations.


## [24.3.2] 2026-08-01

### Fixed

- ML_datasetmaster:
    - Fixed import error for the revamped class `DragonDatasetSequence`.

## [24.3.1] 2026-08-01

### Changed

- data_exploration:
    - Added a `palette` parameter to allow users to specify the color palette for categorical and numerical plots, enhancing visual differentiation between categories on the following functions:
        - `plot_value_distributions()`
        - `plot_value_distributions_multi()`
        - `plot_numeric_overview_boxplot()`
        - `plot_numeric_overview_boxplot_macro()`
        - `plot_continuous_vs_target()`
        - `plot_categorical_vs_target()`

- ML_inference_diffusion:
    - `_BaseDiffusionGenerator.plot_metrics()`: Added a `palette` parameter to allow users to specify the color palette for distribution plots.


## [24.3.0] 2026-08-01

### Changed

- ML_finalize_handler:
    - Replaced dynamic `__getattr__` metadata attribute retrieval with explicitly typed `dataclasses` (`ClassificationMetadata`, `SequenceMetadata`) and dedicated domain-parsing methods.
    - Centralized task-specific validation logic (such as checking `initial_sequence` length against `sequence_length` and standardizing target names) directly into the file handler to reduce downstream boilerplate.

- ML_inference:
    - Introduced a new `_ScalerMixin` in `_base_inference.py` to centralize the loading and validation of feature and target scalers.
    - Updated `_ClassificationMixin` to accept the strictly-typed `ClassificationMetadata` object instead of a raw file handler.
    - Refactored `DragonInferenceHandler` (tabular) to utilize the new mixins and the `parse_targets()` method, eliminating redundant scaler loading blocks and messy target resolution logic.

- ML_inference_sequence:
    - Updated `DragonSequenceInferenceHandler` to inherit from `_ScalerMixin`, stripping out repetitive scaler initialization code.
    - Replaced raw dictionary metadata access with `parse_sequence_metadata()` and `parse_targets()` to safely extract sequence forecasting parameters.

- ML_inference_vision:
    - Updated `_BaseVisionInferenceHandler` to supply the parsed `ClassificationMetadata` object directly to the `_ClassificationMixin` upon initialization.
    - Maintained full backward compatibility for all vision subclasses (classification, object detection, segmentation), allowing them to automatically inherit the robust parsing without requiring any internal code changes.

### Added

- ML_finalize_handler:
    - `FinalizedFileHandler`:
        - `custom_metadata` property to safely retrieve arbitrary metadata from the finalized file.
        - `print_available_keys()` method to display all available metadata keys.

## [24.2.0] 2026-07-31

### Added

- ML_models_sequence:
    - `DragonSequenceTransformer`: Introduced a new multi-head Transformer architecture for multivariate sequence prediction tasks.
        - Integrates natively with `FeatureSchema` to dynamically build distinct prediction heads for continuous and categorical targets.
        - Binds the pre-computed positional encoding buffer tightly to the specified `sequence_length`, maximizing memory efficiency.
        - Outputs a `dict[str, torch.Tensor]` mapping target names to their respective prediction tensors.

- ML_evaluation_captum:
    - `captum_sequence_feature_importance()`: New evaluation function to compute and visualize feature importance across time steps for multivariate sequence models. Supports dictionary-returning models and automatically handles 3D sequence tensors `(Batch, Sequence_Length, Features)`.

### Changed

- ML_datasetmaster:
    - `DragonDatasetSequence`: Completely overhauled to act as a universal multivariate and univariate sequence dataset maker. The class now integrates with `FeatureSchema` and accepts a `targets` list, allowing targets to be extracted directly from feature columns. It now natively outputs 3D PyTorch-ready tensors `(Batch, Sequence_Length, Features)` to streamline integration with recurrent and transformer models.

- ML_inference_sequence:
    - `DragonSequenceInferenceHandler`
        - The constructor now requires a `FeatureSchema` argument to map features and dynamically resolve target indices.
        - Updated inference logic (`predict`, `predict_batch`) to natively handle 3D tensors for multivariate sequences instead of assuming 1D/2D flattened inputs.
        - Upgraded the `forecast` method to support multi-step autoregressive forecasting with exogenous variables via a new `future_exogenous` parameter (which expects a `pandas.DataFrame` for strict schema alignment).
        - The `forecast` method now returns a `pandas.DataFrame` containing the predicted targets with proper column names, rather than a raw NumPy array.
        - `plot_forecast` enhanced to automatically plot multiple target variables simultaneously by extracting data directly from the new DataFrame output.

- ML_configuration:
    - Refactored `FinalizeSequenceSequencePrediction` and `FinalizeSequenceValuePrediction` to inherit from a new unified internal `_FinalizeSequencePrediction` base class.
        - Sequence finalization classes now require a `target_types` dictionary parameter so the inference handler can dynamically resolve target indices.
        - Sequence finalization classes now strictly validate `last_training_sequence` as a 2D array `(sequence_length, num_features)` instead of flattening to 1D, perfectly aligning with the new multivariate dataset shapes.
    - Refactored `FormatSequenceValueMetrics` and `FormatSequenceSequenceMetrics` into composite configuration routers. They now accept specific `regression_config` and `classification_config` objects, safely passing styling down to the underlying evaluation modules.
    
- ML_models_sequence:
    - `DragonSequenceLSTM`: Completely refactored to align with the new Transformer standards and support mixed-type multivariate targets.
        - Now inherits from `_ArchitectureBuilder` for standardized JSON serialization, automatic `FeatureSchema` reconstruction, and enhanced hyperparameter tracking.
        - Upgraded to a dynamic multi-head architecture via `FeatureSchema`, allowing it to simultaneously predict continuous regression values and categorical logits.
        - The forward pass now returns a `dict[str, torch.Tensor]` of target predictions, making the LSTM and Transformer 100% interchangeable in the Trainer pipeline.
        - Added a `sequence_length` initialization parameter for explicit tracking in the architecture configuration.
        - Added an optional `bidirectional` flag.

- ML_trainer:
    - `DragonSequenceTrainer`: Revamped for multivariate sequence prediction tasks, fully compatible with both the new `DragonSequenceTransformer` and the refactored `DragonSequenceLSTM`.
        - Added native support for multi-head models returning dictionary outputs (`dict[str, torch.Tensor]`) across training, validation, and evaluation steps.
        - Upgraded the `criterion="auto"` configuration to dynamically route and compute multi-task loss (applying `CrossEntropyLoss` for categorical target heads and `MSELoss` for continuous target heads).
        - Introduced the `target_types` parameter to explicitly identify categorical vs. continuous targets, replacing the fragile dimensional shape heuristic with bulletproof loss routing.
        - Enhanced `_predict_for_eval` to automatically concatenate multi-head prediction and target dictionaries into unified tensors, while seamlessly applying inverse scaling to continuous variables.
        - Patched `explain_captum` with an internal wrapper (`_CaptumDictWrapper`) that supports dictionary-returning models and safely collapses 3D Sequence-to-Sequence temporal dimensions to prevent `IntegratedGradients` indexing crashes.
        - Added strict type-checking fail-safes to prevent silent runtime errors when single-tensor model outputs are mismatched with dictionary-based targets.
    - `DragonTrainer`: updated the `explain_captum()` method to handle 'target_names' for classification tasks (classes instead of target columns), ensuring that the Captum evaluation correctly maps feature importance to the appropriate target classes.
    - Added method `_get_dataset_attr()` to base trainer, affecting all subclasses, to safely extract attributes from the dataset, returning `None` if the attribute is missing instead of raising an exception. This is used to retrieve `target_types`, `target_names`, `feature_names`, `classes`, and `class_map` more robustly.

- ML_evaluation:
    - Refactored the sequence evaluation pipeline to natively support mixed multi-target outputs (categorical and continuous).
    - Removed `sequence_to_value_metrics`. The `DragonSequenceTrainer` now dynamically routes `SEQUENCE_VALUE` targets directly to standard `regression_metrics` or `classification_metrics`.
    - Split `sequence_to_sequence_metrics` into specialized `sequence_to_sequence_regression_metrics` and `sequence_to_sequence_classification_metrics`.
        - These functions now flatten 2D sequence arrays to calculate robust overall metrics and reports using the base evaluation modules, while also generating dedicated per-step performance plots (RMSE/MAE for regression, Accuracy/F1-Score for classification).

## [24.1.0] 2026-07-29

### Added

- ML_models_diffusion:
    - `DragonAutoencoderV2`: Introduced a modernized autoencoder architecture featuring Cross-Feature Transformers for inter-feature dependencies, Variational Autoencoder (VAE) latent regularization, and pluggable Piecewise Linear Embeddings (PLE) for robust tabular anomaly handling.
    - `RMSNorm` and `SwiGLU` helper modules for modern normalization and gated feed-forward networks.
    - `DiTBlockFlashV2` introducing QK-Normalization, RMSNorm, and SwiGLU.
    - `_BaseDragonDiT` and `_BaseDragonDiTGuided` abstract base classes to unify model logic, time embeddings, and ODE solver loops.
    - `DragonDiTV2` and `DragonDiTGuidedV2` models leveraging the upgraded V2 transformer blocks.
    - `cfg_rescale` parameter to the conditioned `generate_sequence()` method to prevent feature variance collapse.
- ML_configuration:
    - `DragonAutoencoderV2Params`: Added a new configuration class to encapsulate hyperparameters for the new V2 autoencoder, including latent dimension size, number of transformer layers, and PLE settings.
    - `DragonDiTV2Params`, New configuration classes for the V2 DiT and DiT-Guided models.
- ML_inference_diffusion:
    - Updated all diffusion inference handlers to support the new V2 autoencoder, allowing for seamless generation and decoding of synthetic tabular data with enhanced feature representation and regularization.
- ML_trainer:
    - `DragonTabularDiTTrainer`: Updated the trainer to accept either the original V1 autoencoder or the new V2 autoencoder as the token embedder.
    - Optimal Transport Flow Matching (OT-CFM) support within `DragonTabularDiTTrainer._prepare_flow_matching_batch()` using the Hungarian algorithm for V2 models.

### Changed

- ML_models_diffusion:
    - `DragonAutoencoder`: Refactored the base autoencoder to support both V1 and V2 architectures, enabling dynamic loading of either version based on the model artifact.
- ML_trainer:
    - `DragonAutoencoderTrainer._train_step()`: Updated the training loop to conditionally unpack and handle the 3-tensor VAE outputs `(z, mu, logvar)` generated by the new V2 autoencoder during training.
    - `_compute_autoencoder_loss()`: Upgraded the loss helper function to optionally accept `mu` and `logvar` parameters, computing and applying a Beta-VAE KL-Divergence penalty alongside the existing homoscedastic uncertainty weighting.
    - `DragonTabularDiTTrainer`: Added dynamic architecture detection to handle both legacy V1 and new V2 model instances seamlessly.
    - `DragonTabularDiTTrainer`: Added the `use_ot_cfm` parameter to control the use of OT-CFM during training. Not compatible with V1 models that were not originally trained with OT-CFM, as it will break the learned distribution.
- ML_inference_diffusion:
    - `.plot()`: Method moved to the base class and renamed `base_plot_title` parameter to `plot_title` for clarity.
    - Removed the `save_dir` parameter from the constructor of all diffusion inference handlers. The `plot_metrics()` method now requires an explicit `save_dir` argument to specify where plots should be saved, enhancing flexibility and decoupling plot saving from object instantiation.
    - `DragonDiTGuidedGenerator.generate_plot_multi()`: Renamed to `generate_multi()`. Replaced the `targets` list parameter with `target_range` (start, end, step) and `batch_size` with `batch_per_step`. Removed plotting and saving parameters, updating the method to return a single consolidated DataFrame.
    - `DragonDiTGuidedGenerator.generate()`: Removed the `autosave` parameter. Added an optional `target_name` parameter to append the conditioning target as a new column to the output DataFrame.
    - `DragonDiTGenerator.generate()`: Removed the `autosave` parameter to strictly focus the method on data generation.
    - `_BaseDiffusionGenerator`, `DragonDiTGenerator`, and `DragonDiTGuidedGenerator`: Updated initialization type hints to fully support `DragonDiTV2` and `DragonDiTGuidedV2` models.
    - `DragonDiTGuidedGenerator.generate()` and `generate_multi()`: Exposed the `cfg_rescale` parameter to allow user control over V2 variance rescaling during inference.
- ML_callbacks:
    - Improved logging handling.

## [24.0.1] 2026-07-24

### Changed

- ML_vision_transformers:
    - `make_tiled_inference()`: Add `shift` parameter to allow for overlapping tiles during inference, enabling better coverage of edge cases in high-resolution images.

### Fixed

- Minor improvements to logging and error handling in `DragonArtifactFinder` and other functions.

## [24.0.0] 2026-07-23

### Added

- ML_optimization:
    - Added comprehensive plotting and logging capabilities to `DragonOptimizer` controlled via a new `plots_and_log` parameter in `run()`.
    - Integrated convergence history plots (Best, Mean, Worst fitness over generations), feature-vs-target correlation PairGrids, and optimal feature distribution visualizations.
- ML_configuration:
    - Added `**kwargs` support to `_FinalizeModelTraining` and all its Finalizer subclasses to allow passing and dynamically saving arbitrary, serializable metadata into the finalized file.

### Changed

- ML_trainer:
    - All trainers now support the `evaluate()` method to accept a string in the `model_checkpoint` argument, which should represent a path to a valid checkpoint file, or the special strings "best" or "current".
    - Refactored `_save_finalized_artifact` in `_BaseDragonTrainer` to dynamically build the finalized dictionary from the configuration object, significantly reducing boilerplate across all trainer subclasses.
- ML_evaluation_captum:
    - Split the monolithic script into three independent modules categorized by use case: feature importance, image heatmaps, and segmentation heatmaps.
    - standardize the "verbose" parameter across all Captum evaluation functions to allow for more granular logging control.
- ML_optimization:
    - Updated `run_optimization()` return signature to return a tuple `(result_dict, log_df, csv_path)` for seamless passing of history logs and output file paths.
    - Modified `_handle_pandas_log` to return the parsed `PandasLogger` DataFrame.
- ML_configuration:
    - Added `plot_size` and `plot_font_size` parameters to the `DragonOptimizerConfig` class to centralize control over optimization plot aesthetics.
- ML_finalize_handler:
    - Streamlined `FinalizedFileHandler` by replacing static boilerplate properties with a dynamic `__getattr__` implementation, allowing seamless access to any arbitrary metadata saved in the FinalizedFile.
    - Enforced strict return typing on the `model_state_dict` property in `FinalizedFileHandler` to resolve static linter conflicts while preserving dynamic runtime flexibility.
- ML_utilities:
    - Refactored `DragonArtifactFinder` to effectively raise errors on "strict" mode when any expected artifact is missing, while still allowing non-strict access to available artifacts without raising exceptions.
    - Added a `set_strict_mode()` method to `DragonArtifactFinder` to allow dynamic switching between strict and non-strict modes.


## [23.6.0] 2026-07-15

### Changed

- ML_trainer:
    - `DragonTrainer`: Refactored to strictly handle tabular and general ML tasks (regression, binary/multiclass classification, multi-target regression, and multi-label binary classification). Removed all vision-specific data flow logic, tensor reshaping, Captum spatial/image explainability, and vision finalization configurations to enforce separation of concerns.

### Added

- ML_trainer:
    - `DragonVisionTrainer`: Created a dedicated trainer class for computer vision tasks (binary/multiclass image classification and binary/multiclass segmentation) inheriting from `_BaseDragonTrainer`.


## [23.5.0] 2026-07-10

### Changed

- ML_models_vision:
    - `_BaseVisionWrapper`, `_BaseSegmentationWrapper`, `DragonFastRCNN`: Replaced manual string manipulations for weights enum retrieval with PyTorch's native `get_model_weights` utility, incorporating `getattr(weights_enum, "DEFAULT", None)` for safer pre-training initialization.
    - `DragonResNet`, `DragonEfficientNet`, `DragonVGG`, `DragonFCN`, `DragonDeepLabv3`, `DragonFastRCNN`: Changed the `model_name` parameter type hint from `Literal` to `str` to future-proof architecture support without requiring package updates.
    - `DragonResNet`, `DragonEfficientNet`, `DragonVGG`, `DragonFCN`, `DragonDeepLabv3`, `DragonFastRCNN`: Updated default `model_name` arguments to their latest architecture versions and appended official PyTorch documentation links to their docstrings.

### Added

- ML_configuration
    - Sequence model parameter class: `DragonSequenceLSTMParams`.
    - Image classification model parameter classes: `DragonResNetParams`, `DragonEfficientNetParams`, `DragonVGGParams`.
    - Image segmentation model parameter classes: `DragonFCNParams`, `DragonDeepLabv3Params`.
    - Object detection model parameter class: `DragonFastRCNNParams`.

## [23.4.0] 2026-07-09

### Added

- ML_inference:
    - `_CoreInferenceHandler`: Added an absolute universal base class strictly for domain-agnostic setup, including hardware validation, state dict loading, and evaluation state configuration.
    - `_ClassificationMixin`: Added a mixin class to encapsulate classification metadata and threshold management (`_classification_threshold`, `_class_map`, `set_class_map`, `set_classification_threshold`).
- ML_scaler:
    - `DragonScaler`: Added error logging for `transform()` and `inverse_transform()` methods to provide more informative messages when transformations fail due to shape mismatches or missing features.

### Changed

- ML_inference:
    - `DragonInferenceHandler`: Refactored class to inherit from `_CoreInferenceHandler` and `_ClassificationMixin`.
- ML_inference_sequence:
    - `DragonSequenceInferenceHandler`: Refactored class to inherit from `_CoreInferenceHandler`.
    - `DragonSequenceInferenceHandler`: Migrated scaler instantiation (`feature_scaler` and `target_scaler`) directly into this class.
- ML_inference_vision:
    - `_BaseVisionInferenceHandler`: Refactored class to inherit from `_CoreInferenceHandler` and `_ClassificationMixin`.
    - `DragonVisionClassificationInference`: Refactored class to inherit from `_BaseVisionInferenceHandler` to unify the vision API.
    - `DragonVisionClassificationInference`: Implemented the abstract `_create_overlapped_image` method to support drawing text boxes with predicted classes, probabilities, and dynamically color-coded borders.

### Removed

- ML_inference:
    - `_BaseInferenceHandler`: Completely removed and replaced by the new layered architecture.
    - `DragonInferenceHandler`: Removed local `set_classification_threshold` method as it is now natively handled by the mixin.
- ML_inference_vision:
    - `_BaseVisionInferenceHandler`: Removed the forced `set_vision_class_map()` method; overriding is now seamlessly handled via `set_class_map()` from the mixin.
    - `DragonVisionClassificationInference`: Removed redundant transformation setup, PIL processing, and file-loading methods, which are now inherited natively from the vision base class.

### Fixed

- ML_evaluation_captum:
    - `captum_feature_importance()`: Resolved text overlapping issues in feature importance plots by increasing the text wrapping width and implementing dynamic figure height scaling based on the number of features.
    - `captum_image_heatmap()`: Prevented division by zero errors for completely uniform images by adding an epsilon (`1e-8`) during min-max scaling.
    - `captum_segmentation_heatmap()`: Prevented division by zero errors for completely uniform images by adding an epsilon (`1e-8`) during min-max scaling.

- data_exploration:
    - `plot_numeric_overview_boxplot()`: Resolved y-axis text overlapping by increasing the `wrap_text` width to 35 and increasing the dynamic figure height multiplier to `0.8` to properly accommodate larger font sizes.


## [23.3.0] 2026-07-02

### Added

- ML_inference_vision:
    - `DragonSegmentationInference`: Added `predict_count_pixels_from_file` and `predict_count_pixels_from_tiled_directory` methods to predict and aggregate class-specific pixel counts for single images and directories of non-overlapping tiles. Included the `_count_pixels` internal helper method.


## [23.2.2] 2026-06-29

### Fixed

- ML_trainer:
    - Properly handle optimizer state tensors when moving the trainer to a different device. This ensures that all optimizer state tensors are moved to the correct device (CPU or GPU) when calling `to_device()` or loading checkpoints, preventing potential runtime errors during training or evaluation.

- ML_callbacks:
    - The History Callback now only resets the trainer's history at the beginning of training if the training is starting from scratch (i.e., epoch 0). This prevents unintended clearing of historical metrics when resuming training from a checkpoint, preserving the continuity of logged metrics across training sessions.

## [23.2.1] 2026-06-29

### Changed

- ML_datasetmaster:
    - `DragonDataset`, `DragonDatasetMulti`, and `DragonDatasetSequence` classes: Updated the type hints for `validation_size` and `test_size` to `Optional[float]`, gracefully defaulting to `0.0`. 
    - Added explicit validation across all dataset makers to prevent negative split sizes.

### Fixed

- ML_datasetmaster:
    - `DragonDataset` and `DragonDatasetMulti` classes: Fixed a shape mismatch error that occurred during `DragonScaler` transformations when initializing with a `test_size` or `validation_size` of `0`. Empty splits are now explicitly sliced using `.iloc[:0]` to preserve the underlying `(0, num_features)` dimensional structure, preventing crashes.

## [23.2.0] 2026-06-28

### Added

- ML_scaler:
    - `DragonScalerHandler` class to handle the robust loading and parsing of saved `DragonScaler` artifacts. Implemented automatic directory resolution, safe CPU tensor mapping (`map_location='cpu'`) to prevent cross-device loading crashes, and a graceful fallback mechanism to support legacy standalone scalers.
        - `status()` method to display the current status of the handler, including which scalers are loaded and their source path.
        - `feature_scaler` and `target_scaler` properties to access the loaded scalers, with informative error logging if they are not loaded.
        - `source_path` property to track the original source path of the loaded scaler(s).

- VIF:
    - `DragonVIF` class to handle modern multicollinearity evaluation for mixed-type datasets, replacing legacy `statsmodels` functions with a dependency-reduced matrix inversion approach (`np.linalg.inv`). Leverages `FeatureSchema` to intelligently route continuous features through standard VIF calculations and categorical features through group-level Adjusted GVIF to prevent false alarms from dummy variables.
        - `compute_vif()` method to calculate standard VIF for continuous features and squared Adjusted GVIF for categorical features, storing the results internally for downstream use.
        - `plot_vif()` method to generate and save a horizontal bar plot categorizing feature collinearity based on standard thresholds (green, gold, red).
        - `drop_vif_based()` method to safely drop highly collinear features exceeding a specified threshold and return a mutually updated DataFrame and `FeatureSchema`, without mutating the original input data.

### Changed

- MICE:
    - `DragonMICE` class revamped. Changes are NOT backward compatible with previous versions. The new implementation is more robust, modular, and better structured for maintainability and future extensions.
        - Refactored architecture to bind a single instance to a single dataset upon initialization, replacing the previous batch-directory processing design to improve object-oriented modularity and in-memory flexibility.
        - Updated `__init__` signature to accept `input_df_or_path` (supporting `pd.DataFrame`, `str`, or `Path`) and `schema`, while shifting execution parameters to the runner methods.
        - `run_pipeline` method refactored into a single-output function that accepts `save_metrics_dir`, `impute_targets`, and `iterations`, returning the final imputed `pd.DataFrame` directly instead of writing it to disk.
        - `run_pipeline_multi()` method to handle multi-dataset MICE generation (1 input, N outputs). Accepts `save_datasets_dir`, `save_metrics_dir`, and `resulting_datasets`, saving all generated dataframes and metrics directly to disk.

- path_manager:
    - `safe_move()`, improved robustness by preventing duplicated file extensions on the filename.

- utilities:
    - `save_dataframe_filename()`, improved robustness by handling edge cases with uppercase extensions.

### Removed

- VIF:
    - Removed legacy `statsmodels`-based VIF calculation functions in favor of the new `DragonVIF` class, which provides a more robust and dependency-reduced approach to multicollinearity evaluation for mixed-type datasets:
        - `compute_vif()`
        - `drop_vif_based()`
        - `compute_vif_multi()`

- Package dependency `statsmodels` removed, as it is no longer required for VIF calculations.


## [23.1.1] 2026-06-27

### Fixed

- ETL_engineering:
    - Fixed a subtle bug in `NumberExtractor` and `MultiNumberExtractor` where the extraction logic would fail when casting string representations of decimal numbers directly to integer types due to Polars' strict casting behavior. The extraction now safely handles string decimals by first casting to float before converting to the target integer type, ensuring accurate number extraction.

## [23.1.0] 2026-06-26

### Added

- ML_datasetmaster:
    - `DragonDatasetSegmentation`, added new parameters to `configure_transforms()` for controlling augmentation strategies:
        - `random_horizontal_flip_probability`: Probability of applying horizontal flip during training.
        - `random_resize_crop_scale`: Scale range for random resized crop during training.
        - `random_resize_crop_ratio`: Aspect ratio range for random resized crop during training.
    - `DragonDatasetVision`, added new parameters to `configure_transforms()` for controlling augmentation strategies:
        - `random_horizontal_flip_probability`: Probability of applying horizontal flip during training.
        - `random_resize_crop_scale`: Scale range for random resized crop during training.
        - `random_resize_crop_ratio`: Aspect ratio range for random resized crop during training.
        - `random_rotation_degrees`: Maximum degrees for random rotation during training.
    - `DragonDatasetObjectDetection`, added new parameter to `configure_transforms()` for controlling augmentation strategies:
        - `random_horizontal_flip_probability`: Probability of applying horizontal flip during training.

## [23.0.2] 2026-06-24

### Changed

- ML_inference:
    - `_BaseVisionInferenceHandler`, moved `_initialize_color_map()` call to the end of the constructor and added a centralized color palette to ensure consistent color mapping across all vision inference handlers, preventing color shifts when class labels are updated dynamically. Removed override method `set_class_map()` from child classes and replaced with `set_vision_class_map()` in the base class to centralize color palette regeneration logic and prevent bugs at initialization.
    - `DragonObjectDetectionInference` and `DragonSegmentationInference`, updated `_create_overlapped_image()` to fetch colors from the centralized color map, ensuring consistent color representation across image tiles and preventing color shifts when class labels are updated dynamically.

### Added

- ML_inference:
    - `_BaseVisionInferenceHandler`, added static method `clear_overlapped_images()` to remove all previously generated overlapped images from the output directory, providing a clean slate for new inference runs and preventing clutter from previous outputs.

## [23.0.1] 2026-06-24

### Added

- ML_inference:
    - Added `_BaseVisionInferenceHandler` to centralize duplicated vision-specific code (`set_transform`, `predict_from_pil`, `predict_from_file`, and `predict_from_directory`).
    - Implemented a static color palette generation method (`_initialize_color_map`) for vision handlers to lock distinct colors to specific labels globally.

### Changed

- ML_inference:
    - Refactored `DragonObjectDetectionInference` and `DragonSegmentationInference` to inherit from the newly created `_BaseVisionInferenceHandler`.
    - Updated `_create_overlapped_image` in both Object Detection and Segmentation handlers to utilize the initialized global color map, resolving the issue of inconsistent colors shifting across image tiles.
    - Overrode the `set_class_map` method in vision handlers to ensure the color palette is automatically regenerated if class labels are updated dynamically.

## [23.0.0] 2026-06-24

### Changed

- ML_inference_vision:
    - Split the `DragonVisionInferenceHandler` class into separate handlers for each vision task type (classification, object detection, segmentation) to improve modularity and maintainability. Each handler is now focused on a specific task, with tailored methods and parameters for that task's unique requirements.
        - `DragonVisionClassificationInference`
        - `DragonObjectDetectionInference`
        - `DragonSegmentationInference`

- keys:
    - Updated public keys `InferenceKeys` to include new task-specific keys for object detection tasks.

- Module "PSO_optimization" renamed to "ensemble_optimization" to better reflect its purpose in optimizing ensemble learning workflows.

- Logger enhancements in most modules.

### Added

- ML_inference_vision:
    - `DragonSegmentationInference`, and `DragonObjectDetectionInference` classes, new method `predict_from_directory()` to process a directory of images and output overlapped predictions on top of the original images.

- ML_vision_transformers:
    - `make_tiled_inference()`, Slices high-resolution images into smaller PNG images for inference.
    - `reconstruct_mask_overlapped_tiles()`, Reconstructs a full image from smaller tiled patches that have a specific filename format.


## [22.19.2] 2026-06-23

### Fixed

- ML_evaluation:
    - `_calculate_per_image_metrics` (Segmentation): Fixed a zero-division logic error that artificially lowered distribution boxplot scores when an image tile correctly lacked a specific class.

### Changed

- ML_datasetmaster:
    - `DragonDatasetSegmentation`: Add propagation in `split_data()` and `set_class_map()` to ensure the `class_map` dictionary is correctly natively stored and handed down to the `_SegmentationDataset` child splits.

- ML_evaluation:
    - `segmentation_metrics`: Replaced `class_names` parameter with a single `class_map` dictionary parameter to strictly enforce label mapping and prevent dynamic inference errors.

- ML_trainer:
    - `DragonTrainer`: Updated the `_evaluate()` method for segmentation tasks to automatically extract the `class_map` attribute from the dataset and pass it to the evaluation metrics orchestrator.


## [22.19.1] 2026-06-23

### Changed

- ML_datasetmaster:
    - `DragonDataset`, `DragonDatasetMulti`, `DragonDatasetVision`, and `DragonDatasetSequence`, enhanced docstrings and logging messages.
    - `DragonDatasetVision`, changed parameters `mean` and `std` in the `configure_transforms()` method to accept tuples instead of lists for immutability.

### Added

- ML_datasetmaster:
    - `DragonDatasetSegmentation`, added method `save_class_map()` to save the class-to-index mapping as a JSON file.

## [22.19.0] 2026-06-22

### Added

- ML_datasetmaster:
    - `_BaseDatasetMaker`, Added `save_dataset_bundle()` method to serialize train, validation, and test datasets along with all structural metadata (scalers, class maps, feature/target names) into a single `.pth` dictionary file.
    - `_BaseDatasetMaker`, Added the `@classmethod from_bundle()` alternative constructor to smoothly instantiate dataset objects and reconstruct their PyTorch scaler instances directly from a saved bundle.
    - `DragonDatasetSequence`, Added `save_dataset_bundle()` and `@classmethod from_bundle()` methods to support serializing and loading sequential datasets, explicitly capturing the raw sequences, time axes, windowed tensors, and the unified scaler state.
    - `_BaseDatasetMaker`, `DragonDataset`, `DragonDatasetMulti`. Added `validation_split` and `test_split` attributes to store the proportions of the dataset allocated for validation and testing, respectively. These values are now included in the serialized dataset bundle for reproducibility.

- keys:
    - `DatasetKeys`, Added relevant keys for the new dataset bundle format.

### Changed

- ML_datasetmaster:
    - `_PytorchDataset`, Modified the `__init__` method to directly accept and process native `torch.Tensor` objects for the `features` and `labels` arguments, preventing conversion overhead and enabling seamless reconstruction from saved bundles.

### Removed

- ML_configuration:
    - `DragonTrainingConfig`, Removed the `random_state` parameter, as it is not directly used in the training configuration and can be set at the dataset level if needed.

## [22.18.1] 2026-06-18

### Added

- ML_configuration:
    - `_BaseSegmentationFormat` (and subclasses), Added `xtick_size` and `ytick_size` parameters to explicitly control the font size of axis ticks across segmentation plots.

### Changed

- ML_evaluation:
    - `_plot_metrics_heatmap()`, Improved visual scaling by making figure and annotation sizes dynamic based on class count. Cleaned up the layout by removing the "Class" x-axis label and colorbar. Enforced a strict 0.0 to 1.0 color scale to prevent misleading relative scaling. Rotated all x-axis labels to a unified 45-degree anchor.
    - `_plot_confusion_matrix()`, Converted values to display true-label percentages (normalized from 0.0 to 1.0) and formatted them to two decimal places. Locked the internal color mapping strictly from 0.0 to 1.0. Replaced the default colorbar with a downscaled, custom-fitted version. Scaled figure sizes and annotations dynamically, and applied a 45-degree rotation to x-axis labels.
    - `_plot_distribution_boxplots()`, Modified the output to save individual SVG files for each metric (Dice, IoU) rather than a combined figure. Automatically applies the `husl` Seaborn palette for unique per-class coloring. Cleaned up the visual presentation by removing the top and right spines, deleting the x-axis "Class" label, and applying a 45-degree rotation to x-axis labels.

### Fixed

- ML_datasetmaster:
    - `DragonDatasetSegmentation`, fixed a bug where some transformations were not applied correctly. Added a check to ensure loaded images and masks are not corrupted and are in the correct format.

### Removed

- ML_configuration:
    - `_BaseSegmentationFormat` (and subclasses), Removed the `boxplot_color` parameter, as distribution boxplots now natively utilize an automated color palette.


## [22.18.0] 2026-06-17

### Added

- keys:
    - `VisionKeys`, Added `SEGMENTATION_RADAR_PLOT` and `SEGMENTATION_DISTRIBUTION_PLOT` constants to define file names for the new visual reports.

- ML_configuration:
    - `_BaseSegmentationFormat` (and subclasses), Added `radar_line_color`, `radar_fill_alpha`, and `boxplot_color` parameters to control the styling of the newly integrated Plotly and Seaborn visual outputs.

- ML_evaluation:
    - `_calculate_per_image_metrics()`, New private utility function to compute segmentation metrics on an image-by-image basis, capturing variance across the dataset.
    - `_plot_distribution_boxplots()`, New private utility function to generate Seaborn box/strip plots visualizing the distribution and outliers of per-image metrics.
    - `_plot_radar_charts()`, New private utility function to build interactive Plotly radar charts for comparing per-class performance (includes an automatic bypass for binary segmentation).

### Changed

- ML_evaluation:
    - `segmentation_metrics()`, Refactored from a monolithic calculation into a clean orchestrator function utilizing private helpers. It now dynamically handles missing class labels per batch without triggering zero-division errors, safely supports both binary and multiclass targets, and outputs an expanded suite of graphical metrics for scientific publications.
    - `save_radar_chart()`, Sliders will be left-aligned in the interactive plot.


## [22.17.1] 2026-06-13

### Fixed

- ML_vision_transformers:
    - `merge_masks()` and `merge_masks_with_inferred_class()`: Resolved a pathing bug where the base output directory was being continuously overwritten during loop iterations, preventing a `NotADirectoryError`.

### Changed

- ML_vision_transformers:
    - `merge_masks()` and `merge_masks_with_inferred_class()`: Added logging to report if the input directory is empty, output the total number of input images found before processing, and log the final count of merged images successfully saved.

## [22.17.0] 2026-06-10

### Added

- ML_vision_transformers:
    - `inspect_folder()`, New utility function to inspect a folder of images and gather statistics on image modes, sizes, and potential issues. A JSON report log is generated with the collected information.
    - `merge_masks()`, New utility function to parse and group individual Label Studio segmentation masks by base task, merging them into a single unified 2D array based on a provided class map.
    - `merge_masks_with_inferred_class()`, New utility function to merge segmentation masks that initializes the base canvas with a specified default class ID and explicitly carves out background regions before applying the remaining labels.

### Changed

- ML_datasetmaster:
    - Computer vision dataset classes call the `inspect_folder()` utility function under the hood for their method of the same name.

## [22.16.0] 2026-06-03

### Added

- ML_vision_transformers:
    - `make_tiled_dataset()`, New function to create a tiled dataset from large images and optional masks, with support for various padding strategies and the ability to skip empty tiles based on mask values.

### Changed

- ML_datasetmaster:
    - `DragonDatasetSegmentation`, added support for an optional `crop_size` parameter in the `configure_transforms()` method to allow for center cropping after resizing, which is a common practice in vision transformer training pipelines. If `crop_size` is not provided, it will default to the same value as `resize_size` to maintain backward compatibility.


## [22.15.5] 2026-05-28

### Changed

- data_exploration:
    - Standardized plot aesthetics by removing top and right axes spines in `plot_numeric_overview_boxplot()`, `plot_continuous_vs_target()`, and `plot_categorical_vs_target()`.
    - Introduced a `font_scaling` parameter (default 1.5) to `plot_continuous_vs_target()`, `plot_categorical_vs_target()`, and `plot_correlation_heatmap()` to maintain text readability.
    - Upgraded `plot_correlation_heatmap()` with dynamic figure sizing, smart text scaling for titles and axes, and adaptive annotation sizing to maximize box space efficiency.


## [22.15.4] 2026-05-26

### Fixed

- ML_evaluation:
    - `autoencoder_metrics()`, fixed plot axis and label formatting to ensure proper display of scientific notation when required.


## [22.15.3] 2026-05-26

### Changed

- data_exploration:
    - Enhanced plot aesthetics and readability by integrating the `wrap_text` utility to automatically handle long text elements.
    - Wrapped long feature names on axes in `plot_value_distributions()`, `plot_numeric_overview_boxplot()`, and `plot_correlation_heatmap()`.
    - Wrapped categorical class names in `plot_value_distributions()`, `plot_value_distributions_multi()`, and `plot_categorical_vs_target()` to prevent text overlapping and ensure clean visualizations.


## [22.15.2] 2026-05-25

### Changed

- ML_evaluation:
    - Enhanced aesthetics for all plots, using `textwrap` to wrap long feature names in the plot labels and titles for better readability.

- ML_evaluation_captum:
    - `captum_feature_importance()`, Enhanced aesthetics for feature importance plots, using `textwrap` to wrap long feature names in the plot labels for better readability. Increased font sizes.

## [22.15.1] 2026-05-20

### Added

- ML_evaluation:
    - Greatly enhanced the radar chart visualizations by adding interactivity using Plotly. The radar charts now allow to change font sizes using sliders. Plots can be saved as SVG format with the original base name. HTML files now require internet connection to load Plotly.js from the CDN for better performance and smaller file sizes.
    - `autoencoder_metrics()`, `multi_target_regression_metrics()`, and `multi_label_classification_metrics()`, Added safe guards when calculating metrics for the radar charts to handle cases where metrics may be NaN or infinite, ensuring that the radar charts can still be generated without errors and provide meaningful visualizations even in edge cases.

- NOTE: "kaleido" requires a chromium-based browser to be installed on the system for saving Plotly figures as static images.

## [22.15.0] 2026-05-20

- New package dependency: "kaleido", allows saving Plotly interactive plots as static images.

### Changed

- ML_evaluation:
    - `autoencoder_metrics()`, Radial plots are now handled using Plotly. Better aesthetics and interactivity, with improved font size calculation and margin adjustments for better readability. The radar chart is now saved as an interactive HTML file in addition to the static image.
    - `multi_target_regression_metrics()`, added new radar chart visualizations using Plotly to compare the performance of multiple targets across different metrics (e.g., MAE, MSE, R2).
    - `multi_label_classification_metrics()`, added new radar chart visualizations using Plotly to compare the performance of multiple labels across different metrics (e.g., Precision, Recall, F1).

## [22.14.5] 2026-05-19

### Fixed

- ML_evaluation:
    - `autoencoder_metrics()`, enlarge figure size for the standardized error boxplot and the radar chart to improve readability.

## [22.14.4] 2026-05-19

### Fixed

- ML_evaluation: 
    - Add smart font size adjustment for categorical feature distribution plots in `dit_generation_metrics()` and `autoencoder_metrics()` to prevent overcrowding of x-tick labels when there are many categories.
    - Improve plot aesthetics for plots in the `autoencoder_metrics()` function, including better spacing, grid lines, and legend formatting.


## [22.14.3] 2026-05-18

### Changed

- data_exploration:
    - `plot_value_distributions()` and `plot_value_distributions_multi()`
        - Changed plot aesthetics to use the feature names as x-axis labels instead of the title. 
        - Categorical feature plots will always rotate x-ticks for better readability.
        - Fixed y-axis limits for percentage mode to ensure they do not exceed 100%, and added logic to adjust y-axis limits in count mode to prevent the KDE line from pushing the axis too high above the tallest bar, improving visualization of distributions with varying scales.

## [22.14.2] 2026-05-18

### Changed

- ML_evaluation:
    - `autoencoder_metrics()`
        - Fixed an issue with the standardized error boxplots where duplicated abbreviated names were grouped together in the boxplot, causing incorrect visualization.
        - All plots will use complete feature names instead of abbreviations.
    - `dit_generation_metrics()`
        - Added x-ticks and y-ticks fontsize for categorical plots.
        - Changed the feature name display from the title to the x-axis for categorical feature plots, enforcing consistency.
        - Remove y-axis ticks for continuous feature distribution plots to reduce clutter and improve aesthetics, since the density values can be misleading and are not the focus of the evaluation.
        - All plots will use complete feature names instead of abbreviations.

## [22.14.1] 2026-05-18

### Changed

- ML_evaluation:
    - `dit_generation_metrics()`
        - Remove title from the distribution plots (continuous) for a cleaner look, and use the x-axis label to indicate the feature name instead.
        - Added a mask to the numerical correlation heatmap to only show the lower triangle since it's symmetric.
        - Added a mask to the categorical association heatmap to only show the lower triangle since it's symmetric.

## [22.14.0] 2026-05-15

### Changed

- data_exploration:
    - Improved aesthetics of all plotting functions.
    - `check_class_balance()`, function revamped for streamlined execution.
- ML_evaluation:
    - Major revamp to all metrics scripts to standardize outputs and enhance plot aesthetics.

### Added

- ML_configuration: 
    - Metric Format Classes: Added validation for colors, colormaps, histogram bins, and alpha values in the metrics format classes to ensure that provided values are valid and fail early with informative error messages if not.

## [22.13.0] 2026-05-13

### Fixed

- ML_evaluation:
    - `autoencoder_metrics()`, silenced the warnings in the correlation heatmap calculation where zero-variance would lead to NaN correlations. This is expected behavior when features have zero variance, and the heatmap will still be generated with NaN values appropriately handled.

### Added

- schema:
    - `FeatureSchema`, added new properties `number_of_continuous_features` and `number_of_categorical_features` to provide quick access to the counts of continuous and categorical features defined in the schema, enhancing usability.

### Changed

- schema:
    - `FeatureSchema`, changed method `number_of_features()` to a property for more intuitive access as an attribute rather than a method call.
- Changed logging messages in some modules for better clarity and consistency.

## [22.12.3] 2026-05-12

### Changed

- ML_evaluation:
    - `autoencoder_metrics()`, replaced the violin plot with a boxplot for the standardized reconstruction error of numerical features. The boxplot provides a clearer visualization of the distribution of reconstruction errors, including median, quartiles, and potential outliers, which can be more informative for evaluating autoencoder performance on numerical features.

## [22.12.2] 2026-05-11

### Changed

- ML_evaluation:
    - `autoencoder_metrics()`
        - modified the correlation heatmap, which now compares the true and predicted feature correlations to evaluate how well the autoencoder captures feature relationships. It calculates the correlation matrices for both true and predicted data, computes the difference, and visualizes it as a heatmap.
        - added a standardized error violin plot for numerical features, which standardizes the reconstruction errors by the standard deviation of the true features.
    - `dit_generation_metrics()`
        - Changed plot aesthetics, removed top and right borders for a cleaner look.

## [22.12.1] 2026-05-08

### Changed

- ML_evaluation:
    - `autoencoder_metrics()`, integrated new metrics and plots:
        - Sample-wise Error Scatter Plot (Anomaly Detection)
        - Error Correlation Heatmap for Numerical Features
        - Global Radar Chart of Numerical MAE and Categorical F1
- ML_configuration:
    - `FormatAutoencoderMetrics`, updated format parameters for the new metrics added.

## [22.12.0] 2026-05-06

### Changed

- ML_evaluation:
    - `dit_generation_metrics()`, integrated new metrics and plots: 
        - Global Multivariate Projections (PCA)
        - Global Categorical Associations (Cramer's V)
        - Global Realism Evaluation (Discriminator ROC)

## [22.11.2] 2026-04-23

### Changed

- ML_inference_diffusion:
    - `DragonDiTGuidedGenerator` and `DragonDiTGenerator`, updated method parameters to add more control over plot aesthetics.

## [22.11.1] 2026-04-23

### Changed

- data_exploration:
    - `plot_value_distributions_multi()`, added "mode" parameter to specify absolute counts or relative percentages in the distribution plots.
    - `plot_value_distributions()`, added "mode" parameter to specify absolute counts or relative percentages in the distribution plots. Added "font_scaling" parameter to allow scaling of all text elements in the plot for better readability with varying numbers of features.
    - Changed default values for some functions in the module to more commonly used values.

## [22.11.0] 2026-04-22

### Added

- data_exploration:
    - `plot_value_distributions_multi()`, New function that generates distribution plots for multiple datasets in a single combined plot, allowing for easy comparison of feature distributions across different datasets.

### Changed

- data_exploration:
    - `plot_numeric_overview_boxplot()` and `plot_numeric_overview_boxplot_macro()`, added `font_scaling` parameter to allow scaling of all text elements in the plot for better readability with varying numbers of features. Adjusted default figure size and font sizes for improved aesthetics.

## [22.10.0] 2026-04-15

### Changed

- outlier_detection:
    - `isolation_forest_continuous()`, renamed from the previous `isolation_forest()`. To clarify that this function is specifically for continuous features.
    - `local_outlier_factor_continuous()`, renamed from the previous `local_outlier_factor()`. To clarify that this function is specifically for continuous features.
    - Both functions have a new parameter `ignore_columns` to specify columns to exclude from outlier detection.

### Added

- outlier_detection:
    - `isolation_forest()`, New function that applies Isolation Forest outlier detection to a mix of continuous and categorical features, with automatic inference of feature types if not provided.
    - `local_outlier_factor()`, New function that applies Local Outlier Factor detection to a mix of continuous and categorical features, with automatic inference of feature types if not provided.

## [22.9.0] 2026-04-14

### Added

- data_exploration:
    - `plot_numeric_overview_boxplot_macro()`, Generates a macro-level boxplot overview of all numeric features in the dataset using all plotting strategies.

### Changed

- ML_inference_diffusion:
    - `DragonDiTGenerator` and `DragonDiTGuidedGenerator`, removed `add_strategy_title` parameter from the `plot_metrics()` method to simplify functionality. The method now calls the `plot_numeric_overview_boxplot_macro()` function to automate the task.

## [22.8.0] 2026-04-14

### Added

- New module: ML_inference_diffusion
    - `DragonDiTGenerator`, Inference handler for generating samples using the DiT diffusion model and an autoencoder.
    - `DragonDiTGuidedGenerator`, Inference handler for generating samples using the guided version of the DiT diffusion model and an autoencoder.

## [22.7.2] 2026-04-13

### Fixed

- ML_evaluation:
    - `dit_generation_metrics()`, added handling for cases where the data has zero variance. Also skip non-existent categorical or continuous features.
    - `autoencoder_metrics()`, skip non-existent categorical or continuous features in the input data.

## [22.7.1] 2026-04-13

### Added

- ML_trainer:
    - `.fit()` method of all trainer classes, added `skip_first_epoch` parameter to control whether the first epoch is included in the loss plots. This can help prevent skewed loss curves if the first epoch has a much higher loss than subsequent epochs. Non-breaking change with backward compatibility.
- ML_evaluation:
    - `plot_losses()`, added `skip_first_epoch` parameter to control whether the first epoch is included in the loss plots. 

### Fixed

- ML_datasetmaster:
    - `DragonDataset`, properly handles "autoencoder" tasks ignoring any target columns if present or not without raising an error.
- ETL_cleaning:
    - `verify_continuous_range()`, added handling for empty strings in the series before attempting to cast to float, which can cause errors. Empty strings are now treated as null values.

## [22.7.0] 2026-04-12

### Added

- ETL_cleaning:
    - `verify_continuous_range()`, Verifies that all values in a specified continuous column fall within a defined range. Logs any out-of-range value found.

### Changed

- ETL_cleaning:
    - `DragonColumnCleaner`, added a new parameter `verify_continuous_range` to specify a range for continuous value verification as part of the cleaning process. It only triggers when using the method `.preview()`.

## [22.6.0] 2026-04-11

### Changed

- data_exploration:
    - `plot_numeric_overview_boxplot()`
        - Replaced Min-Max scaling with Robust Scaling to better handle outliers in numeric features, which are common in tabular datasets.
        - Automatically includes the strategy option in the saved plot filename for better organization and clarity. 
        - Enforced X-axis tick placement for log-scaled plots to ensure proper visualization of the numeric feature distributions.
    - `plot_correlation_heatmap()`, added guard to check for at least 2 numeric columns before attempting to generate the heatmap. If save_dir is provided, the heatmap is saved as a SVG file instead of being displayed.

## [22.5.0] 2026-04-10

### Changed

- data_exploration:
    - `filter_subset()`, function revamped and split into two separate functions for filtering based on categorical and continuous features:
        - `filter_subset_categorical()`, Filters a DataFrame based on categorical column-value conditions.
        - `filter_subset_continuous()`, Filters a DataFrame based on continuous column range conditions.

## [22.4.0] 2026-04-10

### Changed

- data_exploration:
    - `plot_numeric_overview_boxplot()`, function revamped to include 3 strategy options for handling varying ranges of numeric features:
        - "value": Plots raw values (default).
        - "log": Applies log transformation to handle skewed distributions.
        - "scale": Applies Min-Max scaling to bring all features to the \[0, 1\] range.

## [22.3.0] 2026-04-10

### Added

- math_utilities:
    - `handle_negative_values()`, Sets negative values in numeric columns of a pandas DataFrame to zero.
    - `round_float_values()`, Rounds float values in a pandas DataFrame to a specified number of decimal places.

### Changed

- ML_scaler:
    - `DragonScaler`, casts data to float before operations to ensure a defensive implementation in case a non-float tensor is passed.

- ML_models_diffusion:
    - `DragonDiT` and `DragonDiTGuided`, in the `generate_sequence()` method, the device is now dynamically inferred from the model's own parameters instead of being passed as an argument. This ensures that generation always occurs on the correct device without requiring explicit specification.

## [22.2.0] 2026-04-09

### Changed

- ML_evaluation:
    - `dit_generation_metrics()`, added relative Wasserstein Distance to the report.

- ML_configuration:
    - `FormatTabularDiffusionMetrics`, added `cmap` parameter for correlation difference heatmap customization.
    - `DragonTrainingConfig`, added support for extra optional configuration parameters for better flexibility and future-proofing.

- schema:
    - `FeatureSchema.to_json()`, added `save_description` parameter to optionally save a summary description of the schema alongside the JSON file.

### Added

- schema:
    - `FeatureSchema.number_of_features()`, Returns the total number of features defined in the schema as an integer.

## [22.1.3] 2026-04-09

### Fixed

- ML_trainer:
    - `DragonTabularDiTTrainer`, move tokenizer to the correct device at initialization. Override `.to_cpu()` and `.to_device()` methods to ensure the tokenizer is moved along with the model, preventing device mismatch errors during training and inference.

## [22.1.2] 2026-04-09

### Fixed

- ML_models_diffusion:
    - Reconstruction logic of the method `from_artifact_finder()` for the models `DragonAutoencoder`, `DragonDiT`, `DragonDiTGuided` now uses the `FinalizedFileHandler` class to load the model state dict, ensuring compatibility with the finalized-file format or raw state dicts, improving robustness.

## [22.1.1] 2026-04-09

### Fixed

- ML_models_diffusion:
    - Fixed a reconstruction bug in the method `from_artifact_finder()` for the models `DragonAutoencoder`, `DragonDiT`, `DragonDiTGuided`.

## [22.1.0] 2026-04-09

### Changed

- ML_callbacks:
    - `DragonModelCheckpoint`, does not require a save directory upon initialization. The save directory will be set by the Trainer when the callbacks are attached. Breaking change incompatible with previous versions.

- ML_trainer:
    - All trainer classes now require a save directory to be specified at initialization. This is used to set the save directory for callbacks, evaluation, and finalization handlers, ensuring all artifacts are organized in a consistent location. All methods that required a save directory now use the trainer's save directory by default, simplifying method signatures and usage. Breaking change incompatible with previous versions.

## [22.0.2] 2026-04-08

### Changed

- ML_evaluation:
    - `check_and_abbreviate_name()`, now only used for plotting purposes. The original target names are preserved in the metrics report for clarity. Enhanced logic to handle various edge cases more robustly.

### Fixed

- ML_trainer:
    - `DragonAutoencoderTrainer`, added a check to block `DragonPrecheltEarlyStopping` callback that rely on monotonic loss improvements, which can be violated by the uncertainty weighting loss used in autoencoder training (loss can drop below zero).

- ML_evaluation:
    - `autoencoder_metrics()`, added a check to handle cases where all samples are correctly reconstructed (all probabilities are 1.0), which would cause zero-width bins in the confidence histogram. Now explicitly defines bin edges from 0 to 1 to ensure proper histogram visualization even in edge cases.

## [22.0.1] 2026-04-08

### Fixed

- Logging messages in new modules for better clarity and consistency.

## [22.0.0] 2026-04-06

### Changed

- outlier_detection:
    - `drop_outliers_rule()`, added "reset_index" parameter to reset the index after dropping outliers.
    - `drop_outliers_mask()`, added "reset_index" parameter to reset the index after dropping outliers.

- ML_datasetmaster:
    - `DragonDataset`, added support for "diffusion" and "autoencoder" tasks.

- ML_models:
    - `DragonTabularTransformer`, Changed the forward pass to use average pooling over the sequence dimension instead of a \[CLS\] token, which allows the model to learn from all features equally and is more stable for tabular data.
    - `DragonAutoInt`, modified forward pass to include intra-block residual connections for improved training stability and performance.
    - `DragonTabNet`, modified forward pass to accumulate sparsity loss matching the original implementation by minimizing the entropy of the mask.
    - Optimized some advanced models for faster inference by removing unnecessary operations and improving tensor handling.

- schema:
    - `FeatureSchema`, added methods "to_dict()" and "from_dict()".

### Added

- keys:
    - `TaskKeys`, Added keys for "autoencoder" and "diffusion" tasks.

- New module: "ML_models_diffusion"
    - `DragonAutoencoder`, Autoencoder model for tabular data.
    - `DragonDiT`, Diffusion model using flow matching, modality-agnostic.
    - `DragonDiTGuided`, Guided version of the DiT model for tabular regression tasks.

- ML_trainer:
    - `DragonAutoencoderTrainer`, New trainer class for autoencoder used in tabular data.
    - `DragonTabularDiTTrainer`, New trainer class for training DiT models on tabular data.

- ML_configuration:
    - `FormatAutoencoderMetrics`, Format class for autoencoder training metrics.
    - `FormatTabularDiffusionMetrics`, Format class for tabular diffusion model training metrics.
    - `FinalizeAutoencoder`, Finalization handler for autoencoder models.
    - `FinalizeTabularDiffusion`, Finalization handler for tabular diffusion models.
    - `DragonAutoencoderParams`, Configuration parameters for the autoencoder model.
    - `DragonDiTParams`, Configuration parameters for the DiT model.

- ML_evaluation:
    - `autoencoder_metrics()`, Evaluates autoencoder performance using metrics like reconstruction error and latent space visualization.
    - `dit_generation_metrics()`, Evaluates the quality of samples generated by the DiT model using metrics like MMD and visualizations.

- ML_utilities:
    - `validate_torch_device()`, Validates the specified torch device string and returns a torch.device object.

## [21.1.0] 2026-03-26

### Added

- data_exploration:
    - `plot_numeric_overview_boxplot()`, Generates a boxplot overview of all numeric features in the dataset, with options for log scaling.
- New module: "outlier_detection"
    - `clip_outliers_single()`, Clips outliers in a single column based on specified bounds.
    - `clip_outliers_multi()`, Clips outliers in multiple columns based on a dictionary of bounds.
    - `drop_outliers_rule()`, Drops rows that have outlier values in specified columns based on a dictionary of bounds.
    - `drop_outliers_mask()`, Drops rows based on a boolean mask indicating outlier samples.
    - `replace_outliers_mask()`, Replaces outlier values based on a boolean mask and a specified replacement strategy.

### Changed

- data_exploration:
    - `clip_outliers_single()`, moved to the new "outlier_detection" module for better separation of concerns.
    - `clip_outliers_multi()`, moved to the new "outlier_detection" module for better separation of concerns.
    - `drop_outliers_rule()`, renamed to `drop_outliers_rule()` and moved to the new "outlier_detection" module for better separation of concerns.

## [21.0.0] 2026-03-25

### Added

- ML_trainer:
    - `DragonDistributionTrainer`, New trainer class for regression models that predict both mean and variance (uncertainty). Requires a compatible loss function like `nn.GaussianNLLLoss()`.
- ML_evaluation:
    - `distribution_metrics()`, Evaluates regression models that predict both mean and variance, calculating metrics like Gaussian NLL and generating diagnostic plots for uncertainty estimation.
    - `multi_target_distribution_metrics()`, Evaluates multi-target regression models that predict both mean and variance for each target, calculating metrics and generating diagnostic plots for each target.

### Changed

- ML_inference:
    - `DragonInferenceHandler`, added `distribution_mode` parameter to handle inference for models that predict both mean and variance. Adjusts output processing accordingly.

## [20.17.0] 2026-03-17

### Fixed

- data_exploration:
    - `plot_continuous_vs_target()`, `plot_categorical_vs_target()`, fixed plot filename saving logic.

### Changed

- Enhanced logging messages in the whole package.
- ML_evaluation:
    - `check_and_abbreviate_name()`, revamped logic for robust abbreviation of feature names.

## [20.16.0] 2026-03-16

### Changed

- ML_evaluation:
    - `check_and_abbreviate_name()`, improved abbreviation logic to handle various cases more robustly.
    - Increased default figure width for classification heatmaps for better readability with many classes.

## [20.15.0] 2026-02-06

### Changed

- path_manager:
    - `safe_move()`, renamed parameter `final_destination` to `destination_directory` for clarity.
- ML_chain:
    - `prepare_chaining_dataset()`, changed `verbose` parameter for finer control over logging verbosity.

- Install module `[MICE]`: Added dependencies for Jupyter notebook support.

### Added

- path_manager:
    - `DragonPathManager.register_subdirs()`, Automatically registers subdirectories with the same name for a list of existing parent paths.

## [20.14.1] 2026-02-05

### Changed

- data_exploration:
    - `encode_classification_target()`, added 'suffix' parameter to customize the saved class mapping filename.
    - `plot_correlation_heatmap()`, add method name prefix to saved plot filenames for better organization.

## [20.14.0] 2026-01-30

### Added

- data_exploration:
    - `filter_subset()`, Filters a DataFrame based on a dictionary of column-value conditions, with options to drop filter columns and reset index.

## [20.13.0] 2026-01-27

### Changed

- ML_evaluation_captum:
    - `captum_feature_importance()`, calculate and save feature importance percentages alongside scaled absolute values in the CSV output for better interpretability. The plot now displays relative importance percentages on the x-axis for clearer understanding of feature contributions.

## [20.12.0] 2026-01-27

### Changed

- ML_evaluation_captum:
    - `captum_feature_importance()`, added `verbose` parameter to control logging verbosity. Improved feature importance plot aesthetics with standardized x-axis scale from 0 to 1.

## [20.11.0] 2026-01-15

### Added

- ML_trainer:
    - Trainer classes now have the method `.load_checkpoint()` to load and set a specific checkpoint into the trainer.

### Changed

- keys:
    - Checkpoints generated by the `DragonModelCheckpoint` callback now use the name `DragonCheckpoint` in the saved .pth files.

## [20.10.0] 2026-01-13

### Changed

- Changed regression plot size default for better readability.
- ML_evaluation_captum:
    - `captum_feature_importance()`, feature importance plot titles now use the original target names for clarity.

## [20.9.0] 2026-01-08

### Changed

- ML_evaluation:
    - Added helper function to abbreviate long class/target names in metrics.
    - Enhance docstrings and logging.
    - Classification metrics: Anchor calibration plots start and end points to (0,0) and (1,1) for better visualization.

## [20.8.0] 2026-01-05

### Changed

- ML_evaluation:
    - Enhanced plot aesthetics for classification evaluation plots.
    - `multi_label_classification_metrics()`, added classification report heatmap visualization for an overall summary of multi-label classification performance.

### Added

- New module: "resampling"
    - `DragonResampler`, Class for resampling single-label binary or multi-class classification datasets.
        - `balance_classes()`, Downsamples majority class to match minority class size based on a specified ratio.
        - `describe_balance()`, Prints a statistical summary of the target distribution.
    - `DragonMultiResampler`, Class for resampling multi-label binary classification datasets.
        - `downsample_all_negatives()`, Downsamples rows where all target labels are negative based on a specified ratio.
        - `balance_powerset()`, Balances the dataset based on unique label combinations (Powerset).
        - `describe_balance()`, Prints a statistical summary of the multi-label target distribution.
- data_exploration:
    - `check_class_balance()`, Analyzes and visualizes class balance for single-label binary, multi-class, and multi-label binary classification targets.
    - `encode_classification_target()`, Encodes a classification target column and saves the class mapping to a JSON file.

## [20.7.1] 2026-01-04

### Fixed

- utilities:
    - `translate_dataframe_columns()`, fixed bug when translating Polars DataFrames where missing columns would raise an error.

## [20.7.0] 2026-01-04

### Added

- utilities:
    - `translate_dataframe_columns()`, Translates DataFrame column names based on a provided translation mapping.
    - `create_translation_template()`, Creates a template JSON file for column name translations.
    - `audit_column_translation()`, Audits the translation mapping against the DataFrame to identify missing or extra columns.

## [20.6.0] 2026-01-02

### Added

- ETL_cleaning:
    - `save_category_counts()`, Saves the counts and percentages of unique values in complete dataframes or specific columns to a text file.

### Changed

- ML_configuration:
    - Modified `calibration_bins` parameter to accept both integer values and 'auto' string in the following metrics format classes:
        - `BinaryClassificationMetricsFormat`
        - `MultiClassClassificationMetricsFormat`
        - `BinaryImageClassificationMetricsFormat`
        - `MultiClassImageClassificationMetricsFormat`
        - `MultiLabelBinaryClassificationMetricsFormat`
- ML_evaluation:
    - Updated calibration plot functions to handle the new `calibration_bins` parameter accepting both integer and 'auto' string.
- ETL_cleaning:
    - `DragonColumnCleaner`, added parameter `exact_matches` to allow dictionary-based exact value replacements before applying regex rules for improved performance.
    - `DragonColumnCleaner.preview()`, added `show_distribution` parameter to optionally generate a category count report for the column after cleaning.
    - `DragonDataFrameCleaner`, modified internal cleaning logic to apply exact matches before regex rules for better performance.

## [20.5.0] 2025-12-30

### Changed

- ML_optimization:
    - `DragonParetoOptimizer.run()`, added `plots_and_log` parameter to control whether to generate plots and logs during optimization. Useful for multi-run scenarios to avoid redundant outputs.
- data_exploration:
    - `apply_feature_schema()`, added `verbose` parameter to control logging verbosity during schema application.

### Added
- data_exploration:
    - `reconstruct_from_schema()`, Reconstructs a DataFrame based on a given FeatureSchema, ensuring correct column order and encoding.
- schema:
    - `FeatureSchema.save_description()`, Saves the schema description to a text file.

## [20.4.0] 2025-12-30

- Enhance classification plots default aesthetics.

### Changed

- ML_optimization:
    - `DragonParetoOptimizer.save_solutions()`, added `csv_if_exists` parameter to control behavior when the CSV file already exists.
- IO_tools:
    - `train_logger()`, allow None value for `model_parameters` to skip logging model parameters.

## [20.3.0] 2025-12-28

- Non-breaking internal refactoring and logging improvements.

### Changed

- ML_trainer:
    - `.finalize_model_training()`, now automatically outputs a report on the contents of the finalized .pth file.
- ML_optimization:
    - `DragonOptimizer`, now initialized from a `DragonOptimizerConfig` instance for consistent configuration management. Simplifying method signatures.

### Added

- ML_configuration:
    - `DragonOptimizerConfig`, Configuration class for single-objective optimization tasks.

## [20.2.0] 2025-12-26

### Changed

- ML_datasetmaster:
    - `DragonDataset`, converts single regression target columns to 2D tensors to comply with best practices in PyTorch.

### Fixed

- ML_scaler:
    - `DragonScaler.scale()`, now correctly handles 1D input tensors by reshaping them to 2D for scaling operations and reshaping back to 1D afterward. (Defensive implementation)
    - `DragonScaler.inverse_scale()`, now correctly handles 1D input tensors by reshaping them to 2D for inverse scaling operations and reshaping back to 1D afterward. (Defensive implementation)

## [20.1.1] 2025-12-25

### Changed

- ML_configuration:
    - `DragonTrainingConfig`, added new train parameters:
        - `device`
        - `finalized_filename`
        - `task`, validates against `MLTaskKeys` for robustness.

## [20.1.0] 2025-12-25

### Added

- ML_chain:
    - `derive_next_step_schema()`, derives the next step FeatureSchema for chained models based on the current schema and model inference handler.

### Changed

- ML_chain:
    - `DragonChainOrchestrator.update_with_inference()`, now appends prediction columns with a standardized prefix for consistency across chained models.
    - `augment_dataset_with_predictions()`, now appends prediction columns with a standardized prefix for consistency across chained models.

## [20.0.1] 2025-12-25

### Changed

- schema:
    - `FeatureSchema.to_json()`, If the target directory does not exist, it will be created automatically.

### Fixed

- MICE:
    - `DragonMICE.run_pipeline()`, fixed a bug when monitoring imputed columns. Now correctly identifies columns with NaN values in the input DataFrame.
    - `get_convergence_diagnostics()`, enhanced logic to reduce computational bottlenecks.

## [20.0.0] 2025-12-25

### Changed

- Internal refactoring and optimizations for all modules.
- data_exploration:
    - `encode_categorical_features()`, revamped to return both the encoded DataFrame and the mapping dictionary. Improved handling of NaN values and added detailed logging. Reduced parameters for robustness.
- Module "VIF_factor" renamed to "VIF".
- Module "MICE_imputation" renamed to "MICE". 
    - `DragonMICE`, class updated to hide internal attributes and methods. Added detailed docstrings for public methods. Added validation steps for robustness.
    - `run_mice_imputation()` function deprecated.
- ML_utilities:
    - `ArtifactFinder`, renamed to `DragonArtifactFinder`.
- Modules "ML_evaluation", "ML_sequence_evaluation", "ML_vision_evaluation", and "ML_evaluation_multi" merged into "ML_evaluation".
- Modules "ML_optimization" and "ML_optimization_pareto" merged into "ML_optimization".
- Modules "ML_models" and "ML_models_advanced" merged into "ML_models".
    - `save` methods have been unified and renamed to `save_architecture()`.
    - `load` class methods have been unified and renamed to `load_architecture()`.
- Module "ML_sequence_inference" renamed to "ML_inference_sequence".
- Module "ML_vision_inference" renamed to "ML_inference_vision".
- Modules "ML_datasetmaster", "ML_sequence_datasetmaster", and "ML_vision_datasetmaster" merged into "ML_datasetmaster".
- Module "ML_chaining_inference" moved into "ML_inference".
- Module "ML_chaining_utilities" renamed to "ML_chain".
- Module "ML_sequence_models" renamed to "ML_models_sequence".
- Module "ML_vision_models" renamed to "ML_models_vision".
- ML_configuration:
    - Renamed configuration classes for evaluation metrics.
- schema:
    - `FeatureSchema`, new class method `from_model_architecture()` to load a FeatureSchema directly from a model architecture file.

### Added

- data_exploration:
    - `split_continuous_categorical_targets()`, splits a DataFrame into 3 dataframes: continuous features, categorical features, and targets.

### Removed

- ML_models_pytab: Removed wrappers for pytorch_tabular models.
- ML_configuration_pytab: Removed configuration classes for pytorch_tabular wrapper models.

## [19.14.0] 2025-12-22

### Changed

- data_exploration:
    - `plot_continuous_vs_target()`, revamped to accept a DataFrame of continuous features and a DataFrame of targets. Generates scatter plots with regression lines for each feature-target pair. Improved data alignment and NaN handling.
    - `plot_categorical_vs_target()`, revamped to accept a DataFrame of categorical features and a DataFrame of targets. Generates box plots for each categorical feature against each numeric target. Improved data alignment and NaN handling.
    - `summarize_dataframe()`, added 'Completeness %' column to provide a quick overview of data completeness for each column. Customized percentiles in numeric summary statistics for more detailed insights.
    - `plot_correlation_matrix()`, enhanced heatmap visualization with anchored color scale from -1 to 1 for better interpretability of correlations.

## [19.13.0] 2025-12-22

### Changed

- data_exploration:
    - `plot_value_distributions()`, increased default max categories from 50 to 100, changed fill_na_with default to "MISSING DATA", updated color palette for count plots to "Oranges", and refined docstrings for clarity. Removed automatic detection of categorical columns based on cardinality threshold; now relies solely on user input for categorical columns for consistency.
    - `plot_categorical_vs_target()`, removed `plot_type` parameter to streamline functionality. Now exclusively generates box plots for categorical vs. numeric target visualizations. Updated docstrings and logging messages to reflect this change.
    - `drop_macro()`, missing data report and plots are now saved in a dedicated "Missing Report" subdirectory within the specified log directory for better organization. 

## [19.12.2] 2025-12-22

### Fixed

- Enhance logging messages and docstrings in various modules for better clarity and usability.

## [19.12.1] 2025-12-20

### Changed

- IO_tools:
    - `train_logger()`, enhanced validation for `train_config` and `model_parameters` to ensure proper dictionary conversion.
- ML_configuration:
    - `DragonTrainingConfig`, added detailed docstrings for better clarity on parameters and usage. Removed callback-specific parameters to promote compatibility with different callback implementations.
- ML_finalize_handler:
    - `FinalizedFileHandler`, improved warning messages when loading non-standard finalized files. Now displays the actual keys found in the file for easier debugging.

## [19.12.0] 2025-12-19

### Changed

- ML_callbacks:
    - `DragonModelCheckpoint`, revamped to monitor the training loss, validation loss, or both. Supports saving the best three checkpoints based on the monitored metric.
    - `DragonEarlyStopping`, split into two distinct classes for more specialized early stopping strategies.
        - `DragonPatienceEarlyStopping`, stops training after a specified number of epochs without improvement.
        - `DragonPrecheltEarlyStopping`, implements the Prechelt early stopping method based on training and validation loss trends.
    - `DragonLRScheduler`, split into two distinct classes for more specialized learning rate scheduling.
        - `DragonReduceLROnPlateau`, reduces the learning rate when a metric has stopped improving. Wrapper for PyTorch's `ReduceLROnPlateau`.
        - `DragonScheduler`, general-purpose learning rate scheduler that can wrap any PyTorch scheduler (except `ReduceLROnPlateau`) to fit the Dragon ML training loop.

### Added

- keys:
    - `TaskKeys`, consistent task key names for ML tasks in the Dragon ML pipeline.
- path_manager:
    - `clean_directory()`, removes all files and subdirectories within a specified directory.
    - `safe_move()`, safely moves a file or directory to a new location with options for renaming and overwriting.

## [19.11.0] 2025-12-18

### Changed

- path_manager:
    - `list_files_by_extension()`, added `raise_on_empty` parameter to control error raising when no files are found.
    - `list_csv_paths()`, added `raise_on_empty` parameter to control error raising when no CSV files are found.
    - `list_subdirectories()`, added `raise_on_empty` parameter to control error raising when no subdirectories are found.
- ML_utilities:
    - `ArtifactFinder`, added `strict` parameter to enforce strict loading of all artifacts. If False, missing artifacts return None silently.

## [19.10.0] 2025-12-17

- Remove package bundlers options (PyInstaller/Nuitka). These can be installed separately if needed.
- Add development dependencies to pyproject.toml for easier setup of development environments.
- Update README.md to reflect the current state of the package.

### Changed

- ML_configuration:
    - `DragonParetoConfig`, modified `continuous_bounds_map` parameter to accept a path to a directory containing the "optimization_bounds.json" file.
- ML_optimization_pareto:
    - `DragonParetoOptimizer`, modified to load continuous bounds from a file if a path is provided in the configuration.

### Fixed

- optimization_tools:
    - `make_continuous_bounds_template()`, fixed missing import.
    - `load_continuous_bounds_template()`, fixed missing import.

## [19.9.0] 2025-12-16

### Changed

- path_manager:
    - All paths are stored as absolute paths for consistency.
    - `DragonPathManager`, added `strict_to_root` parameter to enforce all paths to be within the package root directory.
    - `DragonPathManager.status()`, revamped output format for better readability.

## [19.8.2] 2025-12-15

### Fixed

- Fix minor import bug in the new "keys" module.

## [19.8.1] 2025-12-15

### Added

- New module "keys" to use consistent key names across the package.
    - `InferenceKeys`, used by inference handlers.
    - `CheckpointCallbackKeys`, used by the checkpoint callback.
    - `FinalizedFileKeys`, used for finalized model files.

## [19.8.0] 2025-12-15

### Changed

- ML_configuration:
    - `DragonTrainingConfig`, added support for arbitrary keyword arguments to enhance flexibility and future-proofing.
- ML_optimization_pareto:
    - `DragonParetoOptimizer`, Initialized from a `DragonParetoConfig` instance for consistent configuration management. Simplifying method signatures.
    - `DragonParetoOptimizer.run()`, now plots the genetic algorithm history for each target.

### Added

- ML_configuration:
    - `DragonParetoConfig`, Configuration class for Pareto optimization tasks.

## [19.7.0] 2025-12-15

### Changed

- ML_configuration: Added font size configuration to metrics format classes for better plot customization:
    - `RegressionMetricsFormat`
    - `MultiTargetRegressionMetricsFormat`
    - `BinaryClassificationMetricsFormat`
    - `MultiClassClassificationMetricsFormat`
    - `BinaryImageClassificationMetricsFormat`
    - `MultiClassImageClassificationMetricsFormat`
    - `MultiLabelBinaryClassificationMetricsFormat`
- ML_evaluation:
    - `classification_metrics()`, added support for font size configuration.
    - `regression_metrics()`, added support for font size configuration.
- ML_evaluation_multi:
    - `multi_target_classification_metrics()`, added support for font size configuration.
    - `multi_target_regression_metrics()`, added support for font size configuration.

## [19.6.0] 2025-12-14

### Added

- IO_tools:
    - `save_json()`, saves a dictionary or list to a JSON file.
    - `load_json()`, loads a JSON file with strict root type validation.
- optimization_tools:
    - `make_continuous_bounds_template()`, creates a JSON template for manual entry of continuous feature optimization bounds.
    - `load_continuous_bounds_template()`, loads the continuous feature bounds template from JSON.

### Changed

- optimization_tools:
    - `create_optimization_bounds()`, modified `continuous_bounds_map` parameter to accept both tuples and lists for bounds. Added validation to ensure correct types and lengths.

## [19.5.0] 2025-12-13

### Changed

- Module: "custom_logger" renamed to "IO_tools".
- IO_tools:
    - `train_logger()`, Modified parameters to log training configurations, model parameters, and training history to a JSON file.
- ML_utilities:
    - `ArtifactFinder`, added support for loading a FeatureSchema from the model artifacts directory.

## [19.4.0] 2025-12-12

### Changed

- schema:
    - `create_guischema_template()`, enhanced validation for multi-binary groups in GUISchema:
        - Empty groups will be skipped with a warning.
        - Columns not found in FeatureSchema will be skipped with a warning.
        - GUISchema.json, updated to use consistent key names.

- GUI_tools:
    - `DragonFeatureMaster.from_guischema()`, updated to use consistent key names in GUISchema.json. Old keys are not supported.

### Added

- data_exploration:
    - `apply_feature_schema()`, Aligns the input DataFrame with the provided FeatureSchema.
- schema:
    - `make_multibinary_groups()`, Generates multi-binary groups for the GUISchema based on column name patterns in the FeatureSchema.

## [19.3.0] 2025-12-11

### Changed

- ETL_engineering:
    - `MultiNumberExtractor`, updated default regex pattern to match only positive numbers for consistency.
    - `MultiBinaryDummifier`, updated regex handling for clean column names, allowing hyphens.

## [19.2.4] 2025-12-11

- Set Python version requirement to 3.12.* in the package metadata.

## [19.2.3] 2025-12-11

- Migrated environment to use the UV package manager.

## [19.2.2] 2025-12-10

### Fixed

- ETL_cleaning:
    - `save_unique_values()`, fixed a bug that created an empty category from empty strings.

## [19.2.1] 2025-12-10

### Fixed

- optimization_tools: 
    - `plot_optimal_feature_distributions()` and `plot_optimal_feature_distributions_from_dataframe()`, always rotate x-ticks for categorical clarity.

### Changed

- ETL_cleaning:
    - `DragonColumnCleaner`, changed default `case_insensitive` parameter to `False` for consistency.
    - `DragonDataFrameCleaner`, changed default batch size for regex rules to 150 for memory efficiency.
    - `DragonDataFrameCleaner.load_clean_save()`, added `rule_batch_size` parameter to split regex rules into smaller chunks for memory efficiency.
    - `DragonColumnCleaner.preview()`, added `rule_batch_size` parameter to split regex rules into smaller chunks for memory efficiency.

## [19.2.0] 2025-12-09

### Added

- ETL_cleaning:
    - `drop_macro_polars()`, High-performance implementation of iterative row/column pruning using Polars.
    - `DragonColumnCleaner.preview()`, preview cleaning on a column without modifying the original data.

### Changed

- ETL_cleaning:
    - `basic_clean_drop()`, now uses `drop_macro_polars()` for improved performance with large datasets.
    - `DragonDataFrameCleaner`, internal cleaning logic optimized for Polars DataFrames and LazyFrames.`

## [19.1.0] 2025-12-08

### Changed

- ETL_engineering:
    - `BinaryTransformer`, now supports regex patterns.
    - `MultiBinaryDummifier`, now supports regex patterns.
    - `KeywordDummifier`, now supports regex patterns.
    - `NumberExtractor`, robust default regex to match numbers in various formats.
    - `MultiNumberExtractor`, robust default regex to match numbers in various formats.
    - `TemperatureExtractor`, robust default regex to match temperature values in various formats.
    - `MultiTemperatureExtractor`, robust default regex to match temperature values in various formats.

## [19.0.1] 2025-12-05

### Changed

- ETL_cleaning:
    - `save_unique_values()`, adds an optional parameter to create separators between unique values in the output file.

### Fixed

- utilities:
    - `save_dataframe_filename()`, fixed a bug when saving polars dataframes.

## [19.0.0] 2025-12-04

- Major release introducing model chaining capabilities for sequential ML workflows.

### Added

- New module: "ML_chaining_utilities"
    - `augment_dataset_with_predictions()`, Augments a DataFrame with model predictions as new columns.
    - `augment_dataset_with_predictions_multi()`, Augments a DataFrame with predictions from multiple models.
    - `prepare_chaining_dataset()`, Prepares a DataFrame for chaining by separating features and targets.
    - `DragonChainOrchestrator`, Manages the data flow for a sequential chain of ML models (Model 1 -> Model 2 -> ... -> Model N).

- New_module: "ML_chaining_inference"`
    - `DragonChainInference`, Chains multiple model inference handlers to perform a unified inference process.

### Changed

- ML_optimization_pareto:
    - `_ParetoFitnessEvaluator`, now supports both standard `DragonInferenceHandler` and the new `DragonChainInference` for multi-objective optimization.
    - `DragonParetoOptimizer`, updated to handle chained inference scenarios seamlessly.

## [18.13.0] 2025-12-04

### Changed

- ML_optimization_pareto:
    - `DragonParetoOptimizer.save_solutions()`, added `float_precision` parameter to control decimal places for float columns when saving solutions.
- data_exploration:
    - `show_null_columns()`, added `use_all_columns` parameter to include all columns in the summary and plot, even those with no missing values.
    - `drop_macro()`, calls `show_null_columns()` with `use_all_columns=True` to visualize all columns before and after cleaning.
- ETL_cleaning:
    - `basic_clean_drop()`, calls `data_exploration.show_null_columns()` with `use_all_columns=True` to visualize all columns before and after cleaning.

## [18.12.1] 2025-12-03

- Internal optimizations and logging improvements.

## [18.12.0] 2025-12-03

### Added

- New module: "plot_fonts"
    - `configure_cjk_fonts()`, configures Matplotlib to use CJK fonts for proper rendering of Chinese, Japanese, and Korean characters in plots.

### Fixed

- data_exploration:
    - `drop_rows_with_missing_data()`, fixed an edge case bug where all rows were dropped when passing an empty list of columns to check.

## [18.11.0] 2025-12-03

### Changed

- data_exploration:
    - `show_null_columns()`, optional plot output to visualize missing data per column.
    - `drop_macro()`, generates plots before and after cleaning to visualize missing data.

## [18.10.1] 2025-12-03

- Minor logging fixes.

## [18.10.0] 2025-12-02

### Added

- optimization_tools:
    - `plot_optimal_feature_distributions_from_dataframe()`, Plots feature distributions from a given DataFrame of optimal solutions.

### Changed

- ML_optimization_pareto:
    - `DragonParetoOptimizer.run()`, uses the new `plot_optimal_feature_distributions_from_dataframe()` function to plot input feature distributions directly from the DataFrame of optimal solutions.
    - `DragonParetoOptimizer.save_solutions()`, optionally saves to a SQL database.

## [18.9.1] 2025-12-02

### Fixed

- ML_optimization_pareto:
    - `DragonParetoOptimizer.save_solutions()`, added validation to ensure integer casting only applies to continuous columns according to the FeatureSchema.

## [18.9.0] 2025-12-02

### Changed

- math_utilities:
    - `discretize_categorical_values()`, now returns float values for the entire array to preserve precision in mixed-type arrays.
- ML_optimization_pareto:
    - `DragonParetoOptimizer.save_solutions()`, save solutions with optional value casting for integer columns.
    - `DragonParetoOptimizer.run()`, no longer saves solutions automatically. Use `save_solutions()` method instead.

## [18.8.1] 2025-12-01

### Changed

- GUI_tools:
    - `DragonFeatureMaster.from_guischema()`, loads the GUISchema file from a given directory.

### Fixed

- schema:
    - `FeatureSchema.from_json()`, added path validation to fail early in case of an error.

## [18.8.0] 2025-12-01

### Added

- schema:
    - `create_guischema_template()`, generates a boilerplate 'GUISchema.json' file based on a FeatureSchema and additional parameters.
- GUI_tools:
    - `DragonFeatureMaster.from_guischema()`, loads configuration from a 'GUISchema.json' file.

## [18.7.0] 2025-12-01

### Changed

- ML_optimization_pareto:
    - `DragonParetoOptimizer.run()`, no longer generates 3D plots by default.
    - `DragonParetoOptimizer.plot_pareto_3d()`, generate 3D interactive plots. Accepts an optional `hue_target` parameter to color points based on a specific target.

### Fixed

- optimization_tools:
    - `plot_optimal_feature_distributions()`, fixed a bug when plotting the legend for 'target'.

## [18.6.1] 2025-12-01

### Changed

- data_exploration:
    - `reconstruct_multibinary()`, now returns a tuple with the new DataFrame and a list of modified columns.

## [18.6.0] 2025-12-01

### Added

- New dependency: `plotly`, for interactive plots.
- ML_optimization_pareto:
    - `DragonParetoOptimizer._plot_pareto_3d()`, 3D interactive HTML output using Plotly.
- data_exploration:
    - `reconstruct_multibinary()`, identifies binary columns matching a regex pattern and encodes them.

### Changed

- ML_optimization_pareto:
    - `DragonParetoOptimizer._plot_pareto_3d()`, improved static 3D plot aesthetics with enhanced labeling and layout.
    - `DragonParetoOptimizer._plot_pareto_2d()`, improved 2D plot aesthetics with enhanced labeling and layout.
    - `DragonParetoOptimizer._plot_parallel_coordinates()`, improved plot aesthetics with enhanced labeling and layout.
- data_exploration:
    - `reconstruct_binary()`, allows overwriting existing columns when encoding.

### Fixed

- optimization_tools:
    - `plot_optimal_feature_distributions()`, improved data handling to prevent SettingWithCopyWarning in pandas.

## [18.5.1] 2025-11-28

- Minor logging fixes

## [18.5.0] 2025-11-28

### Changed

- Improved logging output in all modules.
- data_exploration:
    - `encode_categorical_features()`, added validation to check for constant columns during the encoding process.

### Renamed

- Module "handle_excel" renamed to "excel_handler"

### Fixed

- ML_optimization_pareto:
    - `DragonParetoOptimizer.run()`, fixed a bug when trying to work on data from a read-only tensor.


## [18.4.0] 2025-11-28

### Added

- New module: "ML_finalize_handler", implementing the `FinalizedFileHandler` class.
    - Handles loading and validation of finalized PyTorch model artifacts.
    - Robustly handles legacy (weights-only) schemas as a fallback.
    - Ensures safe CPU-first loading before device transfer.

- ML_configuration:
    - `FinalizeSequenceSequencePrediction`, specific configuration to create a finalized-file
    - `FinalizeSequenceValuePrediction`, specific configuration to create a finalized-file
    - All finalizer classes add the specific training task.

### Changed

- ML_inference:
    - `DragonInferenceHandler`: Refactored to use `FinalizedFileHandler`.
        - The `task` argument is now optional (automatically inferred from file metadata).
        - Improved device handling by loading state dictionary on CPU first.

- ML_vision_inference:
    - `DragonVisionInferenceHandler`: Refactored to use `FinalizedFileHandler`.
        - The `task` argument is now optional.

- ML_sequence_inference:
    - `DragonSequenceInferenceHandler`: Refactored to use `FinalizedFileHandler`.
        - The `prediction_mode` argument is now optional.

- ML_trainer: Added support for updated finalizer configuration files.

### Deleted

- ML_configuration:
    - `FinalizeSequencePrediction`, replaced by more specific configuration classes.

## [18.3.1] 2025-11-28

### Fixed

- Minor public API cleaning.

- ML_utilities:
    - `ArtifactFinder`, correctly exposes the model architecture path.

## [18.3.0] 2025-11-27

### Added

- New module: "schema", exposing the `FeatureSchema` class.
    - `FeatureSchema.to_json()`, Saves the 'FeatureSchema.json' to a directory. 
    - `FeatureSchema.from_json()`, Loads the 'FeatureSchema.json' from a directory.

### Deleted

- serde: FeatureSchema serialization.
    - `serialize_schema()`
    - `deserialize_schema()` 

## [18.2.0] 2025-11-27

- Fix package setuptools build bug.

### Changed

- ML_utilities:
    - `find_model_artifacts()` renamed to `find_model_artifacts_multi()` to better reflect its functionality over multiple directories.

### Added

- ML_utilities:
    - `ArtifactFinder`, finds, processes, and returns model training artifacts from a target directory.

## [18.1.2] 2025-11-27

- Internal reorganization of modules.

## [18.1.1] 2025-11-27

### Fixed

- ML_models_advanced: Bug with class inheritance. Method resolution order (MRO) error.

## [18.1.0] 2025-11-27

### Added

- custom_logger:
    - `train_logger()`, for quickly saving training logs to JSON.

### Added

- ML_models_advanced: Added to all models
    - Enhanced docstring for model initialization.
    - Added `__repr__` following PyTorch format for model architecture representation.

## [18.0.0] 2025-11-26

### Added

- ML_utilities:
    - `build_optimizer_params()`, groups model parameters formatted for PyTorch optimizers.

- Revamped module with native model implementations "ML_models_advanced":
    - `DragonGateModel`
    - `DragonNodeModel`
    - `DragonAutoInt`
    - `DragonTabNet`

### Changed

- Clean public APIs in all modules.
- Package dependency: `pytorch_tabular` will not be included by default in the core `ML` installation. Use the additional flag `py-tab` if needed.
- ML_models_pytab, model wrappers moved to this module.
    - `PyTabGateModel`
    - `PyTabTabNet`
    - `PyTabAutoInt`
    - `PyTabNodeModel`
- ML_configuration_pytab, configuration classes moved to this module.
    - `PyTabGateParams`
    - `PyTabNodeParams`
    - `PyTabTabNetParams`
    - `PyTabAutoIntParams`

## [17.4.0] 2025-11-26

### Added

- ML_configuration:
    - added `.to_log()` method for `[Model]Params` classes and `DragonTrainingConfig` to safely create a dictionary suitable for JSON logs.

### Changed

- ML_scaler:
    - `DragonScaler.fit()` now uses the Welford's algorithm for numerical stability and data scalability.

### Fixed

- ML_models_advanced:
    - Silence pytorch_tabular logger up to Error level.
    - `DragonNodeModel`, add missing configuration values to match the API.

## [17.3.1] 2025-11-25

### Changed

- ML_models_advanced:
    - `DragonTabNet`, added mask_type function parameter
- ML_configuration:
    - `DragonTabNetParams`, updated parameters to match model.

### Fixed

- ML_models_advanced:
    - `DragonNode`, changed 'entmax' to 'entmax15' as required by pytorch_tabular
- ML_configuration:
    - `DragonNodeParams`, updated parameters to match model.

## [17.3.0] 2025-11-25

### Fixed

- ML_datasetmaster:
    - `DragonDatasetMulti`, set a default `id` attribute at initialization to automate scaler file saving.

### Added

- ML_evaluation_captum:
    - `captum_feature_importance()`, add a logger after each successful plot and report creation.
- ML_models_advanced:
    - `DragonTabNet`, Adapter for Google's TabNet (Attentive Interpretable Tabular Learning).
    - `DragonAutoInt`, Adapter for AutoInt (Automatic Feature Interaction Learning).
- ML_configuration:
    - `DragonTrainingConfig`, Configuration file for training stage.
    - Model-specific parameter configurations:
        - `DragonMLPParams`
        - `DragonAttentionMLPParams`
        - `DragonMultiHeadAttentionNetParams`
        - `DragonTabularTransformerParams`
        - `DragonGateParams`
        - `DragonNodeParams`
        - `DragonTabNetParams`
        - `DragonAutoIntParams`

### Changed

- ML_evaluation:
    - `regression_metrics()`, new default plot size (9, 6).
- ML_evaluation_multi:
    - `multi_target_regression_metrics()`, new default plot size (9, 6).
- ML_models_advanced:
    - `DragonNodeModel`, updated to run with pytorch_tabular version > 1.0. Important: The model must perform a initialization on the CPU using its method `perform_data_aware_initialization()` before training.
    - `DragonGateModel`, updated to run with pytorch_tabular version > 1.0. 
- ML_callbacks:
    - `DragonModelCheckpoint`, modified default checkpoint filename.
- ML_datasetmaster:
    - `DragonDataset`, support for target scaler (regression) and feature scaler.
    - `DragonDatasetMulti`, support for target scaler (regression) and feature scaler.
- ML_sequence_datasetmaster:
    - `DragonDatasetSequence`, save scaler using the new format. Added property methods: `train_dataset`, `validation_dataset`, `test_dataset`.
- ML_vision_datasetmaster:
    - Added new property methods to the dataset classes: `train_dataset`, `validation_dataset`, `test_dataset`.
- ML_inference:
    - `DragonInferenceHandler`, support for target scaler.
- ML_sequence_inference:
    - `DragonSequenceInferenceHandler`, support for target scaler.
- ML_scaler:
    - `DragonScaler`, new method `fit_tensor()`, useful for targets or small datasets.
- ML_trainer:
    - `DragonTrainer`, support for target scaler during evaluation (regression).
    - `DragonSequenceTrainer`, support for scaler during evaluation.

### Deprecated

- ML_evaluation_multi:
    - `multi_target_shap_summary_plot()`, deprecated function. use Captum explanation instead.

## [17.2.0] 2025-11-21

### Changed

- New modular structure:
    - `[ML]`, includes all scripts compatible with PyTorch.
    - `[ensemble]`, includes all scripts compatible with XGBoost and LightGBM.
- MICE_imputation:
    - `DragonMICE`, added support for imputing target values.

### Deleted

- Project flags:
    - `[extras]`
    - `[py-tab]`
    - `[captum]`

### Fixed

- utilities:
    - `save_dataframe_filename()` minor syntax bug for polars '.strip()' to '.strip_chars()'

## [17.1.0] 2025-11-21

### Added

- Package install flag `[extras]`, to install pytorch_tabular and captum. 

- New module: "ML_optimization_pareto"
    - `DragonParetoOptimizer`, Pareto fronts optimization for multi-target regression tasks.

### Changed 

- The core `[ML]` package accepts modern Numpy 1.* and 2.* versions, instead of strictly requiring 2.* versions.

- ML_optimization:
    - `DragonOptimizer`, add validation for regression tasks only.

## [17.0.0] 2025-11-20

### Added

- New module: "ML_evaluation_captum", using Captum API to explain PyTorch models.
- ML_evaluation_captum:
    - `captum_feature_importance()`, calculate and visualize feature importance using Captum's Integrated Gradients.
    - `captum_image_heatmap()`, importance for image classification tasks.
    - `captum_segmentation_heatmap()`, importance for segmentation tasks.
- ML_trainer: 
    - `DragonTrainer`, added `.explain_captum()` method.
    - `DragonSequenceTrainer`, added `.explain_captum()` method.

### Changed

- ML_trainer: 
    - `DragonTrainer`, method `.explain()` renamed to `.explain_shap()`, with functionality limited to regression, binary classification and multi-class classification.

- ML_optimization:
    - `FitnessEvaluator`: Modified to handle specific target indexing for multi-target models.
    - `run_optimization()`: Added intermediate database commits inside the repetition loop to prevent data loss during long-running jobs.

- SQL:
    - `DragonSQL`: Added `commit()` method to allow manual transaction commits.

- optimization_tools:
    - `plot_optimal_feature_distributions()`: Refactored column handling to robustly exclude unoptimized targets via `target_columns` parameter.

### Fixed

- ML_optimization:
    - Fixed a serialization crash by forcing conversion of NumPy types to native Python `int`/`float` before saving to SQL or JSON.
    - Fixed an `AttributeError` in single-target regression tasks by standardizing prediction handling to support both scalar and array outputs from the inference handler.

## [16.4.0] 2025-11-19

### Changed

- ML_optimization:
    - `FitnessEvaluator`, modified to handle multi-target models.
    - `DragonOptimizer`, modified to handle multi-target models.
    - `run_optimization()`, modified to handle multi-target models.

- optimization_tools:
    - `plot_optimal_feature_distributions()`, added `ignore_columns` parameter to exclude specific columns (like unoptimized targets).

## [16.3.1] 2025-11-19

### Changed

- data_exploration: `plot_continuous_vs_target()`, migrated from legacy `numpy.polyfit` to the modern `numpy.polynomial` API internally.

## [16.3.0] 2025-11-11

### Changed

- ML_vision_datasetmaster: `DragonDatasetVision.configure_transforms()`, added the Resize transform for the train transform pipeline for consistency.

### Added

- ML_vision_transformers:
    - `LetterboxResize`, Resizes an image to fit within a target size while maintaining its aspect ratio.
    - `HistogramEqualization`, Applies histogram equalization to the image, spreading out the most frequent pixel intensity values to improve contrast.
    - `RandomHistogramEqualization`, Randomly applies histogram equalization to the image with a given probability.

## [16.2.2] 2025-11-10

### Fixed

- ML_configuration: Bugs and inconsistencies.

## [16.2.1] 2025-11-09

- Cosmetic update: Better format defaults for Configuration class in "ML_configuration" and classification_metrics in "ML_evaluation".

## [16.2.0] 2025-11-09

### Changed

- ML_configuration: Standardized format configuration for metrics according to the task:
    `RegressionMetricsFormat`
    `MultiTargetRegressionMetricsFormat`
    `BinaryClassificationMetricsFormat`
    `MultiClassClassificationMetricsFormat`
    `BinaryImageClassificationMetricsFormat`
    `MultiClassImageClassificationMetricsFormat`
    `MultiLabelBinaryClassificationMetricsFormat`
    `BinarySegmentationMetricsFormat`
    `MultiClassSegmentationMetricsFormat`
    `SequenceValueMetricsFormat`
    `SequenceSequenceMetricsFormat`
- Updated the following modules to use new format configuration classes:
    - ML_evaluation
    - ML_evaluation_multi
    - ML_sequence_evaluation
    - ML_vision_evaluation
    - ML_trainer

## [16.1.0] 2025-11-08

### Added

- ML_configuration: Metadata classes to use with "ML_trainer" classes.
- ML_inference: `DragonInference.set_target_ids()`, to manually set target ids.

### Changed

- ML_evaluation: `classification_metrics()`, takes a 'class_map' to parse label names.
- ML_Datasetmaster: `DragonDataset`, propagates the class mapping attribute to train, validation, and test datasets.
- ML_vision_datasetmaster: `DragonDatasetVision`, propagates the class mapping attribute to train, validation, and test datasets.
- ML_vision_inference: `DragonVisionInferenceHandler`, Object Detection tasks no longer use a class map for outputs. Class maps are for reference only.
- ML_trainer:
    - `DragonTrainer.explain()`, uses a memory efficient sampler. 
    - `DragonTrainer.evaluate()`, automatically finds class mappings in the dataset.
    - `finalize_model_training()`, enhanced logic and robustness for all trainer classes by requiring a configuration class.
- ML_inference: 
    - `DragonInference`, parses target names and set target ids from the model file at initialization.
    - `DragonInference`, removed `target_ids` parameter for initialization.

## [16.0.0] 2025-11-07

### Added

- New module: "ML_sequence_datasetmaster"
- New module: "ML_sequence_evaluation"
    - `sequence_to_value_metrics`
    - `sequence_to_sequence_metrics`
- New module: "ML_sequence_inference"
    - `DragonSequenceInferenceHandler`
- New module: "ML_sequence_models"
- ML_trainer: 
    - `DragonSequenceTrainer`, Supports Sequence-to-Sequence and Sequence-to-Value model training.
    - `DragonTrainer.evaluate()`, supports an optional test-set format configuration for metric output.
    - `DragonTrainer.finalize_model_training()`, saves additional artifacts for classification-related tasks.
- ML_configuration: 
    - `SegmentationMetricsFormat`
    - `SequenceValueMetricsFormat`
    - `SequenceSequenceMetricsFormat`

### Changed

- ML_datasetmaster:
    - `DragonDataset`, supports "class_map" for targets.
    - `DragonDatasetSequence`, revamped and moved to "ML_sequence_datasetmaster" module.
- ML_inference: `DragonInferenceHandler`, supports class to index conversion to get label names.
- ML_models: `DragonSequenceLSTM`, revamped and moved to "ML_sequence_models".
- ML_vision_inference: `DragonVisionInferenceHandler`, refactored and enhanced robustness.

### Deleted

- RNN_forecast: functionality included in `DragonSequenceInferenceHandler`.

## [15.1.0] 2025-11-06

### Added

- ML_evaluation: `classification_metrics()`, Optimal Classification Threshold (Youden's J Statistic) calculation.
- ML_evaluation_multi: `multi_label_classification_metrics()`, Optimal Classification Threshold (Youden's J Statistic) calculation.

### Changed

- ML_trainer: 
    - `DragonTrainer`, enhanced `.evaluate()` method for automation and robustness.
    - `DragonDetectionTrainer`, enhanced `.evaluate()` method for automation and robustness.
- ML_vision_datasetmaster: `DragonDatasetVision.configure_transforms()`, added default `RandomRotation(90)` to the train transform pipeline.
- ML_datasetmaster: Enhance all classes to support train, validation, and test dataset splits.

## [15.0.0] 2025-11-06

### Added

- ML_configuration:
    - `RegressionMetricsFormat`, Optional configuration for single-target regression and multi-target regression tasks.
    - `SegmentationMetricsFormat`, Optional configuration for segmentation tasks.

### Changed

- ML_vision_evaluation: `segmentation_metrics()`, accepts its own configuration class for formatting.
- ML_scaler: `PytorchScaler` renamed to `DragonScaler`.
- ML_optimization: `MLOptimizer` renamed to `DragonOptimizer`.
- path_manager: `PathManager` renamed to `DragonPathManager`.
- MICE_imputation: `MiceImputer` renamed to `DragonMICE`.
- SQL: `DatabaseManager` renamed to `DragonSQL`.
- ensemble_inference: `InferenceHandler` renamed to `DragonEnsembleInferenceHandler`.
- ETL_cleaning: renamed classes:
    - `DragonColumnCleaner`
    - `DragonDataFrameCleaner`
- ETL_engineering: renamed classes:
    - `DragonTransformRecipe`
    - `DragonProcessor`
- GUI_tools: renamed classes:
    - `DragonGUIConfig` 
    - `DragonGUIFactory`
    - `DragonFeatureMaster`
    - `DragonGUIHandler` 
- ML_vision_inference:
    - `PytorchVisionInferenceHandler` renamed to `DragonVisionInferenceHandler`,
    - `DragonVisionInferenceHandler`, added `predict_from_pil` method. Revamped whole structure for compatibility of standardized tasks.
- ML_inference: 
    - `PyTorchInferenceHandler` renamed to `DragonInferenceHandler`.
    - `DragonInferenceHandler`, functionality updated to handle single-target and multi-target tasks. Added `set_classification_threshold()` for binary-related tasks.
- ML_callbacks: callback classes renamed to:
    - `DragonEarlyStopping` 
    - `DragonModelCheckpoint`, functionality updated to match updated ML_trainer module.
    - `DragonLRScheduler`, saves learning rate history logs for plotting.
- ML_trainer:
    - Full revamp to enhance compatibility with callbacks and evaluation functions. 
    - Added `finalize_model_training()` method to save the final weights of the trained model ready for inference.
    - `MLTrainer` renamed to `DragonTrainer`.
    - `ObjectDetectionTrainer` renamed to `DragonDetectionTrainer`.
- ML_evaluation:
    - `plot_losses()`, added support to plot learning rate history. 
    - `classification_metrics()`, accepts its own configuration class for formatting.
    - `regression_metrics()`, accepts its own configuration class for formatting.
- ML_evaluation_multi:
    - `multi_target_regression_metrics()`, accepts its own configuration class for formatting.
    - `multi_label_classification_metrics()`, accepts its own configuration class for formatting.
- ML_datasetmaster: classes renamed:
    - `DragonDataset`, added compatibility with new tasks.
    - `DragonDatasetMulti`, added compatibility with new tasks.
    - `DragonDatasetSequence`
- ML_vision_datasetmaster: classes renamed:
    - `DragonDatasetVision`
    - `DragonDatasetSegmentation`
    - `DragonDatasetObjectDetection`
- ML_models: classes renamed:
    - `DragonMLP`
    - `DragonAttentionMLP`
    - `DragonMultiHeadAttentionNet`
    - `DragonTabularTransformer`
    - `DragonSequenceLSTM`

### Deleted

- ML_inference: `PyTorchInferenceHandlerMulti`, functionality merged into the `DragonInferenceHandler` class.

## [14.8.1] 2025-11-04

### Fixed

- ML_vision_datasetmaster: `.images_per_dataset()` returns a string without new line character.

## [14.8.0] 2025-11-04

### Added

- ML_vision_datasetmaster: 
    - `VisionDatasetMaker.images_per_dataset()`, Get the number of images per dataset as a string.
    - `SegmentationDatasetMaker.images_per_dataset()`, Get the number of images per dataset as a string.
    - `ObjectDetectionDatasetMaker.images_per_dataset()`, Get the number of images per dataset as a string.

## [14.7.0] 2025-11-04

### Changed

- ML_evaluation: `classification_metrics()`, support for plotting multiclass classification tasks.

## [14.6.0] 2025-11-04

### Changed

- ML_evaluation: `classification_metrics()`, enhanced plot outputs.
- ML_evaluation_multi: `multi_label_classification_metrics()`, enhanced plot outputs.
- ensemble_evaluation: `plot_calibration_curve()`, enhanced plot outputs.
- ML_trainer: `MLTrainer.evaluate()`, compatibility added for configuration classes.

### Added

- ML_vision_transformers: `create_offline_augmentations()`, Reads images from an input directory, applies augmentations, and saves the new images to an output directory.
- New Module: "ML_configuration", to store configuration classes.
- ML_configuration:
    - `ClassificationMetricsFormat`, optional configuration for classification tasks, use in the '.evaluate()' method of the MLTrainer.
    - `MultiClassificationMetricsFormat`, optional configuration for multi-label classification tasks, use in the '.evaluate()' method of the MLTrainer.

## [14.5.0] 2025-11-03

### Fixed

- ML_vision_datasetmaster: `SegmentationDatasetMaker` and `ObjectDetectionDatasetMaker` correctly handle optional normalization transformation when the mean and std are None.
- ML_vision_transformers: `ResizeAspectFill`, fixed attribute needed for re-creation.

### Added

- ML_datasetmaster: All classes implement a comprehensive `__repr__` method.
- ML_vision_datasetmaster: All classes implement a comprehensive `__repr__` method.

## [14.4.0] 2025-11-03

### Fixed

- ML_vision_models: All models properly store the transformation object if initialized with pretrained weights.

### Added

- ML_utilities: `save_pretrained_transforms()`, serializes the transform object of pretrained models as a .joblib file.

## [14.3.1] 2025-11-03

### Fixed

- ML_vision_datasetmaster: `VisionDatasetMaker.save_transform_recipe()`, now uses introspect to save default Torchvision transformations and possibly other custom transformations in the recipe.

## [14.3.0] 2025-11-03

### Added

- ML_vision_datasetmaster: `VisionDatasetMaker.save_class_map()`, saves the class to index map to a JSON file. 

## [14.2.2] 2025-11-03

### Fixed

- ML_vision_datasetmaster: `VisionDatasetMaker`, the methods to initialize an instance correctly handle Path objects.

## [14.2.1] 2025-11-03

### Changed

- ML_vision_datasetmaster: `VisionDatasetMaker`, correctly handles optional normalization transformation when the mean and std are None.

## [14.2.0] 2025-11-02

### Added

- New optional dependencies `pytorch_tabular`, and `omegaconf`. Required for the module "ML_models_advanced".
- Updated third-party licenses.
- ML_models_advanced: 
    - `DragonGateModel`, Adapter for the Gated Additive Tree Ensemble (GATE) model from the 'pytorch_tabular' library.
    - `DragonNodeModel`, Adapter for the Neural Oblivious Decision Ensembles (NODE) model from the 'pytorch_tabular' library.

## [14.1.0] 2025-11-02

### Changed

- data_exploration: `plot_value_distributions()`, new enhanced plotting logic.

### Added

- data_exploration:
    - `plot_continuous_vs_target`, Plots each continuous feature against each target to visualize linear relationships.
    - `plot_categorical_vs_target`, Plots each categorical feature against each numeric target using box or violin plots.

## [14.0.0] 2025-11-01

### Changed

- ML_trainer: `MLTrainer`, modified logic to handle segmentation tasks.
- custom_logger: `custom_logger()`, adding a timestamp to the log is optional.
- ML_datasetmaster: 
    - `VisionDatasetMaker`, revamped to improve conciseness. Supports loading images from a single directory or several directories. Moved to "ML_vision_datasetmaster"
    - `ResizeAspectFill`, moved to "ML_vision_transformers"

### Added

- New project dependency: `torchmetrics`
- New module: "ML_vision_transformers"
- New module: "ML_vision_evaluation"
- New module: "ML_vision_models"
- New module: "ML_vision_inference"
- New Module: "ML_vision_datasetmaster"
- ML_utilities: `inspect_model_architecture()`, Saves a human-readable text summary of a model's instantiated architecture, including parameter counts.
- ML_trainer: `ObjectDetectionTrainer`, Automates the training process of an Object Detection Model
- ML_vision_inference: `PyTorchVisionInferenceHandler`, Handles loading a PyTorch vision model's state dictionary and performing inference.
- ML_vision_datasetmaster: 
    - `SegmentationDatasetMaker`, Creates processed PyTorch datasets for segmentation from image and mask folders.
    - `ObjectDetectionDatasetMaker`, Creates processed PyTorch datasets for object detection from image and JSON annotation folders.
- ML_vision_evaluation:
    - `segmentation_metrics()`, Calculates and saves pixel-level metrics for segmentation tasks.
    - `object_detection_metrics()`, Calculates and saves object detection metrics (mAP) using the torchmetrics library.
- ML_vision_models:
    - `DragonResNet`, A customizable wrapper for the torchvision ResNet family.
    - `DragonEfficientNet`, A customizable wrapper for the torchvision EfficientNet family.
    - `DragonVGG`, A customizable wrapper for the torchvision DragonVGG family.
    - `DragonFCN`, A customizable wrapper for the torchvision FCN family.
    - `DragonDeepLabv3`, A customizable wrapper for the torchvision DeepLabv3 family.
    - `DragonFastRCNN`, A customizable wrapper for the torchvision Faster RCNN family.

## [13.8.0] 2025-10-31

### Changed

- custom_logger: `custom_logger()`, new parameter to enforce dictionary output as JSON or CSV.

### Added

- ML_utilities:
    - `get_model_parameters()`, calculates the total and trainable parameters of a PyTorch model.
    - `inspect_pth_file()`, inspects a .pth file (e.g., checkpoint) and saves a human-readable JSON summary of its contents.
    - `set_parameter_requires_grad()`, freezes or unfreezes parameters in a model.

## [13.7.0] 2025-10-30

### Added

- MICE_imputation: `MiceImputer`, a modern MICE imputation pipeline that uses a FeatureSchema to correctly discretize categorical features after imputation.
- utilities:
    - `save_dataframe_with_schema()`, saves a Pandas Dataframe into a CSV file, strictly validating its feature columns against a FeatureSchema.
    - `load_dataframe_with_schema()`, loads a CSV file into a Pandas DataFrame, strictly validating its feature columns against a FeatureSchema.

## [13.6.0] 2025-10-30

### Changed

- utilities:
    - `save_dataframe_filename()`, converts empty strings to None before saving the CSV file.
    - `load_dataframe()`, loads empty strings as None values.

## [13.5.0] 2025-10-30

### Changed

- ML_evaluation: `shap_summary_plot()`, fix a numpy shape error for plotting values. Set default explainer to KernelExplainer for better compatibility with all models.
- ML_evaluation_multi: `multi_target_shap_summary_plot()`, Set default explainer to KernelExplainer for better compatibility with all models.
- ML_trainer: `MLTrainer.explain_attention()`, will attempt to obtain feature names from the dataset if not explicitly provided.

## [13.4.0] 2025-10-29

### Changed

- ML_datasetmaster: `DatasetMaker` and `DatasetMakerMulti`'s parameter `scaler` now must be explicitly provided with the options "fit", "none", or a `ML_scaler.PytorchScaler` instance.

## [13.3.2] 2025-10-29

### Fixed

- math_utilities: `discretize_categorical_values()`, fixed bug in the implementation.

### Changed

- ML_models: `TabularTransformer` default parameter values adjusted. Added description.

## [13.3.1] 2025-10-29

### Fixed

- serde: Serialization and Deserialization functions will log the type() if it is a common type or the object if it is not. 

## [13.3.0] 2025-10-29

### Added

- `FeatureSchema`: implemented __repr__ for clean logging.

### Changed

- serde: 
    - Serialization and Deserialization functions will log the type() if it is a common type or the object if it is not. 
    - Added a guard that fails early when attempting to save None objects.

## [13.2.1] 2025-10-29

### Added

- `FeatureSchema`: `save_artifacts()`, wrapper to save all feature names, continuous feature names, and categorical feature names to separate text files.

### Changed

- `FeatureSchema`: The save methods will fail with a warning if the value is empty.

## [13.2.0] 2025-10-29

### Added

- `FeatureSchema` can directly be called from main module as `from ml_tools import FeatureSchema`
- `FeatureSchema`:
    - `save_all_features()`, Saves all feature names to a text file.
    - `save_continuous_features()`, Saves continuous feature names to a text file.
    - `save_categorical_features()`, Saves categorical feature names to a text file.

- serde:
    - `serialize_schema`, serializes a `FeatureSchema` object to a .joblib file.
    - `deserialize_schema`, deserializes a `FeatureSchema` object from a .joblib file.

## [13.1.0] 2025-10-28

### Added

- data_exploration: `finalize_feature_schema()`, Analyzes the final features DataFrame to create a definitive "single source of truth" for column order and type (categorical vs. continuous) for the entire ML pipeline. Returns a `FeatureSchema` NamedTuple instance.

### Changed

- ML_models: `TabularTransformer`, overhauled to make use of a `FeatureSchema` instance.
- optimization_tools: `create_optimization_bounds()`, overhauled to make use of a `FeatureSchema` instance.
- ML_optimization: `MLOptimizer`, overhauled to make use of a `FeatureSchema` instance. Automatically uses `create_optimization_bounds()` under the hood.
- ML_datasetmaster: `DatasetMakerMulti`, `DatasetMaker`, overhauled to make use of a `FeatureSchema` instance.

### Removed

- data_exploration: `create_transformer_categorical_map()` in favor of the `FeatureSchema` class implementation.
- Module: "ML_simple_optimization", incompatible with new robust pipeline.
- Jupyter notebook examples, outdated.

### Deprecated

- PSO_optimization: legacy module for simple optimizations using ensemble models.

## [13.0.0] 2025-10-28

### Added

- ML_trainer: 
    - `MLTrainer.to_cpu()`, moves the model to the CPU and updates the trainer's device setting.
    - `MLTrainer.to_device()`, moves the model to the specified device and updates the trainer's device setting.

### Changed

- ML_trainer: `MLTrainer.fit()`, allows training to be resumed from a previously saved checkpoint.
- ML_callbacks: `ModelCheckpoint`, Now saves a comprehensive training checkpoint as a dictionary including model state, optimizer state, LR scheduler, epoch, and best score.
- ML_inference: Inference Handler classes updated to be backward-compatible and also use the new comprehensive checkpoints.

### Fixed

- ML_evaluation_multi, ML_evaluation: Ignore UserWarning when using SHAP Deep Explainer.

## [12.13.0] 2025-10-28

### Changed

- ML_evaluation_multi, ML_evaluation: Changed the default SHAP explainer from KernelExplainer to DeepExplainer. SHAP explanations will now run on the provided `torch.device`.
- ML_trainer: `MLTrainer.explain()`, updated to reflect the changes on the SHAP explanation functions.

## [12.12.0] 2025-10-27

### Changed

- ML_datasetmaster: Parameter "save_dir" renamed to "directory" for consistency in the method `save_scaler()`. Affecting the classes `DatasetMaker` and `DatasetMakerMulti`.
- ML_models: `TabularTransformer`'s parameter "categorical_map" renamed to "categorical_index_map" for clarity.
- ML_callbacks: Enhanced docstring for callback classes: `ModelCheckpoint`, `EarlyStopping`, and `LRScheduler`.

### Added

- ML_datasetmaster: 
    - `DatasetMaker` and `DatasetMakerMulti`:
        - New method `save_artifacts()`, saves feature names, target names, and scaler if any.
        - New methods as properties: `number_of_features`, `number_of_targets`. 

## [12.11.0] 2025-10-27

### Changed

- serde: `deserialize_object()`, will always raise an exception in case of an error.

## [12.10.0] 2025-10-24

### Added

- custom_logger: `compare_lists()`, compares two lists and saves a JSON report of the differences.

## [12.9.2] 2025-10-24

### Changed

- data_exploration: `reconstruct_one_hot()`, the baseline category name can also be set to None. Default is still "Other".

## [12.9.1] 2025-10-24

### Changed

- data_exploration: `reconstruct_one_hot()`, the baseline category name can be passed, it defaults to "Other".

## [12.9.0] 2025-10-24

### Changed

- data_exploration: 
    - `encode_categorical_features()`, the function now safely handles null-label collisions when encode_nulls=True.
    - `reconstruct_one_hot()`, The function signature has been fundamentally changed to support the reversal of drop_first=True (baseline) encodings.

## [12.8.0] 2025-10-23

### Changed

- ML_utilities: `select_features_by_shap()`, added option to save resulting feature names as a txt file to a directory.
- optimization_tools: `create_optimization_bounds()`, continuous column names provided but not found in the dataset will be skipped with a warning instead of raising an error.

## [12.7.0] 2025-10-23

### Added

- utilities: `load_dataframe_greedy()`, greedily loads the first found CSV file from a directory into a Pandas DataFrame.

## [12.6.0] 2025-10-23

### Changed

- utilities: 
    - `save_dataframe()`, renamed to `save_dataframe_filename()` to better reflect that it constructs the output path from a separate directory and filename.
    - `save_dataframe_path()`, renamed to `save_dataframe()`, saves a dataframe directly to a path.

### Fixed

- Use the correct form of helper functions in all scripts.

## [12.5.0] 2025-10-23

### Changed

- serde: `serialize_object()`, renamed to `serialize_object_filename()` to better reflect that it constructs the output path from a separate directory and filename.

### Added

- serde: `serialize_object()`, serializes a Python object using joblib to a specific file path.

## [12.4.0] 2025-10-23

### Changed

- data_exploration: `standardize_percentages()`, added a verbose parameter to print the names of columns standardized.

## [12.3.0] 2025-10-21

### Added

- ML_optimization: `FitnessEvaluator`, handles the on-the-fly discretization of categorical features serving as a fitness function.

### Changed 

- ML_optimization: 
    - `MLOptimizer` class refactored to instantiate and use the new `FitnessEvaluator`, separating the evaluation logic from the optimization setup.
    - `create_pytorch_problem` function refactored to accept a `FitnessEvaluator` instance instead of a `PyTorchInferenceHandler`. 

## [12.2.0] 2025-10-20

### Added

- data_exploration: `reconstruct_binary()`, reconstructs new categorical columns from existing binary (0/1) columns.
- optimization_tools: `create_optimization_bounds()`, support for UTF-8 characters in CSV files.

## [12.1.0] 2025-10-20

### Added

- data_exploration: `drop_outlier_samples()`, for dropping outlier samples (rows) from a DataFrame.
- optimization_tools: `create_optimization_bounds()`, generates the lower and upper bounds lists for the ML optimizer.

### Changed 

- math_utilities: `discretize_categorical_value()`, support for 1D arrays added.
- ML_optimization: 
    - Brand new algorithm logic to handle categorical features properly.
    - Old implementations renamed to "ML_simple_optimization", useful when there is only binary features and no one-hot or other categorical features. Deprecated.
- optimization_tools: `plot_optimal_feature_distributions()`, modified to support new categorical handling.

## [12.0.1] 2025-10-18

- Minor fix for conda-forge release.

## [12.0.0] 2025-10-17

### Changed

- Recommended Python version 3.12.
- ensemble_learning: `run_ensemble_pipeline()`, the model will be saved by default.
- data_exploration: `plot_correlation_heatmap()`, the plot title must be explicitly defined, automatic suffix added.
- ETL_engineering: `AutoDummifier`, no longer returns '_null' category columns.
- utilities: 
    - `select_features_by_shap()`, the SHAP value threshold must be explicitly defined.
    - `normalize_mixed_list()`, moved to module "math_utilities".
    - `threshold_binary_values()`, moved to module "math_utilities".
    - `threshold_binary_values_batch()`, moved to module "math_utilities".
    - `find_model_artifacts()`, moved to module "ML_utilities".
    - `select_features_by_shap()`, moved to module "ML_utilities".
    - `serialize_object()`, moved to module "serde".
    - `deserialize_object()`, moved to module "serde".

### Added

- New module: "ML_utilities"
- New module: "serde"
- New module: "math_utilities"
- math_utilities: `discretize_categorical_value()`, rounds specified columns of a 2D NumPy array to the nearest integer and clamps the result to a valid categorical range.
- utilities: `save_dataframe_path()`, convenience wrapper for `save_dataframe()` using a single Path object.

### Removed

- Optional dependency: Base CPU installation of PyTorch.
- Optional dependency: independent installation of matplotlib and seaborn.

## [11.1.1] 2025-10-17

### Fixed

- ETL_engineering: `MultiNumberExtractor`, fix bug when parsing non-existent numbers.

## [11.1.0] 2025-10-17

### Changed

- ETL_engineering: Standardize output column names of transformer classes returning a DataFrame to better work with the `DataProcessor` pipeline.
- ETL_cleaning: `save_unique_values()`, preserves original column order in the output filenames by default.

## [11.0.0] 2025-10-16

### Changed

- ETL_engineering: 
    - `TransformationRecipe`, the parameters `output_col_names()` is now optional. If None, the column names will be the same as returned by the transformer (DataFrame) or as the original input name (Series).
    - `DataProcessor`, can add a common prefix to the outputs of any transformer.

### Added

- New Module: 'constants', general purpose STEM constants.

- ETL_cleaning: 
    - Enhanced cleaning regex strategy for base cleaner functions.
    - `save_unique_values()`, new optional parameter to preserve original column order in the output filenames.

- ETL_engineering: `MolecularFormulaTransformer`, parses a Polars Series of molecular formula strings into a wide DataFrame.

## [10.15.0] 2025-10-13

### Added

- ML_optimization: `MLOptimizer`, a wrapper class for setting up and running EvoTorch optimization tasks.

## [10.14.0] 2025-10-13

### Changed

- ETL_cleaning: 
    - Enhanced cleaning regex strategy for base cleaner functions.
    - `basic_clean_drop()` and `basic_clean()` now include the parameter `all_lowercase` that controls whether all values should be normalized to lowercase in the cleaning process.

## [10.13.0] 2025-10-13

### Added

- Add dependency `pyarrow` for the core project modules: "Machine Learning" and "MICE". Dependency required for ETL_cleaning.

### Removed

- Removed the core project module "Base".

## [10.12.1] 2025-10-13

### Changed

- ETL_cleaning: enhanced cleaning regex strategy for base cleaner functions.

## [10.12.0] 2025-10-13

### Changed

- ML_models: `TabularTransformer`, API has been simplified and made more robust. It now accepts an 'in_features' argument instead of 'numerical_indices'.

### Added

- data_exploration:
    - `encode_categorical_features()`, automates the label encoding of specified categorical columns and returns a dictionary containing their mappings.
    - `create_transformer_categorical_map()`, generates the 'categorical_map' required by the 'TabularTransformer' model.
    - `reconstruct_one_hot()`, function to collapse one-hot encoded columns back into a single categorical feature.

## [10.11.2] 2025-10-12

### Fixed

- path_manager: `PathManager.__setattr__` fixed and working.

## [10.11.1] 2025-10-11

### Changed

- utilities: `deserialize_object()`, added runtime type validation. The function signature was updated using typing.TypeVar for improved static typing.

## [10.11.0] 2025-10-11

### Changed

- path_manager: `PathManager` now supports direct attribute access for all paths, providing a cleaner, safer, and more modern way to interact with class instances.

## [10.10.1] 2025-10-10

### Fixed

- SQL: `DatabaseManager`, fixed bug with table names. Now all methods use a sanitized string version of the input table name.

## [10.10.0] 2025-10-10

### Changed

- ML_models: Attention-related models now have the attribute `has_interpretable_attention`, to check if the attention mechanism can be interpreted.
- ML_trainer: `MLTrainer.explain_attention()`, checks if the model attention is compatible before executing.

### Added

- ML_evaluation: `plot_attention_importance()`, added a parameter to control the number of features to be plotted.

## [10.9.0] 2025-10-07

### Changed

- ensemble_evaluation: `get_shap_values()` now saves a SHAP summary as a csv file.
- SQL: `DatabaseManager`, sanitizes the table name before creation.
- utilities: `load_dataframe()`, supports loading all columns or a subset of columns.

### Added

- utilities: `select_features_by_shap()`, scans subdirectories to find SHAP summary CSVs, then extracts feature names whose mean absolute SHAP value meets a specified threshold.

## [10.8.0] 2025-10-07

### Added

- path_manager: `list_subdirectories()`, scans a directory and returns a dictionary of its immediate subdirectories.
- utilities: `find_model_artifacts`, scans trained model directories to find paths to model weights, scalers, model architecture, feature names, and target names.
- ML_datasetmaster: `DatasetMaker` and `DatasetMakerMulti` now return and/or save a list of target names with the attribute `.target_names` and method `save_target_names()`.
- ML_scaler: `PytorchScaler`, added 'verbose' parameters to some methods.

## [10.7.0] 2025-10-07

### Fixed

- ML_datasetmaster: internal training and test datasets based on `_PytorchDataset` will correctly inherit the feature names and target names from the classes using them.
- ML_trainer: `MLTrainer.explain()` correctly handles Datasets with feature names and target names as needed.
- ML_scaler: `PytorchScaler.save()` properly handles filepaths.

## [10.6.0] 2025-10-07

### Added

- ML_models: Added methods to the model classes:
    - `.save()`, saves the model's architecture to an JSON file.
    - `.load()`, loads a model architecture from a JSON file or a directory containing a JSON file.

### Removed

- ML_models:
    - `load_architecture()`, use model method instead.
    - `save_architecture()`, use model method instead.

## [10.5.0] 2025-10-07

### Added

- data_exploration: `clean_column_names()`, cleans DataFrame column names by replacing special characters.

## [10.4.2] 2025-10-07

### Fixed

- ETL_engineering: `TemperatureExtractor`, bug when using the average_mode.

## [10.4.1] 2025-10-06

### Fixed

- ETL_engineering: 
    - `MultiTemperatureExtractor`, bug with lazy evaluation of Null values.
    - `TriRatioCalculator`, bug with lazy evaluation of Null values.

## [10.4.0] 2025-10-06

### Added

- ETL_engineering: 
    - `TemperatureExtractor`, extracts temperature values from a string column.
    - `MultiTemperatureExtractor`, extracts multiple temperature values from a single string column into several new columns.
    - `AutoDummifier`, now has an optional 'drop_first' parameter.

## [10.3.0] 2025-10-05

### Added

- ETL_engineering:
    - `DataProcessor.load_transform_save()`, convenience wrapper for the transform method that includes automatic dataframe loading and saving.
    - `RatioCalculator`, includes optional handling for zeros and single numbers.
    - `TriRatioCalculator`, A transformer that handles three-part ("A:B:C") and two-part ("A:C") mixed ratios.

## [10.2.1] 2025-10-04

### Added

- ETL_cleaning: expanded regex rules for basic data cleaners.

## [10.2.0] 2025-10-04

### Added

- ETL_cleaning: `basic_clean_drop()`, combines `basic_clean()` and `drop_macro()` (from the "data_exploration" module).

## [10.1.1] 2025-10-03

### Added

- ETL_cleaning: `save_unique_values()` now has a verbose parameter.

## [10.1.0] 2025-10-03

### Changed

- ETL_cleaning:
    - `basic_clean()`, expanded full-width character cleaning.
    - `ColumnCleaner`, no longer performs regex pattern validation using an incompatible engine.

## [10.0.1] 2025-10-01

### Fixed

- ETL_cleaning: minor logging tweaks.

## [10.0.0] 2025-10-01

### Added

- New module: ETL_cleaning
- ETL_cleaning: `basic_clean()`, performs a comprehensive, standardized cleaning on all columns of a CSV file.

### Changed

- Moved from "ETL_engineering" to "ETL_cleaning":
    - `save_unique_values()`
    - `ColumnCleaner`
    - `DataFrameCleaner`

## [9.2.0] 2025-09-30

### Added 

- ETL_engineering: 
    - `DataFrameCleaner` and `ColumnCleaner` can now handle cleaning of values to 'None'. 
    - `DataFrameCleaner.clean()`, added the option to work on a clone of the dataframe.
    - `DataFrameCleaner.load_clean_save()`, convenient wrapper that encapsulates the entire cleaning process into a single call.

## [9.1.0] 2025-09-29 

### Changed

- ETL_engineering: `save_unique_values()`, reduce log output to avoid cluttering the terminal.
- handle_excel: `validate_excel_schema()`, now displays the cause(s) of any problem found.

## [9.0.0] 2025-09-28

### Added

- New optional dependency "colorlog" library for enhanced log visualizations.
- ETL_engineering: `save_unique_values()`, Loads a CSV file, then analyzes it and saves the unique non-null values from each column into separate text files.

### Changed

- Visualization change to the package's logger output in all modules.

## [8.2.0] 2025-09-26

### Added

- ETL_engineering: `AutoDummifier`, A transformer that performs one-hot encoding on a categorical column.

## [8.1.0] 2025-08-19

### Added

- data_exploration: `drop_macro()`, iteratively removes rows and columns with excessive missing data.

## [8.0.0] 2025-08-09

### Added

- ML_datasetmaster: `DatasetMakerMulti`, handle multi-target regression or multi-label-binary classification tasks.
- ML_inference: 
    - `PyTorchInferenceHandlerMulti`, handle multi-target regression or multi-label-binary classification tasks.
    - `PyTorchInferenceHandler`, added method `quick_predict()`, convenience wrapper to get a mapping {target_name: prediction/label} for regression and classification.
- ML_evaluation_multi: New module that contains metric-evaluation functions for multi-target regression or multi-label-binary classification tasks.:
    - `multi_target_regression_metrics()`
    - `multi_label_classification_metrics()`
    - `multi_target_shap_summary_plot()`

### Changed

- ML_trainer: Updated logic to work with multi-target regression or multi-label-binary classification tasks.

## [7.0.0] 2025-08-07

### Added

- ML_models: 
    - `AttentionMLP`, A Multilayer Perceptron that incorporates an Attention layer to dynamically weigh input features.
    - `MultiHeadAttentionMLP`, A Multilayer Perceptron that incorporates a MultiheadAttention layer to process the input features.
    - `TabularTransformer`,  A Transformer-based model for tabular data tasks.
- ML_scaler: `PytorchScaler`, Standardizes continuous features in a PyTorch dataset by subtracting the mean and dividing by the standard deviation.
- ML_evaluation: `plot_attention_importance()`, Aggregates attention weights and plots global feature importance.
- ML_trainer: `MLTrainer.explain_attention()`, Automates the generation of a feature importance plot based on attention weights.

### Removed

- ML_datasetmaster: Original `DatasetMaker`, deprecated functionality.

### Changed

- ML_evaluation: `shap_summary_plot()`, "save directory" is no longer optional.
- ML_trainer: `MLTrainer.explain()`, modified parameters to match new SHAP functionality.
- ML_datasetmaster: 
    - `SimpleDatasetMaker` renamed to `DatasetMaker`.
    - `DatasetMaker` automates the creation and usage of a `PytorchScaler`.
    - `SequenceMaker` makes use of the `PytorchScaler` instead of Scikit-learn's scaler.

## [6.4.1] 2025-08-06

### Fixed

- ML_inference: `multi_inference_regression()` and `multi_inference_classification()` return python float instead of numpy float for single vector inference.

## [6.4.0] 2025-08-06

### Added

- ML_inference: `multi_inference_regression()` and `multi_inference_classification()`, perform inference using multiple models on a single feature vector.

## [6.3.0] 2025-08-05

### Added

- ML_inference: `PyTorchInferenceHandler`, optional "target_id" attribute.
- ML_models: `save_architecture()` and `load_architecture()` for pytorch models implementing the method `get_config()`.
- custom_logger: `save_list_strings()` and `load_list_strings()` save and load a list of strings to and from a text file.
- ML_datasetmaster: `DatasetMaker` and `SimpleDatasetMaker` can save feature names as text files using the `save_feature_names()` method.

## [6.2.1] 2025-08-01

### Fixed 

- ML_callbacks: `ModelCheckpoint` sanitize filename before using it.

## [6.2.0] 2025-08-01

### Changed

- ML_optimization: Better default values for operators of the Genetic Algorithm to encourage exploration.
- ML_callbacks: `ModelCheckpoint` now accepts an optional checkpoint filename.
- optimization_tools: `plot_optimal_feature_distributions()` automatically generates an output subdirectory to save plots.

## [6.1.2] 2025-08-01

### Fixed

- ML_optimization: Save evolution logs with target names to prevent overwriting.

## [6.1.1] 2025-08-01

### Fixed

- ML_optimization: Make copies of boundary lists to prevent unintended changes when running multiple repetitions.

## [6.1.0] 2025-08-01

### Fixed

- ML_optimization: Make correct use of the evotorch library.

### Changed

- ML_inference: `PyTorchInferenceHandler` will use 4 methods to handle return types as numpy array or torch tensor:
    - `predict_numpy()`
    - `predict_batch_numpy()`
    - `predict()`
    - `predict_batch()`

## [6.0.1] 2025-08-01

### Fixed

- ensemble_evaluation: `plot_calibration_curve()` Fix title display.
- ML_evaluation: `shap_summary_plot()` Fix title and axis labels display.

## [6.0.0] 2025-07-31

### Added 

- ensemble_evaluation: 
    - `plot_precision_recall_curve()`, for classification models.
    - Integrated classification report heatmap into the `evaluate_model_classification()` function.
    - `plot_calibration_curve()`, reliability diagram for a classifier.
    - `plot_learning_curves()`, generates and saves a plot of the learning curves for a given estimator to diagnose bias vs. variance.
    - Integrated histogram of residuals into the `evaluate_model_regression()` function.

- ML_evaluation:
    - `classification_metrics()`
        - Save directory no longer optional.
        - Added precision-recall curve plot.
        - Added classification report heatmap.
        - Added calibration curve plot.
    - `regression_metrics()`
        - Save directory no longer optional.
        - Added histogram of residuals.

### Changed

- ensemble_learning: 
    - split into 2 modules: "ensemble_learning" and "ensemble_evaluation". 
    - `dataset_yielder()` renamed to `train_dataset_yielder()` and moved to "utilities".
- ML_trainer: 
    - `MyTrainer` renamed to `MLTrainer`.
    - method `explain()` has a new default of 'n_samples = 1000'.
- keys:
    - `LogKeys` renamed to `PyTorchLogKeys`.
    - `ModelSaveKeys` renamed to `EnsembleKeys`.

## [5.3.1] 2025-07-31

### Fixed

- ML_evaluation: `shap_summary_plot()` now works properly using a KernelExplainer for robustness.
- ML_trainer: Train set dataloader now drops the last batch if it is incomplete to prevent errors in certain situations when the last batch has only 1 sample.

## [5.3.0] 2025-07-30

### Changed

- ML_callbacks: change `np.Inf` to `np.inf`, requiring Numpy version >= 2.0.
- Fixed dependency `Numpy>=2.0` for the core Machine Learning modules.
- utilities: Use module logger instead of print.
- data_exploration: Use module logger instead of print.

### Fixed

- ML_datasetmaster, correct dtype when creating datasets for regression tasks.

## [5.2.2] 2025-07-28

### Added

- ML_models:
    - `MultilayerPerceptron` add string representation.
    - `SequencePredictorLSTM` add string representation.

## [5.2.1] 2025-07-28

### Changed

- ML_datasetmaster: `SimpleDatasetMaker` now has a default ID attribute set to None and can be manually set to any string if needed.
- ML_callbacks: Enhanced docstrings.
- ML_trainer: Enhanced docstrings.

### Fixed

- ML_optimization: `create_pytorch_problem()` the inner fitness function will correctly handle continuous and binary values.

## [5.2.0] 2025-07-28

### Added

- New module: "ML_models"
- ML_models:
    - `MultilayerPerceptron`, a versatile Multilayer Perceptron (MLP) for regression or classification tasks.
    - `SequencePredictorLSTM`, a simple LSTM-based neural network for sequence-to-sequence prediction tasks.

## [5.1.0] 2025-07-28

### Added

- ML_datasetmaster: `SimpleDatasetMaker`, a streamlined PyTorch dataset maker for pre-processed, numerical pandas DataFrames.

## [5.0.0] 2025-07-24

### Added

- New dependency: Evotorch.
- New modules:
    - "ML_optimization"
    - "optimization_tools"
- ML_optimization: Optimization algorithm to be used with PyTorch models.
    - `create_pytorch_problem()`, Creates and configures an EvoTorch Problem and Searcher.
    - `run_optimization()`, Runs the evolutionary optimization process, with support for multiple repetitions.
- optimization_tools:
    - `parse_lower_upper_bounds()`,
    - `plot_optimal_feature_distributions()`

### Changed

- PSO_optimization: `parse_lower_upper_bounds()`, `plot_optimal_feature_distributions()` moved to "optimization_tools".
- datasetmaster: renamed to "ML_datasetmaster", part of the PyTorch tools environment.

## [4.5.0] 2025-07-24

### Added

- Simplified import for `custom_logger()` as `from ml_tools import custom_logger`
- PSO_optimization: `parse_lower_upper_bounds()` to automate boundary list creation from a dictionary.

## [4.4.0] 2025-07-23

### Fixed

- data_exploration: `split_features_target()` validates target columns to prevent errors.

### Changed

- custom_logger: `custom_logger()` now has no base dependencies and can be used anywhere.

## [4.3.0] 2025-07-23

### Changed

- data_exploration:
    - `drop_rows_with_missing_data()` validates target columns before using them.
    - `drop_columns_with_missing_data()` accepts column names to be skipped from the process.

## [4.2.2] 2025-07-23

### Fixed

- ETL_engineering: `RatioCalculator` will not raise a confusing exception when handling messy data, instead it will just output 'None'.

## [4.2.1] 2025-07-23

### Fixed

- ETL_engineering: `KeywordDummifier` will properly handle expressions before trying to convert them to a Dataframe.

## [4.2.0] 2025-07-21

### Added

- path_manager: `PathManager` can now also handle Nuitka bundled applications.
- APP bundlers: Pyinstaller, Nuitka.

## [4.1.0] 2025-07-21

### Added

- New module: "SQL"
    - `DatabaseManager`, A user-friendly context manager for handling SQLite database operations.

### Changed

- PSO_optimization
    - Updated logic to save best results to a .csv directly and incrementally, instead of loading them all in memory.
    - Supports saving data to a SQL database, working with `SQL.DatabaseManager` under the hood.

## [4.0.0] 2025-07-19

### Added 

- ML_inference: `PyTorchInferenceHandler` handles inference of pytorch models.
- ensemble_inference: handles inference of boosting models.
- Example notebooks in the GitHub repository.

### Changed

- Package base dependencies removed. Install grouped dependencies for specific usage instead. Check README for more information.
- path_manager: `PathManager` supports both development mode and applications bundled with Pyinstaller.
- logger:
    - `custom_logger()`: moved to its own module "custom_logger". No longer supports logging to excel, for dependency simplicity.
    - renamed to "_logger", now only used internally.
- utilities:
    - `sanitize_filename()` moved to "path_manager".
    - `make_fullpath()` moved to "path_manager".
    - `list_csv_paths()` moved to "path_manager".
    - `list_files_by_extension()` moved to "path_manager".
- ensemble_learning:
    - Drop support for HistGB models in the factory classes.
    - `InferenceHandler` and `model_report()` moved to a new module: "ensemble_inference"

### Removed

- data_exploration: `check_value_distributions()` deleted, not useful enough to justify its extra dependencies.
- PSO_optimization: drop support for HistGB models.
- ML_tutorial: module deleted in favor of a direct usage examples shown in jupyter notebooks.

## [3.12.6] 2025-07-15

### Added

- GUI_tools: `GUIFactory` can now attempt to center layouts using "sg.Push()" elements.

## [3.12.5] 2025-07-15

### Fixed

- GUI_tools: `GUIFactory` will properly generate the desired number of columns per layout when using 'grid'.

## [3.12.4] 2025-07-15

### Fixed

- GUI_tools: `ConfigManager` incorrectly parsing color values as comments.

## [3.12.3] 2025-07-15

### Fixed

- GUI_tools: 
    - `ConfigManager` and `GUIFactory` will correctly exchange configuration details.
    - `GUIFactory.generate_continuous_layout()` will not cast range values to integers, it will use the same type as received.

## [3.12.2] 2025-07-15

### Fixed

- GUI_tools: `FeatureMaster` and `GUIHandler` will properly add and process the "other" option for one-hot-encoding.

## [3.12.1] 2025-07-15

### Added

- utilities: `sanitize_filename()` added edge case check for empty string outputs.
- utilities: `make_fullpath()` can now enforce a "directory" or "file".

### Fixed

- Standardize print outputs throughout the package.

## [3.12.0] 2025-07-14

### Added

- GUI_tools:
    - New method `generate_multiselect_layout()` for the class `GUIFactory`, generates a layout for features using Listbox elements for multiple selections.
    - `FeatureMaster` can properly handle "multi binary features"
    - `GUIHandler` can properly handle "multi binary features"

## [3.11.0] 2025-07-14

### Added

- GUI_tools: `FeatureMaster`, `GUIHandler` to fully handle GUI-model communication.

### Fixed

- ensemble_learning: `InferenceHandler` uses constant keys for classification outputs.

### Deleted

- GUI_tools: `update_target_fields()` and `BaseFeatureHandler` in favor of the new fully automated OOP approach

## [3.10.2] 2025-07-12

### Fixed

- GUI_tools: `update_target_fields()` includes a key mapping parameter to handle customized target names in the GUI.

## [3.10.1] 2025-07-12

### Fixed

- GUI_tools: `BaseFeatureHandler` 2 new methods required in order to work properly with personalized GUI names, core logic modified.

## [3.10.0] 2025-07-12

### Added

- ensemble_learning: `model_report()` Deserializes a model and generates a summary report.
- New Module: "keys" used to keep track of constant keys. Moved existing keys to module. Updated scripts to use the new location.

### Removed

- Deprecated module "_particle_swarm_optimization".

## [3.9.1] 2025-07-11

### Fixed

- GUI_tools: `GUIFactory.generate_continuous_layout()` fix None value handling, raise ValueError if not used properly.

## [3.9.0] 2025-07-11

### Added

- ensemble_learning: `InferenceHandler` Handles loading ensemble models and performing inference for either regression or classification tasks.
- GUI_tools: `BaseFeatureHandler` An abstract base class that defines the template for preparing a model input feature vector to perform inference, from GUI inputs.
- New Module: "path_manager" with the class `PathManager` Manages and stores a project's file paths, acting as a centralized path database. Supports dictionary-like syntax.

### Changed

- GUI_tools: `prepare_feature_vector()` deleted in favor of the new class `BaseFeatureHandler`.
- utilities: `PathManager` moved to its own module.

## [3.8.0] 2025-07-11

### Fixed

- GUI_tools: Fix parameter names and docstrings to better explain how each class and function works.

### Changed

- GUI_tools: `PathManager` moved to "utilities".
- utilities: `PathManager` Manages and stores a project's file paths, acting as a centralized path database. Supports dictionary-like syntax.

## [3.7.0] 2025-07-10

### Fixed

- data_exploration: `drop_constant_columns()` verbose will correctly work even if no columns were processed.
- PSO_optimization: `plot_optimal_feature_distributions()` revamped due to many problems found in the previous implementation. 
- Quality of life enhancements when printing messages.

### Changed

- GUI_tools: `update_target_fields()` now expects the complete target key string, to avoid issues when using custom keys.

## [3.6.0] 2025-07-09

### Changed

- data_exploration: `drop_zero_only_columns()` changed to `drop_constant_columns()` a more useful version useful for removing constant features that have no predictive value.

## [3.5.1] 2025-07-09

### Fixed

- ETL_engineering: Fixed a bug in `KeywordDummifier` trying to use DataFrame constructor with a polars expression.
- data_exploration: Fixed a bug in `drop_zero_only_columns()` that prevented it to handle NaN values.

## [3.5.0] 2025-07-09

### Changed

- ETL_engineering: 
    - `ColumnCleaner` will now be a configuration object that defines cleaning rules for a single Polars DataFrame column.
    - `DataFrameCleaner` will now orchestrate cleaning multiple columns in a Polars DataFrame by using `ColumnCleaner` objects.

## [3.4.0] - 2025-07-08

### Changed

- utilities: `serialize_object()` now returns None.

### Added

- utilities: `train_dataset_orchestrator()` orchestrates the creation of single-target datasets from multiple directories each with a variable number of CSV datasets.

## [3.3.0] - 2025-07-07

### Added

- data_exploration: `drop_zero_only_columns()` removes columns from a pandas DataFrame that contain only zeros and null/NaN values.
- ETL_engineering: `MultiBinaryDummifier` one-to-many transformer that creates multiple binary columns from a single text column based on a list of keywords.

### Fixed

- ETL_engineering: `KeywordDummifier` rollback behavior, dropping columns will cause issues with the DataProcessor.

## [3.2.1] - 2025-07-07

### Added

- ~~ETL_engineering: `KeywordDummifier` can drop empty columns before returning the dataframe.~~

## [3.2.0] - 2025-07-07

### Added

- ETL_engineering: `BinaryTransformer` maps string values to a binary 1 or 0 based on keyword matching.

### Changed

- ETL_engineering: 
    - `KeywordDummifier` support for case insensitive regex.
    - `RegexMapper` support for case insensitive regex.

## [3.1.0] - 2025-07-07

### Changed

- ETL_engineering: `ColumnCleaner` now supports sub-string replacements with backreferences, as well as default case insensitivity.

## [3.0.0] - 2025-07-06

### Changed

- "trainer" revamped into the following modules using PyTorch:
    - ML_trainer, Uses the main class `MyTrainer` to train PyTorch models. It imports ML_callbacks and ML_evaluation helpers.
    - ML_callbacks, Includes callbacks to use during model training.
    - ML_evaluation, Helper functions to visualize training and evaluation metrics.
    - ML_tutorial, produces a notebook script with a tutorial on how to use these modules.
    - RNN_forecast, `rnn_forecast()` runs a sequential forecast for a trained RNN-based model.

- "datasetmaster" and "vision_helpers" merged and revamped into the new module "datasetmaster" with the following classes:
    - `DatasetMaker`Creates processed PyTorch datasets from a Pandas DataFrame using a fluent, step-by-step interface.
    - `VisionDatasetMaker` Creates processed PyTorch datasets for computer vision tasks from an image folder directory.
    - `SequenceMaker` Creates windowed PyTorch datasets from time-series data.
    - `ResizeAspectFill` Custom transformation to make an image square.

- Update most scripts to work with the package logger when printing messages, warnings, and errors.

## [2.4.0] - 2025-07-03

### Added

- Optional dependency: `FreeSimpleGUI`
- New Module: "GUI_tools":
    - `PathManager` Manages paths for a Python application, supporting both development mode and bundled mode via Briefcase.
    - `ConfigManager` Loads a .ini file and provides access to its configuration values as object attributes.
    - `GUIFactory` Builds styled FreeSimpleGUI elements and layouts using a "building block" approach, driven by a ConfigManager instance.
    - `catch_exceptions()` A decorator that wraps a function in a try-except block. If an exception occurs, it's caught and displayed in a popup window.
    - `prepare_feature_vector()` Validates and converts GUI values into a numpy array for ML inference.
    - `update_target_fields()` Updates the GUI's target fields with inference results.

## [2.3.0] - 2025-07-02

### Added

- ETL_engineering: 
    - `RegexMapper` A transformer that maps string categories to numerical values based on a dictionary of regular expression patterns.
    - `RatioCalculator` A transformer that parses a string ratio and computes the result of the division.
    - `ColumnCleaner` Cleans and standardizes a single pandas Series based on a dictionary of regex-to-value replacement rules.
    - `DataFrameCleaner` Orchestrates the cleaning of multiple columns in a pandas DataFrame using a nested dictionary of rules and `ColumnCleaner` objects.

- PSO_optimization: `plot_optimal_feature_distributions()` Analyzes optimization results and plots the distribution of optimal values for each feature.

### Changed

- PSO_optimization: `run_pso()` Refactor, add logger, add dynamic inertia weight for faster convergence.

## [2.2.1] - 2025-06-30

### Added

- data_exploration: `standardize_percentages()` Standardizes numeric columns containing mixed-format percentages.
- ETL_engineering: `DataProcessor` now has a comprehensive `__str__`, call it through its method `.inspect()`.

### Fixed

- ETL_engineering: `CategoryMapper` fixed call method.

## [2.2.0] - 2025-06-30

### Fixed

- utilities: docstrings not referencing the new `pathlib.Path` objects handled.

### Added

- New module: "ETL_engineering": Extract, Transform, Load data using Polars backend.
    - `TransformationRecipe` A builder class for creating a data transformation recipe.
    - `DataProcessor` Transforms a Polars DataFrame based on a provided `TransformationRecipe` object.
    - `KeywordDummifier` A configurable transformer that creates one-hot encoded columns based on keyword matching in a Polars Series.
    - `NumberExtractor` A configurable transformer that extracts a single number from a Polars string series using a regular expression.
    - `MultiNumberExtractor` Extracts multiple numbers from a single Polars string column into several new columns.
    - `CategoryMapper` A transformer that maps string categories to specified numerical values using a dictionary.
    - `ValueBinner` A transformer that discretizes a continuous numerical Polars column into a finite number of bins.
    - `DateFeatureExtractor` A one-to-many transformer that extracts multiple numerical features from a Polars date or datetime column.

### Changed

- utilities: 
    - `load_dataframe()` can now load either Pandas or Polars dataframes.
    - `save_dataframe()` can now save either Pandas or Polars dataframes.

## [2.1.0] - 2025-06-26

### Added

- data_exploration: Full compatibility with `pathlib.Path` objects.
- ensemble_learning: Full compatibility with `pathlib.Path` objects.
- logger: Full compatibility with `pathlib.Path` objects.
- MICE_imputation: Full compatibility with `pathlib.Path` objects.
- PSO_optimization: Full compatibility with `pathlib.Path` objects.
- VIF_factor: Full compatibility with `pathlib.Path` objects.
- utilities: 
    - Full compatibility with `pathlib.Path` objects.
    - `make_fullpath()` resolves a string or Path into an absolute Path.
- handle_excel:
    - Full compatibility with `pathlib.Path` objects.
    - `find_excel_files()` returns a list of Excel file Paths in the specified directory.

### Changed

- data_exploration: `drop_rows_with_missing_data()` modified to inspect target columns and feature columns.

## [2.0.0] - 2025-06-25

### Changed

- Renamed module: "particle_swarm_optimization" to "_particle_swarm_optimization", deprecated.
- Moved `Pillow` from optional to base dependencies.
- Required Python version 3.10+.
- Updated README.
- Updated third party licenses.

### Added

- Package dependency: `tqdm>=4.0`
- utilities: `threshold_binary_values_batch` threshold the last binary columns of a 2D NumPy array to binary {0,1} using 0.5 cutoff.
- New module: "PSO_optimization"
- PSO_optimization: 
    - Calculate pso algorithm using PyTorch tensors in the backend.
    - New `ObjectiveFunction` class that suits the new backend.

## [1.4.8] - 2025-06-23

### Changed

- Clean and refactor imports from scripts.

## [1.4.7] - 2025-06-22

### Fixed

- PSO: Using deep copies of boundary values in `run_pso()` to avoid in-place modifications when executing the algorithm in a batch.

## [1.4.6] - 2025-06-22 

### Added

- data_exploration: `match_and_filter_columns_by_regex()` returns a tuple of (filtered DataFrame, matched column names) based on a regex pattern.
- utilities: `list_files_by_extension()` lists all files with the specified extension in a given directory and returns a mapping: filenames (without extensions) to their absolute paths.
- PSO: `multiple_objective_functions_from_dir()` loads multiple objective functions from serialized models in the given directory.

### Fixed

- data_exploration: `plot_correlation_heatmap()` will sanitize the title name only before saving the file.

## [1.4.5] - 2025-06-21

### Added

- utilities: `serialize_object()` and `deserialize_object()` to serialize objects using joblib.

### Changed

- utilities: `threshold_binary_values()` now returns the same data type as the input type.
- ensemble_learning: make use of `serialize_object()` from utilities.
- PSO: make use of `deserialize_object()` from utilities.
- MICE: `apply_mice()` correctly thresholds binary columns after imputation.
- data_exploration: 
    - `distribute_datasets_by_target()`, enhanced functionality and moved to "utilities".
    - `split_features_targets()` return order swapped to (df_features, df_targets).

## [1.4.4] - 2025-06-20

### Added

- data_exploration: `distribute_datasets_by_target()` now has a verbose boolean parameter.
- VIF: `compute_vif()` now has a verbose boolean parameter.

### Fixed

- data_exploration: `drop_columns_with_missing_data()` correctly displays the state of columns with nulls after the drop.

### Changed

- MICE: `apply_mice()` will name imputed datasets with the "_MICE" suffix.
- VIF: `compute_vif_multi()` will name imputed datasets with the "_VIF" suffix.
- ensemble_learning: LightGBM now uses 'gbdt' boosting.
- PSO: `run_pso()` set 1500 iterations as default.

## [1.4.3] - 2025-06-19

### Changed

- data_exploration: `drop_columns_with_missing_data()` has an option to display the state of columns with nulls after the drop.
- utilities: `merge_dataframes()` now accepts a "verbose" boolean.
- MICE: 
    - `run_mice_pipeline()` requires a list of target column names. Targets must be skipped from the imputation process. 
    - `save_imputed_datasets()` requires a DataFrame or Series with the target column(s) to merge before saving.
- ensemble_learning: 
    - `get_models()` replaced by classes `ClassificationTreeModels` and `RegressionTreeModels`.
    - Integrate new classes into the pipeline.
    - `dataset_yielder()` enhanced functionality.

### Added

- data_exploration: an iterator `distribute_datasets_by_target()` that yields a dataframe per target column, dropping rows with missing targets.

## [1.4.2] - 2025-06-19

### Changed

- ensemble_learning: Remove scalers, unnecessary for tree-based methods.
- PSO: 
    - Remove scalers.
    - `ObjectiveFunction`: Add noise only to continuous features.

### Fixed

- PSO: 
    - `run_pso()` correctly flips the sign of the target in the last iteration if "maximization" was used.
    - `run_pso()` correctly saves binary values.

### Added

- utilities: `threshold_binary_values()` accepts a 1D sequence and returns a numpy 1D array.

## [1.4.1] - 2025-06-19

### Changed

- handle_excel: sanitize filenames before saving files.
- data_exploration: `merge_dataframes()` moved to "utilities".
- VIF_factor: 
    - `drop_vif_based()` now returns the names of the dropped columns.
    - `compute_vif_multi()` will not save CSV files if there was no dropped columns.

### Fixed

- ensemble_learning: use sanitized filenames before attempting to save files.
- PSO: 
    - sanitize filenames before saving.
    - fix binary-continuous handling inside the ObjectiveFunction class.
    - Refine `run_pso()` logic.
    - Under testing and **unusable** at the moment.

### Added

- PSO: `run_pso()` can now automatically add lower and upper boundaries for binary features. 
- `info()` for all scripts.

### Deleted

- trainer: deprecated method.

## [1.4.0] - 2025-06-17

### Added

- VIF_factor:
    - `compute_vif()` revamped. Additionally, it now accepts an optional filename when saving a plot, and a maximum number of features to plot.
    - `compute_vif()` will correctly handle perfect multicollinearity and suppress warnings.
    - `compute_vif_multi()` function to automate the process.
- Dependency: `ipywidgets`

### Changed

- MICE_imputation: 
    - keep original feature names for metric plots, sanitize before saving them.
    - Update usage of `list_csv_paths()` with the new return type.
- utilities: 
    - `list_csv_paths()` now returns a dictionary {name, path}. 
    - `save_dataframe()` now warns about and skips empty dataframes.
- data_exploration: 
    - VIF related functions moved to "VIF_factor".
    - `save_dataframe()` moved to "utilities".
- ensemble_learning:
    - `run_pipeline()` renamed to `run_ensemble_pipeline()`.
    - Use a unique "base_fontsize" for plotting functions.
    - `get_shap_values()` outputs bar and dot plots.

### Fixed

- Bugs in the ensemble_learning pipeline.
- Bugs in the MICE_imputation pipeline.

## [1.3.2] - 2025-06-16

### Changed

- MICE Imputation
    - Pin dependency `miceforest>=6.0.0,<7.0.0`.
    - Pin dependency version `lightgbm<=4.5.0`.
    - Pin dependency `plotnine>=0.12,<0.13`.

### Fixed

- MICE Imputation script bugs.

### Added

- Notebook dependencies:
    - "ipykernel"
    - "notebook"
    - "jupyterlab"

## [1.3.1] - 2025-06-16

### Fixed

- Correctly list "imbalanced-learn" as a dependency instead of "imblearn".

## [1.3.0] - 2025-06-16

### Changed

- Revamped base and optional dependencies, only pytorch-related are optional. 
- Set requirement `numpy<2.0` for broad compatibility (including miceforest v6).
- Update README with conda-forge installation.

## [1.2.1] - 2025-06-16

### Deleted

- 'load.dataframe()' from 'data_exploration.py'.

### Changed

- 'yield_dataframes()' from 'ensemble_learning.py'. Uses the 'utilities.yield_dataframes_from_dir()' instead.

## [1.2.0] - 2025-06-15

### Added

- \[full\] option to download all dependencies on installation.

### Fixed

- Bugs in local import paths.

### Changed

- README file to clearly display installation and usage.

## [1.1.6] - 2025-06-13

### Added

- MIT "LICENSE" file.

### Changed

- Update reference to license to adhere to the new format of SPDX license expression.

## [1.1.5] - 2025-06-12

### Added

- Default dependencies for the project: numpy, pandas, matplotlib, scikit-learn.
- url-links in project

### Changed

- README.md example usage.

## [1.1.1] - 2025-06-12

### Fixed

- Incorrect metadata in "pyproject.toml".

## [1.1.0] - 2025-06-12

### Added

- Initial public release.
