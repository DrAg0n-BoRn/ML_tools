import pandas as pd
import torch
import numpy
import evotorch
from evotorch.algorithms import SNES, CEM, GeneticAlgorithm
from evotorch.logging import PandasLogger
from evotorch.operators import SimulatedBinaryCrossOver, GaussianMutation
from typing import Literal, Union, Optional, Any
from collections.abc import Callable
from pathlib import Path
from tqdm.auto import trange
from contextlib import nullcontext
from functools import partial

from ..SQL import DragonSQL
from ..configuration._config_optimization import _validate_optimization_run
from ..utilities import save_dataframe_filename
from ..inference import DragonInferenceHandler
from ..optimization_tools._optimization_bounds import _OptimizationFeatures
from ..schema import FeatureSchema

from ..math_utilities import discretize_categorical_values
from ..path_manager import make_fullpath, sanitize_filename
from .._core import get_logger
from ..keys._keys import PyTorchInferenceKeys

from ._csv_output import _append_results
from ._inputs import _model_inputs


_LOGGER = get_logger("Optimization")


__all__ = [
    "FitnessEvaluator",
    "create_pytorch_problem",
    "run_optimization",
    "_save_result",
    "_handle_pandas_log",
    "_run_single_optimization_rep"
]


def _resolve_schema(schema: Optional[FeatureSchema], inference_handler: Optional[DragonInferenceHandler],
                    manual_columns: bool) -> Optional[FeatureSchema]:
    """Keep explicit manual columns unless a saved schema requires dense input positions."""
    if schema is not None:
        return schema

    saved = getattr(inference_handler, "schema", None)
    if isinstance(saved, FeatureSchema) and (saved.embedding_features is not None or not manual_columns):
        return saved
    return None


class FitnessEvaluator:
    """
    A callable class that wraps the PyTorch model inference handler and performs
    on-the-fly discretization for the EvoTorch fitness function.

    This class is automatically instantiated by DragonOptimizer and passed to
    create_pytorch_problem, encapsulating the evaluation logic.
    """
    def __init__(self,
                 inference_handler: DragonInferenceHandler,
                 categorical_index_map: Optional[dict[int, int]] = None,
                 target_index: Optional[int] = None,
                 discretize_start_at_zero: bool = True,
                 schema: Optional[FeatureSchema] = None):
        """
        Initializes the fitness evaluator.

        Args:
            inference_handler (DragonInferenceHandler): 
                An initialized inference handler containing the model.
            categorical_index_map (Dict[int, int] | None): 
                Maps search column indices to category counts. A supplied
                schema or a saved schema with embeddings determines these positions.
            discretize_start_at_zero (bool): 
                True if discrete encoding starts at 0.
            target_index (int | None):
                If provided, the fitness will be the value at this index of the model output (multi-target).
                If None, the output is flattened (single target).
            schema (FeatureSchema | None): The complete model input schema. Defaults
                to the handler's saved schema. Dense coordinates are excluded from
                candidates and restored as zeros before prediction.
        """
        self.inference_handler = inference_handler
        schema = _resolve_schema(schema, inference_handler, categorical_index_map is not None)
        self._features = _OptimizationFeatures(schema) if schema is not None else None
        self.categorical_index_map = self._features.categorical_index_map if self._features else categorical_index_map
        self.discretize_start_at_zero = discretize_start_at_zero
        self.target_index = target_index
        
        # Expose the device
        self.device = self.inference_handler.device

    def __call__(self, solution_tensor: torch.Tensor) -> torch.Tensor:
        """
        This is the fitness function EvoTorch will call.

        It receives a batch of continuous solutions, discretizes the
        categorical ones, and returns the model's predictions.
        """
        processed_tensor = _model_inputs(solution_tensor, self._features, self.categorical_index_map,
                                         self.discretize_start_at_zero)

        # Use the processed_tensor for prediction
        predictions = self.inference_handler.predict_batch(processed_tensor)[PyTorchInferenceKeys.PREDICTIONS]
        
        # If a specific target index is requested (Multi-target model optimizing single objective)
        if self.target_index is not None:
            # Return only the specific column, flattened to 1D array of fitness scores
            return predictions[:, self.target_index]
            
        return predictions.flatten()


def create_pytorch_problem(
    evaluator: FitnessEvaluator,
    bounds: tuple[list[float], list[float]],
    task: Literal["min", "max"],
    algorithm: Literal["SNES", "CEM", "Genetic"] = "Genetic",
    population_size: int = 200,
    **searcher_kwargs
) -> tuple[evotorch.Problem, Callable[[], Any]]:
    """
    Creates and configures an EvoTorch Problem and a Searcher factory class for a PyTorch model.
    
    SNES and CEM do not accept bounds, the given bounds will be used as an initial starting point.
    
    The Genetic Algorithm works directly with the bounds, and operators such as SimulatedBinaryCrossOver and GaussianMutation.
    
    Args:
        evaluator (FitnessEvaluator): A callable class that wraps the model inference and handles on-the-fly discretization.
        bounds (tuple[list[float], list[float]]): A tuple containing the lower and upper bounds for the solution features.
            Use the `optimization_tools.create_optimization_bounds()` helper to easily generate this and ensure unbiased categorical bounds.
        task (str): The optimization goal, either "minimize" or "maximize".
        algorithm (str): The search algorithm to use.
        population_size (int): Used for CEM and GeneticAlgorithm.
        **searcher_kwargs: Additional keyword arguments to pass to the
            selected search algorithm's constructor (e.g., stdev_init=0.5 for CMAES).

    Returns:
        Tuple:
        A tuple containing the configured Problem and Searcher.
    """
    # Create copies to avoid modifying the original lists passed in the `bounds` tuple
    lower_bounds = list(bounds[0])
    upper_bounds = list(bounds[1])
    
    solution_length = len(lower_bounds)
    device = evaluator.device

    # Create the Problem instance.
    if algorithm == "CEM" or algorithm == "SNES":
        problem = evotorch.Problem(
            objective_sense=task,
            objective_func=evaluator,
            solution_length=solution_length,
            initial_bounds=(lower_bounds, upper_bounds),
            device=device,
            vectorized=True #Use batches
        )
        
        # If stdev_init is not provided, calculate it based on the bounds (used for SNES and CEM)
        if 'stdev_init' not in searcher_kwargs:
            # Calculate stdev for each parameter as 25% of its search range
            stdevs = [abs(up - low) * 0.25 for low, up in zip(lower_bounds, upper_bounds)]
            searcher_kwargs['stdev_init'] = torch.tensor(stdevs, dtype=torch.float32, requires_grad=False)
        
        if algorithm == "SNES":
            SearcherClass = SNES
        elif algorithm == "CEM":
            SearcherClass = CEM
            # Set a defaults for CEM if not provided
            if 'popsize' not in searcher_kwargs:
                searcher_kwargs['popsize'] = population_size
            if 'parenthood_ratio' not in searcher_kwargs:
                searcher_kwargs['parenthood_ratio'] = 0.2   #float 0.0 - 1.0
        
    elif algorithm == "Genetic":
        problem = evotorch.Problem(
            objective_sense=task,
            objective_func=evaluator,
            solution_length=solution_length,
            bounds=(lower_bounds, upper_bounds),
            device=device,
            vectorized=True #Use batches
        )

        operators = [
            SimulatedBinaryCrossOver(problem,
                                    tournament_size=3,
                                    eta=0.6),
            GaussianMutation(problem,
                            stdev=0.4)
        ]
        
        searcher_kwargs["operators"] = operators
        if 'popsize' not in searcher_kwargs:
            searcher_kwargs['popsize'] = population_size
        
        SearcherClass = GeneticAlgorithm
        
    else:
        _LOGGER.error(f"Unknown algorithm '{algorithm}'.")
        raise ValueError()
    
    # Create a factory function with all arguments pre-filled
    searcher_factory = partial(SearcherClass, problem, **searcher_kwargs)

    return problem, searcher_factory


def run_optimization(
    problem: evotorch.Problem,
    searcher_factory: Callable[[],Any],
    num_generations: int,
    target_name: str,
    save_dir: Union[str, Path],
    save_format: Literal['csv', 'sqlite', 'both'],
    feature_names: Optional[list[str]] = None,
    repetitions: int = 1,
    verbose: bool = True,
    categorical_map: Optional[dict[int, int]] = None,
    categorical_mappings: Optional[dict[str, dict[str, int]]] = None,
    discretize_start_at_zero: bool = True,
    all_target_names: Optional[list[str]] = None,
    inference_handler: Optional[DragonInferenceHandler] = None,
    schema: Optional[FeatureSchema] = None
) -> tuple[Optional[dict], Optional[pd.DataFrame], Path]:
    """
    Run independent searches and save each best solution in the requested format.

    'csv' appends to the target CSV, 'sqlite' inserts into the target table in
    Optimization.db, and 'both' writes both destinations. SQLite changes are
    committed after each repetition. For CSV output, the first append validates
    the entire existing file and later appends validate only the header.

    When verbose=True, the first repetition's evolution log is also saved as
    a separate CSV under EvolutionLogs, regardless of the result format.

    Pass the full schema used by FitnessEvaluator, or supply an inference
    handler with its saved schema. An explicit schema or a saved schema with
    embeddings determines search feature names and categorical positions.
    Otherwise, explicit manual names and mappings take precedence. Dense
    coordinates are omitted from results and filled with zeros for the final
    prediction of all targets.

    Returns:
        tuple: The best solution dictionary for one repetition or None for multiple
            repetitions, the first evolution log DataFrame or None, and the results
            path. The path points to Optimization.db for 'sqlite' and to the target
            CSV for 'csv' and 'both'.

    Raises:
        ValueError: If save_format is invalid, repetitions is not a positive
            integer, or the existing results CSV fails validation.
    """
    _validate_optimization_run(save_format, repetitions)

    save_path = make_fullpath(save_dir, make=True, enforce="directory")
    csv_name = sanitize_filename(target_name)
    if not csv_name.endswith(".csv"):
        csv_name += ".csv"
    csv_path = save_path / csv_name
    db_path = save_path / "Optimization.db"
    result_path = db_path if save_format == "sqlite" else csv_path

    manual_columns = feature_names is not None or categorical_map is not None or categorical_mappings is not None
    schema = _resolve_schema(schema, inference_handler, manual_columns)
    features = None
    if schema is not None:
        features = _OptimizationFeatures(schema)
        feature_names = features.names
        categorical_map = features.categorical_index_map
        categorical_mappings = schema.categorical_mappings
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(problem.solution_length)] # type: ignore
    if len(feature_names) != problem.solution_length:
        message = "Feature names must match the number of optimization variables. Supply the full schema to omit dense embeddings."
        _LOGGER.error(message)
        raise ValueError(message)
    if all_target_names is None:
        all_target_names = [target_name]

    best_result = None
    first_run_logger = None
    db_context = DragonSQL(db_path) if save_format in ("sqlite", "both") else nullcontext()
    with db_context as db_manager:
        if db_manager is not None:
            categorical_cols = categorical_mappings or {}
            table_schema = {
                name: "TEXT" if name in categorical_cols else "INTEGER" if i in (categorical_map or {}) else "REAL"
                for i, name in enumerate(feature_names)
            }
            table_schema.update({name: "REAL" for name in all_target_names})
            db_manager.create_table(target_name, table_schema)

        if repetitions == 1:
            _LOGGER.info(f"🤖 Starting optimization for {num_generations} generations...")
            runs = range(1)
        else:
            _LOGGER.info(f"🏁 Starting optimal solution space analysis with {repetitions} repetitions...")
            runs = trange(repetitions, desc="Repetitions")

        for i in runs:
            result_dict, pandas_logger = _run_single_optimization_rep(
                searcher_factory=searcher_factory,
                num_generations=num_generations,
                feature_names=feature_names,
                target_name=target_name,
                categorical_map=categorical_map,
                discretize_start_at_zero=discretize_start_at_zero,
                attach_logger=verbose and i == 0,
                all_target_names=all_target_names,
                inference_handler=inference_handler,
                features=features
            )
            if i == 0:
                first_run_logger = pandas_logger
            if repetitions == 1:
                best_result = result_dict

            _save_result(
                result_dict=result_dict,
                save_format=save_format,
                csv_path=csv_path,
                db_manager=db_manager,
                db_table_name=target_name,
                categorical_mappings=categorical_mappings,
                validate_header_only=i > 0
            )
            if db_manager is not None:
                db_manager.commit()

    log_df = None
    if first_run_logger is not None:
        log_df = _handle_pandas_log(first_run_logger, save_path=save_path, target_name=target_name)

    _LOGGER.info(f"Optimization complete. Results saved to '{save_path}' with save_format='{save_format}'.")
    return best_result, log_df, result_path


def _handle_pandas_log(logger: PandasLogger, save_path: Path, target_name: str) -> pd.DataFrame:
    log_dataframe = logger.to_dataframe()
    save_dataframe_filename(df=log_dataframe, save_dir=save_path / "EvolutionLogs", filename=target_name, verbose=2)
    return log_dataframe


def _run_single_optimization_rep(
    searcher_factory: Callable[[],Any],
    num_generations: int,
    feature_names: list[str],
    target_name: str,
    categorical_map: Optional[dict[int, int]],
    discretize_start_at_zero: bool,
    attach_logger: bool,
    all_target_names: list[str],
    inference_handler: Optional[DragonInferenceHandler],
    features: Optional[_OptimizationFeatures] = None
) -> tuple[dict, Optional[PandasLogger]]:
    """
    Internal helper to run one full optimization repetition.
    
    Handles searcher creation, logging, running, and result post-processing.
    """
    # CRITICAL: Create a fresh searcher for each run using the factory
    searcher = searcher_factory()
    
    # Attach logger if requested
    pandas_logger = PandasLogger(searcher) if attach_logger else None
    
    # Run the optimization
    searcher.run(num_generations)
    
    # Get the best result
    best_solution_container = searcher.status["pop_best"]
    best_solution_tensor = best_solution_container.values
 
    best_solution_np = best_solution_tensor.cpu().numpy()
    
    # Discretize categorical/binary features
    if categorical_map:
        best_solution_thresholded = discretize_categorical_values(
            input_array=best_solution_np,
            categorical_info=categorical_map,
            start_at_zero=discretize_start_at_zero
        )
    else:
        best_solution_thresholded = best_solution_np
    
    # Format features, casting types appropriately
    result_dict = {}
    for i, (name, value) in enumerate(zip(feature_names, best_solution_thresholded)):
        if categorical_map and i in categorical_map:
            result_dict[name] = int(value)
        else:
            result_dict[name] = float(value)

    # Run a final prediction to get values for ALL targets
    if inference_handler:
        prediction_input = best_solution_thresholded
        if features is not None and features.dense_names:
            prediction_input = _model_inputs(best_solution_tensor, features, categorical_map,
                                             discretize_start_at_zero).cpu().numpy()
        final_preds_dict = inference_handler.predict_numpy(prediction_input)
        
        # For Multi-target Regression, 'PREDICTIONS' is an array [val1, val2, val3] or a scalar
        raw_preds = final_preds_dict.get(PyTorchInferenceKeys.PREDICTIONS)
        
        # Normalize to a flat list to handle both scalars and arrays safely
        if isinstance(raw_preds, (numpy.ndarray, list, torch.Tensor)):
             raw_preds_flat = numpy.array(raw_preds).flatten().tolist()
        else:
             # It is a scalar (native float or numpy scalar)
             raw_preds_flat = [float(raw_preds)] # type: ignore
        
        # Map values to names
        if len(all_target_names) > 1:
            # Multi-target: map index 0->Target A, index 1->Target B
            for t_name, val in zip(all_target_names, raw_preds_flat): 
                result_dict[t_name] = float(val)
        else:
            # Single target (or Multi-target model used for single objective)
            # Use the first element of the prediction
            result_dict[all_target_names[0]] = float(raw_preds_flat[0])
    else:
        # Fallback: use the fitness score tracked by EvoTorch (single target)
        result_dict[target_name] = best_solution_container.evals.item()
    
    return result_dict, pandas_logger


def _save_result(
        result_dict: dict,
        save_format: Literal['csv', 'sqlite', 'both'],
        csv_path: Path,
        db_manager: Optional[DragonSQL] = None,
        db_table_name: Optional[str] = None,
        categorical_mappings: Optional[dict[str, dict[str, int]]] = None,
        validate_header_only: bool = False
    ):
    """
    Private helper to handle saving a single result to CSV, SQLite, or both.
    
    If `categorical_mappings` is provided, it will reverse-map integer values
    to their string representations before saving.
    Set validate_header_only=True only after the first successful CSV write
    in this run. This flag has no effect on SQLite output.
    """
    # --- Reverse Mapping Logic ---
    # Create a copy to hold the values to be saved
    save_dict = result_dict.copy()
    
    if categorical_mappings:
        for feature_name, mapping in categorical_mappings.items():
            if feature_name in save_dict:
                # Create a reverse map {0: 'Category_A', 1: 'Category_B'}
                reverse_map = {idx: name for name, idx in mapping.items()}
                
                # Get the integer value from the results (e.g., 0)
                int_value = save_dict[feature_name]
                
                # Find the corresponding string (e.g., 'Category_A')
                # Use .get() for safety, defaulting to the original value if not found
                string_value = reverse_map.get(int_value, int_value)
                
                # Update the dictionary that will be saved
                save_dict[feature_name] = string_value
    
    # Keep the insert pending until any requested CSV append also succeeds.
    if save_format in ('sqlite', 'both'):
        if db_manager is None or not db_table_name:
            message = "SQLite output requires an open database and a table name."
            _LOGGER.error(message)
            raise ValueError(message)
        db_manager.insert_row(db_table_name, save_dict)

    if save_format in ['csv', 'both']:
        df_row = pd.DataFrame([save_dict])
        _append_results(df_row, csv_path, validate_header_only=validate_header_only)
