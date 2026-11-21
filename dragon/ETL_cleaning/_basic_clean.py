import polars as pl
from pathlib import Path
from typing import NoReturn, Union

from ..data_exploration import show_null_columns
from ..data_exploration._cleaning import _validate_completeness_threshold
from ..utilities import save_dataframe_filename, load_dataframe

from ..path_manager import make_fullpath
from .._core import get_logger

from ._dragon_cleaner import DragonColumnCleaner, DragonDataFrameCleaner

_LOGGER = get_logger("ETL Basic Cleaner")


__all__ = [
    "basic_clean",
    "basic_clean_drop",
    "drop_macro_polars",
]


########## Basic cleaners #############
def _cleaner_core(df_in: pl.DataFrame, all_lowercase: bool) -> pl.DataFrame:
    # Cleaning rules
    cleaning_rules = {
        # 1. Comprehensive Punctuation & Symbol Normalization
        # Tabs, newlines and zero-width spaces separating words.
        r'[\s\u200B]+': ' ',
        r'[\p{Cc}\p{Bidi_Control}\u00AD\u2060\uFEFF]+': '',
        
        # Full-width to half-width
        # Numbers
        '０': '0', '１': '1', '２': '2', '３': '3', '４': '4',
        '５': '5', '６': '6', '７': '7', '８': '8', '９': '9',
        # Superscripts & Subscripts
        '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5',
        '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁰': '0',
        '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5',
        '₆': '6', '₇': '7', '₈': '8', '₉': '9', '₀': '0',
        '⁺': '', '⁻': '', '₊': '', '₋': '',
        # Unicode Roman numeral characters, preserving their spelling and case
        'Ⅰ': 'I', 'Ⅱ': 'II', 'Ⅲ': 'III', 'Ⅳ': 'IV', 'Ⅴ': 'V', 'Ⅵ': 'VI',
        'Ⅶ': 'VII', 'Ⅷ': 'VIII', 'Ⅸ': 'IX', 'Ⅹ': 'X', 'Ⅺ': 'XI', 'Ⅻ': 'XII',
        'Ⅼ': 'L', 'Ⅽ': 'C', 'Ⅾ': 'D', 'Ⅿ': 'M',
        'ⅰ': 'i', 'ⅱ': 'ii', 'ⅲ': 'iii', 'ⅳ': 'iv', 'ⅴ': 'v', 'ⅵ': 'vi',
        'ⅶ': 'vii', 'ⅷ': 'viii', 'ⅸ': 'ix', 'ⅹ': 'x', 'ⅺ': 'xi', 'ⅻ': 'xii',
        'ⅼ': 'l', 'ⅽ': 'c', 'ⅾ': 'd', 'ⅿ': 'm',
        # Circled decimal digits and numbers
        '⓪': '0', '①': '1', '②': '2', '③': '3', '④': '4', '⑤': '5',
        '⑥': '6', '⑦': '7', '⑧': '8', '⑨': '9', '⑩': '10', '⑪': '11',
        '⑫': '12', '⑬': '13', '⑭': '14', '⑮': '15', '⑯': '16', '⑰': '17',
        '⑱': '18', '⑲': '19', '⑳': '20',
        '㉑': '21', '㉒': '22', '㉓': '23', '㉔': '24', '㉕': '25',
        '㉖': '26', '㉗': '27', '㉘': '28', '㉙': '29', '㉚': '30',
        '㉛': '31', '㉜': '32', '㉝': '33', '㉞': '34', '㉟': '35',
        '㊱': '36', '㊲': '37', '㊳': '38', '㊴': '39', '㊵': '40',
        '㊶': '41', '㊷': '42', '㊸': '43', '㊹': '44', '㊺': '45',
        '㊻': '46', '㊼': '47', '㊽': '48', '㊾': '49', '㊿': '50',
        # Parenthesized list numbers retain their parentheses.
        '⑴': '(1)', '⑵': '(2)', '⑶': '(3)', '⑷': '(4)', '⑸': '(5)',
        '⑹': '(6)', '⑺': '(7)', '⑻': '(8)', '⑼': '(9)', '⑽': '(10)',
        '⑾': '(11)', '⑿': '(12)', '⒀': '(13)', '⒁': '(14)', '⒂': '(15)',
        '⒃': '(16)', '⒄': '(17)', '⒅': '(18)', '⒆': '(19)', '⒇': '(20)',
        # Single-character spellings of common metric units
        '㎏': 'kg', '㎎': 'mg', '㎜': 'mm', '㎝': 'cm', '㎞': 'km',
        # Uppercase Alphabet
        'Ａ': 'A', 'Ｂ': 'B', 'Ｃ': 'C', 'Ｄ': 'D', 'Ｅ': 'E', 'Ｆ': 'F',
        'Ｇ': 'G', 'Ｈ': 'H', 'Ｉ': 'I', 'Ｊ': 'J', 'Ｋ': 'K', 'Ｌ': 'L',
        'Ｍ': 'M', 'Ｎ': 'N', 'Ｏ': 'O', 'Ｐ': 'P', 'Ｑ': 'Q', 'Ｒ': 'R',
        'Ｓ': 'S', 'Ｔ': 'T', 'Ｕ': 'U', 'Ｖ': 'V', 'Ｗ': 'W', 'Ｘ': 'X',
        'Ｙ': 'Y', 'Ｚ': 'Z',
        # Lowercase Alphabet
        'ａ': 'a', 'ｂ': 'b', 'ｃ': 'c', 'ｄ': 'd', 'ｅ': 'e', 'ｆ': 'f',
        'ｇ': 'g', 'ｈ': 'h', 'ｉ': 'i', 'ｊ': 'j', 'ｋ': 'k', 'ｌ': 'l',
        'ｍ': 'm', 'ｎ': 'n', 'ｏ': 'o', 'ｐ': 'p', 'ｑ': 'q', 'ｒ': 'r',
        'ｓ': 's', 'ｔ': 't', 'ｕ': 'u', 'ｖ': 'v', 'ｗ': 'w', 'ｘ': 'x',
        'ｙ': 'y', 'ｚ': 'z',
        # Punctuation
        '》': '>', '《': '<', '：': ':', '。': '.', '；': ';', '【': '[', '】': ']', '∼': '~',
        '（': '(', '）': ')', '？': '?', '！': '!', '～': '~', '＠': '@', '＃': '#', '＋': '+', '－': '-',
        '＄': '$', '％': '%', '＾': '^', '＆': '&', '＊': '*', '＼': '-', '｜': '|', '≈':'=', '·': '', '⋅': '',
        '¯': '-', '＿': '-',
        # Additional width variants and typographical punctuation
        '．': '.', '｡': '.', '﹒': '.', '…': '.', '‥': '.', '／': '/',
        '［': '[', '］': ']', '｛': '{', '｝': '}', '＜': '<', '＞': '>', '＝': '=',
        '｀': '`', '＂': '', '＇': '', '﹙': '(', '﹚': ')', '﹕': ':',
        '﹔': ';', '﹖': '?', '﹗': '!', '〈': '<', '〉': '>',
        '〔': '[', '〕': ']', '〖': '[', '〗': ']',
        # Vertical forms produced by CJK typesetting and PDF extraction
        '︵': '(', '︶': ')', '︷': '{', '︸': '}', '︙': '.', '︰': '.',
        r'[︗︹︻﹇〘〚]': '[', r'[︘︺︼﹈〙〛]': ']',
        r'[︽︿]': '<', r'[︾﹀]': '>', r'[︱︲]': '-',
        r'[「」『』｢｣﹁﹂﹃﹄«»‹›„‟‚‛]': '',
        # Small punctuation variants
        '﹛': '{', '﹜': '}', '﹝': '[', '﹞': ']',
        '﹟': '#', '﹠': '&', '﹡': '*', '﹢': '+', '﹤': '<', '﹥': '>',
        '﹦': '=', '﹨': '_', '﹩': '$', '﹪': '%', '﹫': '@',
        
        # Commas (avoid commas in entries)
        '，': ';',
        ',': ';',
        '、':';',
        r'[､﹐﹑︐︑]': ';',
        '︒': '.', '︓': ':', '︔': ';', '︕': '!', '︖': '?',
        
        # Others
        r'(?i:σ)': '',
        '□': '',
        '©': '',
        '®': '',
        '™': '',
        r'[°˚]': '',
        
        # Replace special characters in entries
        r'\\': '_',
        
        # Typographical standardization
        # Unify various dashes and hyphens to a standard hyphen
        r'[‐‑‒—–―﹘﹣]': '-',
        r'−': '-',
        # remove various quote types
        r'[“”"]': '',
        r"[‘’′']": '',
        
        # Collapse repeating punctuation
        r'\.{2,}': '.',      # Replace two or more dots with a single dot
        r'\?{2,}': '?',      # Replace two or more question marks with a single question mark
        r'!{2,}': '!',      # Replace two or more exclamation marks with a single one
        r';{2,}': ';',
        r'-{2,}': '-',
        r'/{2,}': '/',
        r'%{2,}': '%',
        r'&{2,}': '&',

        # 2. Internal Whitespace Consolidation
        # Collapse any sequence of whitespace chars (including non-breaking spaces) to a single space
        r'\s+': ' ',

        # 3. Leading/Trailing Whitespace Removal
        # Strip any whitespace from the beginning or end of the string
        r'^\s+|\s+$': '',
        
        # 4. Textual Null Standardization (New Step)
        # Convert common null-like text to actual nulls.
        r'(?i)^(N/A|无|NA|NULL|NONE|NIL|-|\.|;|/|%|&)$': None,

        # 5. Joiners and variation selectors carry meaning inside text and
        # emoji. A cell containing only these marks or spaces is empty.
        r'^[\s\u200C\u200D\uFE0E\uFE0F]*$': None,
    }
    
    # Clean data
    try:
        # Case-sensitive rules distinguish ａ from Ａ and ⅳ from Ⅳ. The
        # null and sigma rules specify case-insensitive matching locally.
        all_columns = df_in.columns
        column_cleaners = [
            DragonColumnCleaner(col, regex_rules=cleaning_rules, regex_case_insensitive=False) for col in all_columns
        ]
        
        # Instantiate and run the main dataframe cleaner
        df_cleaner = DragonDataFrameCleaner(cleaners=column_cleaners)
        df_cleaned = df_cleaner.clean(df_in) 
        
        # apply lowercase to all string columns
        if all_lowercase:
            df_final = df_cleaned.with_columns(
                pl.col(pl.String).str.to_lowercase()
            )
        else:
            df_final = df_cleaned

    except Exception as e:
        _LOGGER.error(f"An error occurred during the cleaning process.")
        raise e
    else:
        return df_final


def _local_path_manager(path_in: Union[str,Path], path_out: Union[str,Path]):
    # Handle paths
    input_path = make_fullpath(path_in, enforce="file")
    
    parent_dir = make_fullpath(Path(path_out).parent, make=True, enforce="directory")
    output_path = parent_dir / Path(path_out).name
    
    return input_path, output_path


def basic_clean(input_filepath: Union[str,Path], output_filepath: Union[str,Path], all_lowercase: bool=False):
    """
    Performs a comprehensive, standardized cleaning on all columns of a CSV file.

    The cleaning process includes:
    - Normalizing full-width and typographical punctuation to standard equivalents.
    - Consolidating all internal whitespace (spaces, tabs, newlines) into a single space.
    - Stripping any leading or trailing whitespace.
    - Converting common textual representations of null (e.g., "N/A", "NULL") to true null values.
    - Converting strings that become empty after cleaning into true null values.
    - Normalizing all text to lowercase (Optional).

    Args:
        input_filepath (str | Path):
            The path to the source CSV file to be cleaned.
        output_filepath (str | Path):
            The path to save the cleaned CSV file.
        all_lowercase (bool):
            Whether to normalize all text to lowercase.
        
    """
    # Handle paths
    input_path, output_path = _local_path_manager(path_in=input_filepath, path_out=output_filepath)
        
    # load polars df
    df, _ = load_dataframe(df_path=input_path, kind="polars", all_strings=True)
    
    # CLEAN
    df_final = _cleaner_core(df_in=df, all_lowercase=all_lowercase)
    
    # Save cleaned dataframe
    save_dataframe_filename(df=df_final, save_dir=output_path.parent, filename=output_path.name)
    
    _LOGGER.info(f"Data successfully cleaned.")
    

def basic_clean_drop(input_filepath: Union[str,Path], 
                     output_filepath: Union[str,Path], 
                     log_directory: Union[str,Path], 
                     targets: list[str], 
                     skip_targets: bool=False, 
                     threshold: float=0.6,
                     all_lowercase: bool=False):
    """
    Performs standardized cleaning followed by iterative column and row pruning.

    This function combines the functionality of `basic_clean` and `drop_macro_polars`. It first 
    applies a comprehensive normalization process to all columns in the input CSV file.
    Each pass filters rows by target availability, removes constant and incomplete
    columns, and checks each row against the retained features. Pruning continues
    until both the row count and the column count are stable.

    Args:
        input_filepath (str | Path):
            The path to the source CSV file to be cleaned.
        output_filepath (str | Path):
            The path to save the fully cleaned CSV file after cleaning 
            and missing-data-based pruning.
        log_directory (str | Path):
            Path to the directory where missing data reports will be stored.
        targets (list[str]):
            A list of column names to be treated as target variables. 
            This list guides the row-dropping logic.
        skip_targets (bool):
            If True, the columns listed in `targets` will be exempt from being dropped, 
            even if they are constant or fall below the required completeness.
        threshold (float):
            Minimum proportion of nonmissing values, from 0 to 1 inclusive.
            For example, 0.6 first keeps columns populated in at least 60% of
            the eligible rows, then keeps rows populated in at least 60% of
            the remaining feature columns. Target columns are excluded from
            the row completeness calculation.
        all_lowercase (bool):
            Whether to normalize all text to lowercase.
    """
    _validate_completeness_threshold(threshold)
    # handle log path
    log_path = make_fullpath(log_directory, make=True, enforce="directory")
    
    # Handle df paths
    input_path, output_path = _local_path_manager(path_in=input_filepath, path_out=output_filepath)
    
    # load polars df
    df, _ = load_dataframe(df_path=input_path, kind="polars", all_strings=True)
    
    # CLEAN
    df_cleaned = _cleaner_core(df_in=df, all_lowercase=all_lowercase)
    
    # Drop macro (Polars implementation)
    df_final = drop_macro_polars(df=df_cleaned,
                                  log_directory=log_path,
                                  targets=targets,
                                  skip_targets=skip_targets,
                                  threshold=threshold)
    
    # Save cleaned dataframe
    save_dataframe_filename(df=df_final, save_dir=output_path.parent, filename=output_path.name)
    
    _LOGGER.info(f"Data successfully cleaned.")


########## EXTRACT and CLEAN ##########
def _generate_null_report(df: pl.DataFrame, save_dir: Path, filename: str):
    """
    Internal helper to generate and save a CSV report of missing data percentages using Polars.
    """
    total_rows = df.height
    if total_rows == 0:
        return

    null_stats = df.null_count()
    
    # Construct a report DataFrame
    report = pl.DataFrame({
        "column": df.columns,
        "null_count": null_stats.transpose().to_series(),
    }).with_columns(
        (pl.col("null_count") / total_rows * 100).round(2).alias("missing_percent")
    ).sort("missing_percent", descending=True)
    
    save_dataframe_filename(df=report, save_dir=save_dir, filename=filename, verbose=2)


def _raise_empty(reason: str) -> NoReturn:
    message = f"The cleaning process resulted in an empty DataFrame. {reason}"
    _LOGGER.error(message)
    raise ValueError(message)


def drop_macro_polars(df: pl.DataFrame, 
                       log_directory: Path, 
                       targets: list[str], 
                       skip_targets: bool, 
                       threshold: float) -> pl.DataFrame:
    """
    High-performance implementation of iterative row/column pruning using Polars.
    Includes temporary Pandas conversion for visualization.

    Rows with all available targets missing are removed before column pruning.
    Each pass removes columns below the completeness threshold, then checks row
    completeness across the retained features, excluding targets. When only
    target columns remain, there are no features to check for row completeness.
    Passes repeat until both the row count and the column count are stable.
    A fraction equal to the threshold passes. Floating-point NaNs are normalized
    to null in the returned data. When skip_targets is True, target columns are
    exempt from both constant-column and completeness pruning.
    """
    _validate_completeness_threshold(threshold)
    df_clean = df.fill_nan(None)
    if df_clean.height == 0 or df_clean.width == 0:
        _raise_empty(f"The input has {df_clean.height} rows and {df_clean.width} columns.")
    
    # --- Helper to generate plot safely ---
    def _plot_safe(df_pl: pl.DataFrame, filename: str):
        try:
            # converting to pandas just for the plot
            # use_pyarrow_extension_array=True is  faster
            df_pd = df_pl.to_pandas(use_pyarrow_extension_array=True)
            show_null_columns(df_pd, plot_to_dir=log_directory, plot_filename=filename, use_all_columns=True)
        except Exception as e:
            _LOGGER.warning(f"Skipping plot generation due to error: {e}")
    
    # 1. Log Initial State
    _generate_null_report(df_clean, log_directory, "Missing_Data_Original")
    _plot_safe(df_clean, "Original")
    
    while True:
        initial_shape = df_clean.shape

        # --- A. Drop Rows (Targets) ---
        valid_targets = [t for t in targets if t in df_clean.columns]
        if valid_targets:
            df_clean = df_clean.filter(
                ~pl.all_horizontal(pl.col(valid_targets).is_null())
            )
            if df_clean.is_empty():
                _raise_empty(f"All {initial_shape[0]} rows were missing every available target.")

        # --- B. Drop Constant Columns ---
        # Keep columns where n_unique > 1 (ignoring nulls). 
        # By dropping nulls first, an all-null column returns n_unique=0, 
        # and a [constant, null] column returns n_unique=1. Protected targets stay.
        protected = valid_targets if skip_targets else []
        cols_to_keep = [
            col for col in df_clean.columns 
            if col in protected or df_clean[col].drop_nulls().n_unique() > 1
        ]
        if not cols_to_keep:
            _raise_empty(
                f"All {df_clean.width} columns were constant or entirely missing "
                f"among the {df_clean.height} remaining rows."
            )
        df_clean = df_clean.select(cols_to_keep)

        # --- C. Drop Columns (Completeness Threshold) ---
        available_counts = df_clean.select(pl.all().count()).row(0)
        cols_to_drop = [
            name for name, count in zip(df_clean.columns, available_counts)
            if name not in protected and count / df_clean.height < threshold
        ]
        if len(cols_to_drop) == df_clean.width:
            _raise_empty(
                f"None of the {df_clean.width} columns met the completeness threshold of "
                f"{threshold:g} across {df_clean.height} rows."
            )
        if cols_to_drop:
            df_clean = df_clean.drop(cols_to_drop)

        # --- D. Drop Rows (Completeness Across Retained Features) ---
        feature_cols = [name for name in df_clean.columns if name not in valid_targets]
        if feature_cols:
            # Compare integer counts to keep rows exactly at the cutoff.
            feature_count = len(feature_cols)
            minimum_present = int(threshold * feature_count)
            if minimum_present / feature_count < threshold:
                minimum_present += 1
            available_features = df_clean.select(
                pl.sum_horizontal(pl.col(feature_cols).is_not_null())
            ).to_series()
            df_clean = df_clean.filter(available_features >= minimum_present)
            if df_clean.is_empty():
                _raise_empty(
                    f"Row completeness at threshold {threshold:g} required {minimum_present} "
                    f"of {feature_count} retained features. The best row had {available_features.max()}."
                )

        if df_clean.shape == initial_shape:
            break

    # 2. Log Final State
    _generate_null_report(df_clean, log_directory, "Missing_Data_Processed")
    _plot_safe(df_clean, "Processed")
    
    return df_clean
