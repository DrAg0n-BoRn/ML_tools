import polars as pl
import re

from ..constants import CHEMICAL_ELEMENT_SYMBOLS


__all__ = [
    "MolecularFormulaTransformer",
]


class MolecularFormulaTransformer:
    """
    Parses a Polars Series of molecular formula strings into a wide DataFrame.

    This one-to-many transformer takes a column of condensed molecular formulas
    (e.g., `Li0.115Mn0.529Ni0.339O2`) and converts it into a DataFrame where
    each chemical element has its own column. The value in each column is the
    stoichiometric quantity of that element.

    Use a flat sequence of element symbols and optional decimal amounts.
    Repeated symbols are added, so CH3COOH gives C=2, H=4 and O=2.
    Parenthesized groups, hydrate multipliers and charges are unsupported.
    """

    def __init__(self, drop_empty_columns: bool = True):
        """
        Initializes the transformer and pre-compiles the regex pattern.

        Args:
            drop_empty_columns (bool): If True, omit elements with no positive
                                       quantity anywhere in the input column.
        """
        self.drop_empty_columns = drop_empty_columns

        # Sort symbols by length to prevent matching 'C' in 'Co'
        sorted_symbols = sorted(CHEMICAL_ELEMENT_SYMBOLS, key=len, reverse=True)

        # Pre-compile regex for efficiency
        self.pattern = re.compile(rf'({"|".join(sorted_symbols)})(\d*\.?\d*)')

    def __call__(self, column: pl.Series) -> pl.DataFrame:
        """
        Executes the formula parsing logic.

        Args:
            column: A Polars Series containing strings of molecular formulas.

        Returns:
            A Polars DataFrame of Float64 quantities in periodic table order.
        """
        column_base_name = column.name

        def parse_formula(formula: str) -> dict:
            """Helper to parse a single formula string into a dictionary."""
            if not isinstance(formula, str) or not formula:
                return {}

            quantities: dict[str, float] = {}
            for element, value in self.pattern.findall(formula):
                amount = float(value) if value else 1.0
                quantities[element] = quantities.get(element, 0.0) + amount
            return quantities

        # Bypass the slow map_elements and Object dtype deprecation by processing in native Python
        str_list = column.cast(pl.String, strict=False).to_list()
        parsed_dicts = [parse_formula(val) for val in str_list]

        # Declare every symbol so elements first encountered in later rows are retained.
        schema = {symbol: pl.Float64 for symbol in CHEMICAL_ELEMENT_SYMBOLS}
        df = pl.DataFrame(parsed_dicts, schema=schema)
        final_df = df.select(pl.all().fill_null(0.0).name.prefix(f"{column_base_name}_"))

        # Drop unused elements, including explicit zeros (e.g., 'He0') and empty inputs.
        if self.drop_empty_columns:
            max_vals = final_df.max().row(0)
            cols_to_drop = [
                col for col, max_val in zip(final_df.columns, max_vals)
                if max_val is None or max_val == 0.0
            ]
            if cols_to_drop:
                final_df = final_df.drop(cols_to_drop)

        return final_df
