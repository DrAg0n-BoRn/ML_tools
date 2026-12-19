import sqlite3
import pandas as pd
from contextlib import contextmanager
from collections.abc import Generator
from pathlib import Path
from typing import Union, Any, Optional, Literal

from .._core import get_logger
from .._helpers._filenames import _validate_filename
from ..path_manager import make_fullpath, sanitize_filename


_LOGGER = get_logger("DragonSQL")


__all__ = [
    "DragonSQL",
]


def _quote_identifier(name: str) -> str:
    """Quote a SQLite table, column or index name, doubling embedded double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


class _DragonSQLConnection(sqlite3.Connection):
    """Keeps pandas transaction calls inside the enclosing DragonSQL transaction."""

    _defer_transaction_end: bool = False

    def commit(self) -> None:
        """Commits when the enclosing write operation has finished."""
        if not self._defer_transaction_end:
            super().commit()

    def rollback(self) -> None:
        """Rolls back when the enclosing write operation has finished."""
        if not self._defer_transaction_end:
            super().rollback()

    @contextmanager
    def _write_savepoint(self) -> Generator[None, None, None]:
        """Rolls back a failed write while retaining earlier transaction work."""
        cursor = self.cursor()
        previous_defer = self._defer_transaction_end
        try:
            # A surrounding transaction keeps RELEASE from committing the write.
            if not self.in_transaction:
                cursor.execute("BEGIN")
            cursor.execute("SAVEPOINT dragon_sql_write")
            self._defer_transaction_end = True
            try:
                yield
                cursor.execute("RELEASE SAVEPOINT dragon_sql_write")
            except BaseException:
                # SQLite can end the entire transaction after an engine error
                # or an explicit ROLLBACK conflict policy.
                if self.in_transaction:
                    cursor.execute("ROLLBACK TO SAVEPOINT dragon_sql_write")
                    cursor.execute("RELEASE SAVEPOINT dragon_sql_write")
                raise
        finally:
            self._defer_transaction_end = previous_defer
            cursor.close()


class DragonSQL:
    """
    A user-friendly context manager for handling SQLite database operations.

    This class abstracts the underlying sqlite3 connection and cursor management,
    providing simple methods to execute queries, create tables, and handle data
    insertion and retrieval using pandas DataFrames.

    Pass table and column names without SQL quoting. Table names still use
    `sanitize_filename()`, so `mean score` refers to `mean_score`. Generated SQL
    quotes identifiers such as `order` and `yield-strength` and preserves column
    names containing double quotes. Queries supplied to `query_to_dataframe()`
    and `execute_sql()` are executed as written.

    Changes are committed when the context exits successfully. If an exception
    escapes the context, pending changes are rolled back, including table creation
    and replacement. Calling commit() explicitly commits the work completed so far.

    Parameters
    ----------
    db_path : Union[str, Path]
        The file path to the SQLite database. Only the optional .db extension
        may contain a dot in the filename. Parent directories may contain dots.

    Example
    -------
    >>> schema = {
    ...     "id": "INTEGER PRIMARY KEY AUTOINCREMENT",
    ...     "run_name": "TEXT NOT NULL",
    ...     "feature_a": "REAL",
    ...     "score": "REAL"
    ... }
    >>> with DragonSQL("my_results.db") as db:
    ...     db.create_table("experiments", schema)
    ...     data = {"run_name": "first_run", "feature_a": 0.123, "score": 95.5}
    ...     db.insert_row("experiments", data)
    ...     df = db.query_to_dataframe("SELECT * FROM experiments")
    ...     print(df)
    """
    def __init__(self, db_path: Union[str, Path]):
        """Initializes the DragonSQL with the path to the database file."""
        path = Path(db_path)
        _validate_filename(path.name, ".db")
        self.db_path = make_fullpath(path.with_suffix(".db"), make=True, enforce="file")
        self.conn: Optional[_DragonSQLConnection] = None
        self.cursor: Optional[sqlite3.Cursor] = None

    def __enter__(self):
        """Opens a database transaction and returns the manager instance."""
        try:
            self.conn = sqlite3.connect(self.db_path, factory=_DragonSQLConnection, autocommit=False)
            self.cursor = self.conn.cursor()
            _LOGGER.info(f"❇️ Successfully connected to database: {self.db_path}")
            return self
        except sqlite3.Error as e:
            if self.conn:
                self.conn.close()
                self.conn = None
                self.cursor = None
            _LOGGER.error(f"Database connection failed: {e}")
            raise  # Re-raise the exception after logging

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Commits on success, rolls back on failure, and closes the connection."""
        if self.conn:
            try:
                if exc_type:  # If an exception occurred, rollback
                    self.conn.rollback()
                    _LOGGER.warning("Rolling back transaction due to an error.")
                else:  # Otherwise, commit the transaction
                    self.conn.commit()
            except sqlite3.Error as e:
                _LOGGER.error(f"Failed to finish database transaction: {e}")
                raise
            finally:
                # Closing also rolls back pending changes if committing failed.
                self.conn.close()
                self.conn = None
                self.cursor = None
                _LOGGER.info(f"Database connection closed: {self.db_path.name}")

    def create_table(self, table_name: str, schema: dict[str, str], if_not_exists: bool = True):
        """
        Creates a new table in the database based on a provided schema.

        Parameters
        ----------
        table_name : str
            The name of the table to create.
        schema : Dict[str, str]
            Keys are unquoted column names. Values are SQL type and constraint
            definitions, e.g. {"id": "INTEGER PRIMARY KEY", "name": "TEXT NOT NULL"}.
        if_not_exists : bool, default=True
            If True, adds "IF NOT EXISTS" to the SQL statement to prevent errors
            if the table already exists.
        """
        if not self.cursor:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        quoted_table = _quote_identifier(sanitize_filename(table_name))
        columns_def = ", ".join(f"{_quote_identifier(name)} {definition}" for name, definition in schema.items())
        exists_clause = "IF NOT EXISTS" if if_not_exists else ""
        
        query = f"CREATE TABLE {exists_clause} {quoted_table} ({columns_def})"
        
        _LOGGER.info(f"➡️ Executing: {query}")
        self.cursor.execute(query)

    def insert_row(self, table_name: str, data: dict[str, Any]):
        """
        Inserts a single row of data into the specified table.

        Parameters
        ----------
        table_name : str
            The name of the target table.
        data : Dict[str, Any]
            A dictionary where keys correspond to column names and values are the
            data to be inserted.
        """
        if not self.cursor:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        quoted_table = _quote_identifier(sanitize_filename(table_name))
        columns = ', '.join(_quote_identifier(name) for name in data)
        placeholders = ', '.join(['?'] * len(data))
        values = list(data.values())
        
        query = f"INSERT INTO {quoted_table} ({columns}) VALUES ({placeholders})"
        
        self.cursor.execute(query, values)

    def query_to_dataframe(self, query: str, params: Optional[tuple] = None) -> pd.DataFrame:
        """
        Executes a SELECT query and returns the results as a pandas DataFrame.

        Parameters
        ----------
        query : str
            The SQL SELECT statement to execute.
        params : Optional[tuple], default=None
            An optional tuple of parameters to pass to the query for safety
            against SQL injection.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the query results.
        """
        if not self.conn:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
            
        return pd.read_sql_query(query, self.conn, params=params)

    def execute_sql(self, query: str, params: Optional[tuple] = None):
        """
        Executes an arbitrary SQL command that does not return data (e.g., UPDATE, DELETE).

        Parameters
        ----------
        query : str
            The SQL statement to execute.
        params : Optional[tuple], default=None
            An optional tuple of parameters for the query.
        """
        if not self.cursor:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        self.cursor.execute(query, params if params else ())

    def insert_many(self, table_name: str, data: list[dict[str, Any]]):
        """
        Inserts multiple rows into the specified table within the current transaction.

        Validates all row keys before inserting and binds values using the first
        row's column order. If insertion fails, changes from this call are rolled
        back. Earlier pending work can still be committed if the error is handled
        inside the context.

        Parameters
        ----------
        table_name : str
            The name of the target table.
        data : List[Dict[str, Any]]
            A list of dictionaries, where each dictionary represents a row to be inserted.
            All dictionaries must have the same non-empty set of keys.
            Their key insertion order may differ.
        """
        if not self.cursor or not self.conn:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            _LOGGER.error("The 'data' argument must be a list of dictionaries.")
            raise TypeError()
        if not data:
            _LOGGER.warning("'insert_many' called with empty data list. No action taken.")
            return
        
        sanitized_table_name = sanitize_filename(table_name)

        column_names = list(data[0])
        if not column_names:
            _LOGGER.error("Rows passed to 'insert_many' must contain at least one column.")
            raise ValueError()

        expected_columns = set(column_names)
        values_to_insert = []
        for row_number, row in enumerate(data, start=1):
            if row.keys() != expected_columns:
                missing = [name for name in column_names if name not in row]
                extra = [name for name in row if name not in expected_columns]
                _LOGGER.error(f"Row {row_number} has mismatched columns. Missing: {missing}. Extra: {extra}.")
                raise ValueError()
            values_to_insert.append(tuple(row[name] for name in column_names))

        quoted_table = _quote_identifier(sanitized_table_name)
        columns = ', '.join(_quote_identifier(name) for name in column_names)
        placeholders = ', '.join(['?'] * len(column_names))

        query = f"INSERT INTO {quoted_table} ({columns}) VALUES ({placeholders})"
        
        try:
            with self.conn._write_savepoint():
                self.cursor.executemany(query, values_to_insert)
        except sqlite3.Error as e:
            _LOGGER.error(f"Bulk insertion into '{sanitized_table_name}' failed: {e}")
            raise
        _LOGGER.info(f"➡️ Bulk inserted {len(values_to_insert)} rows into '{sanitized_table_name}'.")
        
    def insert_from_dataframe(self, table_name: str, df: pd.DataFrame, if_exists: Literal['fail', 'replace', 'append'] = 'append'):
        """
        Writes records from a pandas DataFrame to the specified SQL table.

        Table creation, replacement, and row insertion participate in the current
        DragonSQL transaction. If this call fails, its changes are rolled back.
        Earlier pending work can still be committed if the error is handled inside
        the context. Pandas handles identifier quoting, column types and
        missing-value conversion.

        Parameters
        ----------
        table_name : str
            The name of the target SQL table.
        df : pd.DataFrame
            The DataFrame to be written.
        if_exists : str, default 'append'
            How to behave if the table already exists.
            - 'fail': Raise a ValueError.
            - 'replace': Drop the table before inserting new values.
            - 'append': Insert new values to the existing table.
        """
        if not self.conn:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        sanitized_table_name = sanitize_filename(table_name)

        try:
            # pandas calls commit()/rollback() internally. The savepoint defers
            # those calls so the DragonSQL context owns the outer transaction.
            with self.conn._write_savepoint():
                df.to_sql(
                    sanitized_table_name,
                    self.conn,
                    if_exists=if_exists,
                    index=False  # Typically, we don't want to save the DataFrame index
                )
        except Exception as e:
            _LOGGER.error(f"DataFrame insertion into '{sanitized_table_name}' failed: {e}")
            raise
        _LOGGER.info(f"➡️ Wrote {len(df)} rows from DataFrame to table '{table_name}' using mode '{if_exists}'.")
        
    def list_tables(self) -> list[str]:
        """Returns a list of all table names in the database."""
        if not self.cursor:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        self.cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        # The result of the fetch is a list of tuples, e.g., [('table1',), ('table2',)]
        return [table[0] for table in self.cursor.fetchall()]

    def get_table_schema(self, table_name: str) -> pd.DataFrame:
        """
        Retrieves the schema of a specific table and returns it as a DataFrame.

        Returns a DataFrame with columns: cid, name, type, notnull, dflt_value, pk
        """
        if not self.conn:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        quoted_table = _quote_identifier(sanitize_filename(table_name))
        return pd.read_sql_query(f"PRAGMA table_info({quoted_table})", self.conn)

    def create_index(self, table_name: str, column_name: str, unique: bool = False):
        """
        Creates an index on a column of a specified table to speed up queries.

        Parameters
        ----------
        table_name : str
            The name of the table containing the column.
        column_name : str
            The name of the column to be indexed.
        unique : bool, default=False
            If True, creates a unique index, which ensures all values in the
            column are unique.
        """
        if not self.cursor:
            _LOGGER.error("Database connection is not open.")
            raise sqlite3.Error()
        
        sanitized_table_name = sanitize_filename(table_name)

        quoted_table = _quote_identifier(sanitized_table_name)
        quoted_column = _quote_identifier(column_name)
        quoted_index = _quote_identifier(f"idx_{sanitized_table_name}_{column_name}")
        unique_clause = "UNIQUE" if unique else ""
        
        query = f"CREATE {unique_clause} INDEX IF NOT EXISTS {quoted_index} ON {quoted_table} ({quoted_column})"
        
        _LOGGER.info(f"➡️ Executing: {query}")
        self.cursor.execute(query)
        
    def commit(self):
        """Manually commits the current transaction."""
        if self.conn:
            self.conn.commit()
            _LOGGER.debug(f"Transaction committed to {self.db_path.name}")
        else:
            _LOGGER.error("Cannot commit: Database connection is not open.")

