import csv
from collections import Counter
from pathlib import Path
from typing import NamedTuple, Optional


class CSVValidationResult(NamedTuple):
    """Original column names, the first error and the number of blank lines before the header."""

    header: tuple[str, ...]
    error: Optional[str] = None
    leading_blank_lines: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def skip_blank_lines(self) -> bool:
        """Keep blank data records when each record represents a single field."""
        return len(self.header) > 1

    def __bool__(self) -> bool:
        return self.ok


def _validate_csv(path: Path, header_only: bool = False) -> CSVValidationResult:
    """
    Check a comma-separated UTF-8 file one record at a time, accepting an optional BOM.

    The first nonempty record must contain unique, nonblank column names.
    Names are case-sensitive and retain their original spelling and whitespace.
    A header alone is valid. Callers decide whether they require data rows.
    NUL bytes are invalid in both column names and data fields because they
    can cause readers to silently truncate text.

    By default, each data record must have exactly as many fields as the header.
    Ignore blank lines before the header. After the header, a blank record is
    one empty field and is valid only in a single-column CSV. Empty fields,
    quoted commas and quoted line breaks are valid. The parser respects
    csv.field_size_limit().

    Args:
        path (Path): CSV file to inspect.
        header_only (bool): If True, stop after validating the complete header,
            including any quoted line breaks. Defaults to False to check all records.

    Returns:
        CSVValidationResult: The parsed header, the first error or None and, on
            success, the count of leading blank lines. Callers handle logging
            and exceptions.
    """
    header: tuple[str, ...] = ()
    reader = None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            leading_blank_lines = 0
            for row in reader:
                if row:
                    header = tuple(row)
                    break
                leading_blank_lines += 1
            if not header:
                return CSVValidationResult(header, f"CSV file '{path}' has no header.")

            for position, name in enumerate(header, start=1):
                if "\x00" in name:
                    message = f"NUL byte in header column {position} of CSV file '{path}'."
                    return CSVValidationResult(header, message)
                if not name.strip():
                    message = f"Blank column name at position {position} in CSV file '{path}'."
                    return CSVValidationResult(header, message)

            duplicates = [name for name, count in Counter(header).items() if count > 1]
            if duplicates:
                message = f"Duplicate column names in CSV file '{path}': {duplicates}."
                return CSVValidationResult(header, message)

            result = CSVValidationResult(header, leading_blank_lines=leading_blank_lines)
            if header_only:
                return result

            for row in reader:
                if not row and len(header) == 1:
                    continue
                if len(row) != len(header):
                    issue = "Invalid CSV record ending" if row else "Blank CSV record"
                    message = (f"{issue} on line {reader.line_num} in '{path}'. "
                               f"Expected {len(header)} fields, found {len(row)}.")
                    return CSVValidationResult(header, message)
                for position, value in enumerate(row, start=1):
                    if "\x00" in value:
                        message = (f"NUL byte in column {position} of the CSV record ending "
                                   f"on line {reader.line_num} in '{path}'.")
                        return CSVValidationResult(header, message)

    except csv.Error as e:
        location = f" near line {reader.line_num}" if reader is not None else ""
        return CSVValidationResult(header, f"Failed to parse CSV file '{path}'{location}: {e}")
    except (OSError, UnicodeDecodeError) as e:
        return CSVValidationResult(header, f"Failed to read CSV file '{path}': {e}")

    return result
