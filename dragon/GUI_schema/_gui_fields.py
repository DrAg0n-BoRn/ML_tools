"""Field descriptions and input validation for schema-driven tabular forms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

from .._core import get_logger

if TYPE_CHECKING:
    from ..schema import FeatureSchema
    from ._gui_schema import DragonGUIGroup, DragonGUISchema


_LOGGER = get_logger("GUI Form")


def _invalid(message: str) -> ValueError:
    _LOGGER.error(message)
    return ValueError(message)


@dataclass(frozen=True)
class DragonGUIField:
    """Describes a form control. The key identifies submissions even if the visible label changes."""

    key: str
    label: str
    kind: Literal["numeric", "category", "code", "one_hot", "multi_binary"]
    choices: tuple[str, ...] = ()
    unit: str | None = None
    limits: tuple[float, float] | None = None


def _number(field: DragonGUIField, value: Any) -> int | float:
    """Reads a finite number and applies the field's inclusive limits."""
    if isinstance(value, bool) or not isinstance(value, (str, Real)):
        raise _invalid(f"Enter a number for {field.label!r}.")
    try:
        if isinstance(value, Integral):
            number = int(value)
        elif isinstance(value, str) and value.strip().lstrip("+-").isdecimal():
            number = int(value)
        else:
            number = float(value)
        finite = isfinite(number)
    except (ValueError, OverflowError) as error:
        raise _invalid(f"Enter a finite number for {field.label!r}.") from error
    if not finite:
        raise _invalid(f"Enter a finite number for {field.label!r}.")
    if field.limits is not None:
        lower, upper = field.limits
        if not lower <= number <= upper:
            raise _invalid(f"{field.label!r} must be between {lower:g} and {upper:g}, inclusive.")
    return number


class DragonGUIForm:
    """
    Binds optional presentation settings to model input fields and named outputs.

    Field keys remain stable across display-name changes. process_features() accepts
    values from desktop controls or from a custom interface.
    """

    def __init__(self, schema: FeatureSchema, targets: Sequence[str], presentation: DragonGUISchema,
                 *, allow_empty_categories: bool = False):
        self.schema = schema
        self.targets = tuple(targets)
        settings = deepcopy(presentation)
        settings.validate(schema, self.targets)
        self.target_labels = {name: settings.target_labels.get(name, name) for name in self.targets}
        self._allow_empty_categories = allow_empty_categories
        self._groups = {group.name: group for group in settings.groups}
        self._choice_values: dict[str, dict[str, str | int]] = {}
        self._fixed_values: dict[str, None] = {}
        self.fields = self._build_fields(settings)
        self._field_keys = frozenset(field.key for field in self.fields)

    def _build_fields(self, settings: DragonGUISchema) -> tuple[DragonGUIField, ...]:
        fields: list[DragonGUIField] = []
        memberships = {name: group for group in settings.groups for name in group.options}
        added_groups: set[str] = set()
        categories = set(self.schema.categorical_feature_names)
        mappings = self.schema.categorical_mappings or {}
        cardinalities = self.schema.categorical_index_map or {}
        for index, name in enumerate(self.schema.feature_names):
            group = memberships.get(name)
            if group is not None:
                if group.name not in added_groups:
                    choices = list(group.options.values())
                    if group.baseline is not None:
                        choices.append(group.baseline)
                    fields.append(DragonGUIField(group.name, group.name, group.kind, tuple(choices)))
                    added_groups.add(group.name)
                continue
            label = settings.feature_labels.get(name, name)
            if name not in categories:
                fields.append(DragonGUIField(name, label, "numeric", unit=settings.units.get(name),
                                             limits=settings.ranges.get(name)))
                continue
            levels = mappings.get(name)
            if levels:
                labels = settings.labels_for_options(name, levels)
                self._choice_values[name] = {display: raw for raw, display in labels.items()}
                fields.append(DragonGUIField(name, label, "category", tuple(labels.values())))
            elif levels is None and (count := cardinalities.get(index, 0)) > 0:
                aliases = settings.option_labels.get(name, {})
                self._choice_values[name] = {display: int(code) for code, display in aliases.items()}
                fields.append(DragonGUIField(name, label, "code", tuple(aliases.values()), limits=(0, count - 1)))
            elif self._allow_empty_categories and (
                levels == {} or cardinalities.get(index) == 0
            ):
                # No observed training levels: these inputs always resolve to missing.
                self._fixed_values[name] = None
            else:
                raise _invalid(f"The saved schema supplies no selectable category for {name!r}.")
        return tuple(fields)

    def _write_group(self, row: dict[str, Any], group: DragonGUIGroup, value: Any) -> None:
        if group.kind == "one_hot":
            if not isinstance(value, str) or (value not in group.options.values() and value != group.baseline):
                raise _invalid(f"Select one of the listed options for {group.name!r}.")
            selected = {value}
        else:
            if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
                raise _invalid(f"Supply a list of selections for {group.name!r}.")
            selected = set(value)
            if not selected.issubset(group.options.values()):
                raise _invalid(f"Unknown option in {group.name!r}.")
        mappings = self.schema.categorical_mappings or {}
        for name, option in group.options.items():
            bit = int(option in selected)
            if name in mappings:
                # Group validation requires the saved codes to be exactly zero and one.
                row[name] = next(raw for raw, code in mappings[name].items() if code == bit)
            else:
                row[name] = bit

    def process_features(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """
        Translates submitted form values into one named row in model feature order.

        Args:
            values (Mapping[str, Any]): One entry per field.key. Pass displayed option
                labels for selectors, a list for each multi-select, and unscaled numbers
                for numeric inputs. Cardinality-only fields also accept integer codes.

        Returns:
            dict[str, Any]: Named feature values before backend-specific encoding.

        Raises:
            ValueError: If fields are missing or unexpected, or a submitted value is invalid.
        """
        if not isinstance(values, Mapping):
            raise _invalid("Form values must be a mapping keyed by field.key.")
        missing = self._field_keys.difference(values)
        extra = values.keys() - self._field_keys
        if missing or extra:
            raise _invalid(f"Form fields differ. Missing: {sorted(missing)}. Unexpected: {list(extra)}.")
        row: dict[str, Any] = dict(self._fixed_values)
        for field in self.fields:
            name, value = field.key, values[field.key]
            if name in self._groups:
                self._write_group(row, self._groups[name], value)
            elif field.kind == "numeric":
                row[name] = _number(field, value)
            elif isinstance(value, str) and value in self._choice_values[name]:
                row[name] = self._choice_values[name][value]
            elif field.kind == "code":
                if isinstance(value, bool) or not (isinstance(value, Integral) or
                                                   isinstance(value, str) and value.strip().isdecimal()):
                    raise _invalid(f"Enter a valid integer category code for {field.label!r}.")
                row[name] = _number(field, value)
            else:
                raise _invalid(f"Select a listed option for {field.label!r}.")
        return {name: row[name] for name in self.schema.feature_names}
