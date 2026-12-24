import json
from collections.abc import Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from math import isfinite
from numbers import Real
from os import fsync
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, NoReturn, Self

from .._core import get_logger
from ..schema import FeatureSchema
from ._gui_fields import DragonGUIForm


_LOGGER = get_logger("GUI Schema")
_PRESENTATION_FILENAME = "GUIPresentation.json"


__all__ = [
    "DragonGUIGroup",
    "DragonGUISchema",
]


def _invalid(message: str) -> NoReturn:
    _LOGGER.error(message)
    raise ValueError(message)


def _label_map(values: dict[str, str], field_name: str, *, allow_blank_keys: bool = False) -> None:
    if not isinstance(values, dict):
        _invalid(f"'{field_name}' must be a dictionary.")
    for key, label in values.items():
        if not isinstance(key, str) or (not allow_blank_keys and not key.strip()):
            _invalid(f"Invalid key {key!r} in '{field_name}'.")
        if not isinstance(label, str) or not label.strip():
            _invalid(f"Expected a nonempty display label for {key!r} in '{field_name}'.")


def _check_names(names: Iterable[str], allowed: Collection[str], field_name: str) -> None:
    unknown = [name for name in names if name not in allowed]
    if unknown:
        _invalid(f"Unknown or inapplicable names in '{field_name}': {unknown}.")


def _is_category_code(value: str, cardinality: int) -> bool:
    """Checks the exact textual spelling of a code without expanding the vocabulary."""
    if not value.isascii() or not value.isdecimal() or len(value) > len(str(cardinality)):
        return False
    code = int(value)
    return str(code) == value and code < cardinality


def _ambiguous_code_label(key: str, label: str, cardinality: int) -> bool:
    """Recognizes the same integer spellings as the form's editable code control."""
    value = label.strip()
    if not value.isdecimal():
        return False
    try:
        number = int(value)
    except ValueError:
        return False
    return number < cardinality and number != int(key)


@dataclass
class DragonGUIGroup:
    """
    Displays existing indicator columns as a single GUI control.

    Args:
        name (str): Group name shown in the form.
        kind (str): 'one_hot' for a single choice or 'multi_binary' for independent choices.
        options (dict[str, str]): Model column names mapped to the option labels shown to the user.
            Each selected column receives 1 and each unselected column receives 0.
            For schema-declared categorical indicators these are the saved category codes.
        baseline (str | None): Optional label for an all-zero choice in a 'one_hot' group.
            Use this when the reference category was dropped during feature engineering.
    """

    name: str
    kind: Literal["one_hot", "multi_binary"]
    options: dict[str, str]
    baseline: str | None = None

    def __post_init__(self) -> None:
        self._check_settings()

    def _check_settings(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            _invalid("A GUI group needs a nonempty string name.")
        if self.kind not in ("one_hot", "multi_binary"):
            _invalid(f"Unknown GUI group kind {self.kind!r} for {self.name!r}.")
        _label_map(self.options, self.name)
        if not self.options or len(set(self.options.values())) != len(self.options):
            _invalid(f"Group {self.name!r} needs at least one option and distinct option labels.")
        if self.baseline is not None:
            if self.kind != "one_hot" or not isinstance(self.baseline, str) or not self.baseline.strip():
                _invalid("A baseline must be a nonempty label on a one_hot group.")
            if self.baseline in self.options.values():
                _invalid(f"Baseline {self.baseline!r} duplicates an option in group {self.name!r}.")


@dataclass(kw_only=True)
class DragonGUISchema:
    """
    Optional display settings for a tabular model GUI. Omitted features use the model's schema.

    Args:
        feature_labels (dict[str, str]): Display names keyed by the model's input feature names.
        target_labels (dict[str, str]): Display names keyed by the saved output names.
        units (dict[str, str]): Unit text for numeric input fields, e.g. {'pressure': 'kPa'}.
        ranges (dict[str, tuple[float, float]]): Inclusive input limits for numeric fields,
            expressed in the units supplied to the inference handler before any model scaling.
        option_labels (dict[str, dict[str, str]]): Display labels for existing categorical
            options. Keys are the original labels or, for cardinality-only features, the
            integer codes written as strings. Model codes and original values are preserved.
        groups (Sequence[DragonGUIGroup]): Explicit groups of indicator columns. Grouped
            columns obtain their display labels from the group.
    """

    feature_labels: dict[str, str] = field(default_factory=dict)
    target_labels: dict[str, str] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    option_labels: dict[str, dict[str, str]] = field(default_factory=dict)
    groups: Sequence[DragonGUIGroup] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self._check_settings()
        self.groups = tuple(self.groups)

    def _check_settings(self) -> None:
        for name, labels in (("feature_labels", self.feature_labels),
                             ("target_labels", self.target_labels), ("units", self.units)):
            _label_map(labels, name)
        if not isinstance(self.ranges, dict) or not isinstance(self.option_labels, dict):
            _invalid("'ranges' and 'option_labels' must be dictionaries keyed by feature name.")
        for name, limits in self.ranges.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(limits, (tuple, list)) or len(limits) != 2:
                _invalid(f"Expected a (minimum, maximum) range for feature {name!r}.")
            if not all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(float(x))
                       for x in limits) or limits[0] > limits[1]:
                _invalid(f"Range for {name!r} requires finite numbers with minimum <= maximum.")
        for name, aliases in self.option_labels.items():
            if not isinstance(name, str) or not name.strip():
                _invalid(f"Invalid feature name {name!r} in 'option_labels'.")
            _label_map(aliases, f"option_labels[{name!r}]", allow_blank_keys=True)
        if isinstance(self.groups, (str, bytes)) or not isinstance(self.groups, Sequence):
            _invalid("'groups' must be a sequence of DragonGUIGroup objects.")
        group_names: set[str] = set()
        members: set[str] = set()
        for group in self.groups:
            if not isinstance(group, DragonGUIGroup):
                _invalid("'groups' must contain DragonGUIGroup objects.")
            group._check_settings()
            if group.name in group_names:
                _invalid(f"Repeated GUI group name {group.name!r}.")
            common = members.intersection(group.options)
            if common:
                _invalid(f"These features occur in multiple GUI groups: {sorted(common)}.")
            group_names.add(group.name)
            members.update(group.options)
        overrides = set(self.feature_labels) | set(self.units) | set(self.ranges) | set(self.option_labels)
        if members.intersection(overrides):
            _invalid(f"Grouped columns have individual display settings: {sorted(members & overrides)}. "
                     "Use the group's option labels instead.")

    @classmethod
    def from_source(cls, source: Self | str | Path | None = None) -> Self:
        """Resolves optional display settings supplied as an object or a JSON path."""
        if source is None:
            return cls()
        if isinstance(source, (str, Path)):
            return cls.load(source)
        if isinstance(source, cls):
            return source
        _invalid("presentation must be a DragonGUISchema, a JSON path, or None.")

    def bind(self, schema: FeatureSchema, targets: Sequence[str], *,
             allow_empty_categories: bool = False) -> DragonGUIForm:
        """
        Builds a form in the model's feature order and validates all presentation options.

        Args:
            schema (FeatureSchema): Fitted predictor schema for manual input.
                Precomputed embedding features are unsupported.
            targets (Sequence[str]): Saved target names, in model output order.
            allow_empty_categories (bool): Fill a categorical feature with no known levels
                with a missing value if supported by the inference handler.

        Returns:
            DragonGUIForm: Bound fields and a parser for named GUI input.
        """
        return DragonGUIForm(schema, targets, self, allow_empty_categories=allow_empty_categories)

    def labels_for_options(self, name: str, keys: Iterable[str]) -> dict[str, str]:
        """
        Resolves distinct visible choices while preserving the original categorical values.

        Args:
            name (str): Model feature name.
            keys (Iterable[str]): Saved raw category labels, or string codes for a
                cardinality-only feature, in the desired display order.

        Returns:
            dict[str, str]: Raw values mapped to the labels displayed in the selector.
                Blank options get a visible representation when no alias is configured.
        """
        aliases = self.option_labels.get(name, {})
        labels: dict[str, str] = {}
        used: set[str] = set()
        blanks = []
        for key in keys:
            label = aliases.get(key, key)
            if not label.strip():
                blanks.append(key)
            elif label in used:
                _invalid(f"Category aliases for {name!r} produce duplicate display labels.")
            else:
                used.add(label)
            labels[key] = label
        _check_names(aliases, labels, f"option_labels[{name!r}]")
        for key in blanks:
            display = repr(key)
            number = 1
            while display in used:
                number += 1
                display = f"{key!r} ({number})"
            used.add(display)
            labels[key] = display
        return labels

    def validate(self, schema: FeatureSchema, targets: Sequence[str]) -> None:
        """
        Checks display settings against a model's saved input and output names.

        Args:
            schema (FeatureSchema): Input schema used by the inference handler.
            targets (Sequence[str]): Output names restored by the inference handler.

        Raises:
            ValueError: If the schema contains precomputed embeddings, a setting
                refers to an unknown or incompatible field, or two choices of
                the same control have indistinguishable labels.
        """
        if schema.embedding_features is not None:
            _invalid("Manual tabular and ensemble forms do not support precomputed embedding features. "
                     "Pass the prepared features directly to the inference handler.")
        self._check_settings()
        names = schema.feature_names
        positions = {name: index for index, name in enumerate(names)}
        categories = set(schema.categorical_feature_names)
        numeric = set(schema.continuous_feature_names)
        _check_names(self.feature_labels, positions, "feature_labels")
        _check_names(self.target_labels, targets, "target_labels")
        _check_names(self.units, numeric, "units")
        _check_names(self.ranges, numeric, "ranges")
        _check_names(self.option_labels, categories, "option_labels")
        mappings = schema.categorical_mappings or {}
        cardinalities = schema.categorical_index_map or {}
        for name, aliases in self.option_labels.items():
            levels = mappings.get(name)
            if len(set(aliases.values())) != len(aliases):
                _invalid(f"Category aliases for {name!r} produce duplicate display labels.")
            if levels is not None:
                _check_names(aliases, levels, f"option_labels[{name!r}]")
                if any(label in levels and label not in aliases for label in aliases.values()):
                    _invalid(f"An alias for {name!r} duplicates another category's display label.")
            else:
                count = cardinalities.get(positions[name], 0)
                if any(not _is_category_code(key, count) for key in aliases):
                    _invalid(f"Category aliases for {name!r} must use codes in the range 0 to {count - 1}.")
                if any(_ambiguous_code_label(key, label, count) for key, label in aliases.items()):
                    _invalid(f"A display label for {name!r} is also a different valid category code.")
        indicators = categories | numeric
        for group in self.groups:
            if group.name in positions:
                _invalid(f"GUI group name {group.name!r} is also a model feature name.")
            _check_names(group.options, indicators, group.name)
            for name in categories.intersection(group.options):
                levels = mappings.get(name)
                if levels is None:
                    binary = cardinalities.get(positions[name]) == 2
                else:
                    binary = len(levels) == 2 and set(levels.values()) == {0, 1}
                if not binary:
                    _invalid(f"Grouped categorical feature {name!r} must have the two codes 0 and 1.")

    def to_dict(self) -> dict[str, Any]:
        """Returns a portable dictionary containing only configured display settings."""
        self._check_settings()
        payload = asdict(self)
        payload["ranges"] = {name: [float(lo), float(hi)] for name, (lo, hi) in self.ranges.items()}
        payload["groups"] = list(payload["groups"])
        return {"version": 1, **{name: value for name, value in payload.items() if value}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """
        Reads optional display settings from a dictionary.

        Args:
            data (dict[str, Any]): GUI presentation fields, optionally with format version 1.

        Returns:
            DragonGUISchema: Settings ready for validation against a model.
        """
        if not isinstance(data, dict):
            _invalid("The GUI schema must be a JSON object.")
        data = dict(data)
        version = data.pop("version", 1)
        if type(version) is not int or version != 1:
            _invalid(f"Unsupported GUI schema version {version!r}.")
        _check_names(data, cls.__dataclass_fields__, "GUI schema")
        groups = data.pop("groups", [])
        if not isinstance(groups, (list, tuple)):
            _invalid("'groups' must be a list of group descriptions.")
        parsed_groups = []
        for group in groups:
            if not isinstance(group, dict) or not {"name", "kind", "options"}.issubset(group):
                _invalid("Each group must specify 'name', 'kind' and 'options'.")
            _check_names(group, DragonGUIGroup.__dataclass_fields__, "group")
            parsed_groups.append(DragonGUIGroup(**group))
        result = cls(groups=tuple(parsed_groups), **data)
        result.ranges = {name: (float(lo), float(hi)) for name, (lo, hi) in result.ranges.items()}
        return result

    def save(self, path: str | Path) -> Path:
        """
        Saves the presentation settings to JSON and atomically replaces the destination.

        Args:
            path (str | Path): Destination file, or an existing directory for GUIPresentation.json.

        Returns:
            Path: Path to the saved file.
        """
        file_path = Path(path).expanduser()
        if file_path.is_dir():
            file_path = file_path / _PRESENTATION_FILENAME
        payload = self.to_dict()
        destination = file_path.resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                    prefix=".dragon_gui_", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(payload, handle, indent=4, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
                handle.flush()
                fsync(handle.fileno())
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return file_path

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """
        Loads presentation settings from JSON.

        Args:
            path (str | Path): Input file, or a directory containing GUIPresentation.json.

        Returns:
            DragonGUISchema: Settings ready for validation against a model.
        """
        file_path = Path(path).expanduser()
        if file_path.is_dir():
            file_path = file_path / _PRESENTATION_FILENAME

        def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    _invalid(f"Duplicate key {key!r} in GUI settings file '{file_path}'.")
                result[key] = value
            return result

        return cls.from_dict(json.loads(file_path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys))
