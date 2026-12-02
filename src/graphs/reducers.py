"""Reusable reducers for validated graph-state collections."""

from collections.abc import Callable, Hashable
from typing import TypeVar

from pydantic import TypeAdapter

from data_models.evidence.evidence_item import EvidenceItem


T = TypeVar("T")


def _validate_factory(
    value_type: type[T],
    key: Callable[[T], Hashable],
    allow_updates: bool,
) -> None:
    """Validate reducer factory arguments.

    Args:
        value_type (type[T]): Type used to validate collection values.
        key (Callable[[T], Hashable]): Item identity function.
        allow_updates (bool): Whether existing values may be replaced.

    Raises:
        TypeError: A factory argument has an unsupported type.
    """
    if not isinstance(value_type, type):
        raise TypeError("value_type must be a type.")
    if not callable(key):
        raise TypeError("key must be callable.")
    if not isinstance(allow_updates, bool):
        raise TypeError("allow_updates must be a boolean.")


def make_dict_reducer(
    value_type: type[T],
    *,
    key: Callable[[T], str],
    allow_updates: bool = False,
) -> Callable[[dict[str, T], dict[str, T]], dict[str, T]]:
    """Create a dictionary reducer using explicit item identities.

    Args:
        value_type (type[T]): Type used to validate each value.
        key (Callable[[T], str]): Function returning the dictionary key.
        allow_updates (bool, optional): Allow changed values under an
            existing identity. Defaults to False.

    Returns:
        Callable[[dict[str, T], dict[str, T]], dict[str, T]]:
            Reducer that returns a merged dictionary.

    Raises:
        TypeError: A factory argument has an unsupported type.
    """
    _validate_factory(value_type, key, allow_updates)
    adapter = TypeAdapter(value_type)

    def reduce(
        current: dict[str, T],
        incoming: dict[str, T],
    ) -> dict[str, T]:
        """Validate and merge dictionary entries.

        Args:
            current (dict[str, T]): Existing entries.
            incoming (dict[str, T]): New or revised entries.

        Returns:
            dict[str, T]: A new merged dictionary.

        Raises:
            ValueError: An identity is invalid or a change is forbidden.
        """
        merged: dict[str, T] = {}

        for entries in (current, incoming):
            for supplied_key, value in entries.items():
                item = adapter.validate_python(value)
                identity = key(item)

                if not isinstance(identity, str) or not identity.strip():
                    raise ValueError(
                        "Dictionary identities must be nonblank strings."
                    )

                if supplied_key != identity:
                    raise ValueError(
                        f"Dictionary key {supplied_key!r} does not match "
                        f"item identity {identity!r}."
                    )

                if identity in merged:
                    if merged[identity] == item:
                        continue
                    if not allow_updates:
                        raise ValueError(
                            f"Updates are disabled for identity "
                            f"{identity!r}."
                        )

                merged[identity] = item

        return merged

    return reduce


def reduce_evidences(
    current: dict[str, EvidenceItem],
    incoming: dict[str, EvidenceItem],
) -> dict[str, EvidenceItem]:
    """Register stable aliases and merge evidence observations.

    Args:
        current (dict[str, EvidenceItem]): Registered evidence collection.
        incoming (dict[str, EvidenceItem]): New or repeated observations.

    Returns:
        dict[str, EvidenceItem]: Merged evidence with stable aliases.

    Raises:
        ValueError: Evidence keys, aliases, or observations conflict.
    """
    merge = make_dict_reducer(
        EvidenceItem,
        key=lambda item: str(item.id),
    )
    validated_current = merge({}, current)
    validated_incoming = merge({}, incoming)

    aliases_by_id: dict[str, str] = {}
    alias_owners: dict[str, str] = {}

    for collection in (validated_current, validated_incoming):
        for evidence_id, evidence in collection.items():
            if evidence_id in aliases_by_id:
                continue
            if evidence.alias is None:
                continue

            owner = alias_owners.get(evidence.alias)
            if owner is not None and owner != evidence_id:
                raise ValueError(
                    f"Evidence alias {evidence.alias} is already "
                    f"assigned to {owner}."
                )

            aliases_by_id[evidence_id] = evidence.alias
            alias_owners[evidence.alias] = evidence_id

    next_number = max(
        (int(alias[1:]) for alias in alias_owners),
        default=0,
    ) + 1

    evidence_ids = dict.fromkeys(
        [*validated_current, *validated_incoming]
    )
    for evidence_id in evidence_ids:
        if evidence_id in aliases_by_id:
            continue

        alias = f"E{next_number}"
        aliases_by_id[evidence_id] = alias
        alias_owners[alias] = evidence_id
        next_number += 1

    registered_current = {
        evidence_id: evidence.model_copy(
            update={"alias": aliases_by_id[evidence_id]}
        )
        for evidence_id, evidence in validated_current.items()
    }
    registered_incoming = {
        evidence_id: evidence.model_copy(
            update={"alias": aliases_by_id[evidence_id]}
        )
        for evidence_id, evidence in validated_incoming.items()
    }

    return merge(registered_current, registered_incoming)


def make_list_reducer(
    value_type: type[T],
    *,
    key: Callable[[T], Hashable],
    allow_updates: bool = False,
) -> Callable[[list[T], list[T]], list[T]]:
    """Create an ordered list reducer using explicit item identities.

    Args:
        value_type (type[T]): Type used to validate each item.
        key (Callable[[T], Hashable]): Item identity function.
        allow_updates (bool, optional): Allow changed values under an
            existing identity. Defaults to False.

    Returns:
        Callable[[list[T], list[T]], list[T]]:
            Reducer that returns a merged list.

    Raises:
        TypeError: A factory argument has an unsupported type.
    """
    _validate_factory(value_type, key, allow_updates)
    adapter = TypeAdapter(value_type)

    def reduce(
        current: list[T],
        incoming: list[T],
    ) -> list[T]:
        """Validate and merge items in first-seen identity order.

        Args:
            current (list[T]): Existing items.
            incoming (list[T]): New or revised items.

        Returns:
            list[T]: A new merged list.

        Raises:
            TypeError: An identity is not hashable.
            ValueError: An identity is invalid or a change is forbidden.
        """
        merged: dict[Hashable, T] = {}

        for items in (current, incoming):
            for value in items:
                item = adapter.validate_python(value)
                identity = key(item)

                if identity is None:
                    raise ValueError("List identities cannot be None.")

                if isinstance(identity, str) and not identity.strip():
                    raise ValueError(
                        "String identities must not be blank."
                    )

                hash(identity)

                if identity in merged:
                    if merged[identity] == item:
                        continue
                    if not allow_updates:
                        raise ValueError(
                            f"Updates are disabled for identity "
                            f"{identity!r}."
                        )

                merged[identity] = item

        return list(merged.values())

    return reduce
