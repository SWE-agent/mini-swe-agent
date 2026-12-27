from typing import Any

UNSET = object()


def recursive_merge(*dictionaries: dict | None) -> dict:
    """Merge multiple dictionaries recursively.

    Later dictionaries take precedence over earlier ones.
    Nested dictionaries are merged recursively.
    UNSET values are skipped.
    """
    if not dictionaries:
        return {}
    result: dict[str, Any] = {}
    for d in dictionaries:
        if d is None:
            continue
        for key, value in d.items():
            if value is UNSET:
                continue
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = recursive_merge(result[key], value)
            elif isinstance(value, dict):
                # Recursively merge dict values to filter out nested UNSET values
                result[key] = recursive_merge(value)
            else:
                result[key] = value
    return result


def clean_surrogates(text: str) -> str:
    """Join valid UTF-16 surrogate pairs and replace lone surrogates with U+FFFD."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def sanitize_for_encoding(text: str, encoding: str | None = None) -> str:
    """Replace lone surrogates and characters unencodable by `encoding`."""
    cleaned = clean_surrogates(text)
    if not encoding:
        return cleaned
    return cleaned.encode(encoding, errors="replace").decode(encoding, errors="replace")


def clean_surrogates_obj(obj: Any) -> Any:
    """Recursively sanitize lone surrogates in strings, dicts, lists, and tuples."""
    if isinstance(obj, str):
        return clean_surrogates(obj)
    if isinstance(obj, dict):
        return {clean_surrogates_obj(k): clean_surrogates_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_surrogates_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clean_surrogates_obj(v) for v in obj)
    return obj
