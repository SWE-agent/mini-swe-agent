import importlib


def resolve_class(spec: str, aliases: dict[str, str], kind: str) -> type:
    """Resolve a shortcut or dotted path without hiding errors inside the imported module."""
    path = aliases.get(spec, spec)
    module_name, _, class_name = path.rpartition(".")
    if module_name and class_name:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # A missing dependency of an existing module is not a misspelled class path.
            if not exc.name or (exc.name != module_name and not module_name.startswith(exc.name + ".")):
                raise
        else:
            cls = getattr(module, class_name, None)
            if cls is not None:
                return cls
    msg = f"Unknown {kind}: {spec} (resolved to {path}, available: {aliases})"
    raise ValueError(msg)
