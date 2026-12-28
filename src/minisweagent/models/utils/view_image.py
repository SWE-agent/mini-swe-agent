"""Opt-in native `view_image` tool for inspecting local images."""

import shlex
from pathlib import Path

SUPPORTED_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

_VIEW_IMAGE_PARAMS = {
    "type": "object",
    "properties": {"path": {"type": "string", "description": "Path to a local PNG, JPEG, WEBP, or GIF image."}},
    "required": ["path"],
}

VIEW_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": "Inspect a local image visually",
        "parameters": _VIEW_IMAGE_PARAMS,
    },
}

VIEW_IMAGE_TOOL_RESPONSE_API = {
    "type": "function",
    "name": "view_image",
    "description": "Inspect a local image visually",
    "parameters": _VIEW_IMAGE_PARAMS,
}


def make_view_image_action(path: str, tool_call_id: str | None) -> dict:
    """Build an action dict that reads and base64-encodes `path` inside any environment."""
    ext = Path(path).suffix.lower()
    mime = SUPPORTED_IMAGE_TYPES.get(ext)
    quoted = shlex.quote(path)
    if not mime:
        cmd = f"echo {shlex.quote(f'Unsupported image extension {ext!r}')}; exit 1"
        return {"command": cmd, "tool_call_id": tool_call_id}
    cmd = f"test -f {quoted} && test -r {quoted} || {{ echo 'Image not found or unreadable:' {quoted}; exit 1; }}; base64 < {quoted}"
    return {"command": cmd, "image_mime": mime, "image_path": path, "tool_call_id": tool_call_id}


def scrub_images_for_text(obj):
    """Replace image blocks with text placeholders for text-only compaction queries."""
    if isinstance(obj, list):
        return [scrub_images_for_text(item) for item in obj]
    if isinstance(obj, dict):
        if obj.get("type") in ("input_image", "image_url"):
            return {"type": "input_text" if obj["type"] == "input_image" else "text", "text": "[image]"}
        return {k: scrub_images_for_text(v) for k, v in obj.items()}
    return obj
