"""
Fits ADetailer's per-tab argument dicts to the ADetailer build the WebUI runs.

ADetailer validates each tab's dict with a pydantic model that forbids unknown
keys, and its forks rename fields: ADetailer-Neo (Forge Neo) has no
ad_use_clip_skip / ad_clip_skip and takes ad_controlnet_guidance_start_end as
one pair instead of ad_controlnet_guidance_start and _end. A tab dict with a key
the model does not know fails validation, the WebUI logs the error and returns
the picture without the face inpainted. So the dicts are trimmed to the fields
that build has, read from its model in process or from /adetailer/v1/schema.
"""

from collections.abc import Iterable

from ..log import log

GUIDANCE_START = "ad_controlnet_guidance_start"
GUIDANCE_END = "ad_controlnet_guidance_end"
GUIDANCE_PAIR = "ad_controlnet_guidance_start_end"


def model_fields(model) -> set[str] | None:
    """Field names of an ADetailerArgs pydantic model (v2 or v1), or None."""
    fields = getattr(model, "model_fields", None) or getattr(model, "__fields__", None)
    return set(fields) if fields else None


def schema_fields(schema) -> set[str] | None:
    """Field names from ADetailerArgs' JSON schema, or None."""
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return set(properties) if isinstance(properties, dict) and properties else None


def fit_tab(tab: dict, fields: set[str]) -> dict:
    tab = dict(tab)
    if GUIDANCE_PAIR in fields and GUIDANCE_PAIR not in tab and (GUIDANCE_START in tab or GUIDANCE_END in tab):
        tab[GUIDANCE_PAIR] = (float(tab.get(GUIDANCE_START, 0.0)), float(tab.get(GUIDANCE_END, 1.0)))
    elif GUIDANCE_PAIR in tab and GUIDANCE_PAIR not in fields and {GUIDANCE_START, GUIDANCE_END} <= fields:
        start, end = tab[GUIDANCE_PAIR]
        tab.setdefault(GUIDANCE_START, start)
        tab.setdefault(GUIDANCE_END, end)

    dropped = sorted(key for key in tab if key not in fields)
    if dropped:
        log.debug(f"This ADetailer has no {', '.join(dropped)}, leaving them out.")
    return {key: value for key, value in tab.items() if key in fields}


def fit_args(args: Iterable, fields: set[str] | None) -> list:
    """The ADetailer args list with each tab dict fitted to fields; unchanged when fields is None."""
    args = list(args)
    if not fields:
        return args
    return [fit_tab(arg, fields) if isinstance(arg, dict) else arg for arg in args]
