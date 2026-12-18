from typing import Annotated, Any

from pydantic import Field
from wt_registry import register


def _flatten(item: Any):
    if isinstance(item, (list, tuple)):
        for part in item:
            yield from _flatten(part)
    elif item is not None:
        yield str(item)


@register(description="Collect the data file, chart and map of one view into a single list of files.")
def collect_result_files(
    paths: Annotated[
        list[Any],
        Field(description="Paths, or lists of paths, belonging to the same view.", exclude=True),
    ],
) -> Annotated[list[str], Field(description="Every path, once, in the order given.")]:
    """Flatten paths and lists of paths into one list, dropping empties and repeats."""
    seen: list[str] = []
    for path in _flatten(paths):
        if path not in seen:
            seen.append(path)
    return seen
