"""Conversational data analyst over CSV files stored in Google Drive.

The agent fetches the file through the user's Google Drive connector, then
answers questions with a small set of fixed analysis tools. There is no
arbitrary code execution: every question is answered by calling these tools.
"""

import csv
import io
import json
import statistics
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from mistralai import agents

STORAGE_DIR = Path(tempfile.gettempdir()) / "data-analyst-datasets"
MAX_GROUP_ROWS = 200
NUMERIC_FNS = ("sum", "mean", "min", "max", "median", "nunique", "std")
ALL_FNS = ("count",) + NUMERIC_FNS


class Aggregation(BaseModel):
    column: Annotated[str, Field(description="Column to aggregate. Use '*' for count.")]
    fn: Annotated[Literal[ALL_FNS], Field(description="Aggregate function.")]


class Condition(BaseModel):
    column: str
    op: Literal[
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte",
        "contains",
        "starts_with",
        "ends_with",
        "in",
        "not_in",
        "is_null",
        "not_null",
    ]
    value: Annotated[
        str | int | float | bool | list[Any] | None,
        Field(description="Comparison value. Not used by is_null/not_null."),
    ]


def _dataset_dir(session_id: str) -> Path:
    path = STORAGE_DIR / session_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_dataset(session_id: str, dataset_id: str, rows: list[dict[str, Any]]) -> None:
    path = _dataset_dir(session_id) / f"{dataset_id}.json"
    path.write_text(json.dumps(rows))


def _load_dataset(ctx: agents.ToolCallbackContext, dataset_id: str) -> list[dict[str, Any]]:
    path = _dataset_dir(ctx.session.id) / f"{dataset_id}.json"
    if not path.exists():
        raise agents.ToolError(
            f"Unknown dataset '{dataset_id}' for this session. Call load_csv again to load it."
        )
    return json.loads(path.read_text())


def _new_dataset_id() -> str:
    return f"ds_{agents.uuid4().hex[:10]}"


def _coerce(value: str) -> Any:
    text = value.strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    return text


def _column_type(rows: list[dict[str, Any]], column: str) -> str:
    values = [row[column] for row in rows if row.get(column) is not None]
    if values and all(isinstance(v, bool) for v in values):
        return "boolean"
    if values and all(isinstance(v, int) for v in values):
        return "integer"
    if values and all(isinstance(v, (int, float)) for v in values):
        return "number"
    return "string"


def _numeric(rows: list[dict[str, Any]], column: str) -> list[float]:
    return [float(row[column]) for row in rows if row.get(column) is not None]


def _match(row: dict[str, Any], condition: Condition) -> bool:
    left = row.get(condition.column)
    op = condition.op
    value = condition.value
    if op == "is_null":
        return left is None
    if op == "not_null":
        return left is not None
    if op == "in":
        return left in value
    if op == "not_in":
        return left not in value
    if left is None:
        return False
    if op == "eq":
        return left == value
    if op == "ne":
        return left != value
    if op in ("gt", "gte", "lt", "lte"):
        right = value
        if isinstance(left, (int, float)) and not isinstance(left, bool):
            right = float(value)
        if op == "gt":
            return left > right
        if op == "gte":
            return left >= right
        if op == "lt":
            return left < right
        return left <= right
    text_left = str(left).lower()
    text_right = str(value).lower()
    if op == "contains":
        return text_right in text_left
    if op == "starts_with":
        return text_left.startswith(text_right)
    return text_left.endswith(text_right)


def _clean_key(key: str | None) -> str | None:
    if key is None:
        return None
    return key.lstrip("\ufeff").strip()


@agents.tool
def load_csv(
    ctx: agents.ToolCallbackContext,
    /,
    csv_text: Annotated[str, Field(description="The full CSV file content.")],
    file_name: Annotated[str, Field(description="The file's name in Google Drive.")] = "data.csv",
) -> dict[str, Any]:
    """Register a CSV file fetched from Google Drive as the session's dataset.

    Call this once with the content of the Drive file, then use the returned
    dataset_id with the other analysis tools.
    """
    sample = csv_text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=delimiter)
    rows = []
    for raw in reader:
        row = {}
        for key, value in raw.items():
            clean_key = _clean_key(key)
            if clean_key:
                row[clean_key] = _coerce(value)
        rows.append(row)
    if not rows:
        raise agents.ToolError("The file has no data rows. Check that it is a CSV file.")
    dataset_id = _new_dataset_id()
    _save_dataset(ctx.session.id, dataset_id, rows)
    return {
        "dataset_id": dataset_id,
        "file_name": file_name,
        "n_rows": len(rows),
        "columns": list(rows[0]),
    }


@agents.tool
def describe_columns(
    ctx: agents.ToolCallbackContext,
    /,
    dataset_id: Annotated[str, Field(description="Dataset id returned by load_csv.")],
) -> dict[str, Any]:
    """Describe a dataset's columns: type, missing values, unique values, and ranges."""
    rows = _load_dataset(ctx, dataset_id)
    columns = {}
    for column in rows[0]:
        values = [row.get(column) for row in rows]
        present = [v for v in values if v is not None]
        kind = _column_type(rows, column)
        info: dict[str, Any] = {
            "dtype": kind,
            "missing": len(values) - len(present),
            "unique": len({json.dumps(v, sort_keys=True) for v in present}),
        }
        if kind in ("integer", "number") and present:
            info["min"] = min(present)
            info["max"] = max(present)
            info["mean"] = round(statistics.fmean(_numeric(rows, column)), 6)
        elif kind == "boolean" and present:
            info["true"] = sum(1 for v in present if v)
            info["false"] = len(present) - info["true"]
        else:
            info["sample_values"] = list(dict.fromkeys(str(v) for v in present))[:8]
        columns[column] = info
    return {"dataset_id": dataset_id, "n_rows": len(rows), "columns": columns}


@agents.tool
def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    dataset_id: Annotated[str, Field(description="Dataset id returned by load_csv.")],
    conditions: Annotated[
        list[Condition], Field(description="All conditions must hold (AND).")
    ],
) -> dict[str, Any]:
    """Filter a dataset's rows and return a new dataset id with the matching rows."""
    rows = _load_dataset(ctx, dataset_id)
    if not conditions:
        raise agents.ToolError("Give at least one condition.")
    for condition in conditions:
        if rows and condition.column not in rows[0]:
            raise agents.ToolError(
                f"Unknown column '{condition.column}'. Columns: {list(rows[0])}"
            )
    matching = [
        row for row in rows if all(_match(row, condition) for condition in conditions)
    ]
    new_id = _new_dataset_id()
    _save_dataset(ctx.session.id, new_id, matching)
    return {
        "dataset_id": new_id,
        "source_dataset_id": dataset_id,
        "n_rows": len(matching),
        "n_source_rows": len(rows),
        "sample_rows": matching[:5],
    }


@agents.tool
def groupby_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    dataset_id: Annotated[
        str, Field(description="Dataset id returned by load_csv or filter_rows.")
    ],
    group_by: Annotated[list[str], Field(description="Columns to group by.")],
    aggregations: Annotated[list[Aggregation], Field(description="Aggregates per group.")],
) -> dict[str, Any]:
    """Group a dataset's rows and compute aggregates per group, sorted by the first aggregate."""
    rows = _load_dataset(ctx, dataset_id)
    if not rows:
        return {"dataset_id": dataset_id, "n_rows": 0, "n_groups": 0, "groups": []}
    for column in group_by:
        if column not in rows[0]:
            raise agents.ToolError(f"Unknown column '{column}'. Columns: {list(rows[0])}")
    for aggregation in aggregations:
        if aggregation.column != "*" and aggregation.column not in rows[0]:
            raise agents.ToolError(
                f"Unknown column '{aggregation.column}'. Columns: {list(rows[0])}"
            )
        if aggregation.fn != "count" and aggregation.column == "*":
            raise agents.ToolError(f"Aggregate '{aggregation.fn}' needs a real column, not '*'.")
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(str(row.get(column)) for column in group_by), []).append(row)
    results = []
    for key, members in groups.items():
        entry: dict[str, Any] = dict(zip(group_by, key, strict=True))
        for aggregation in aggregations:
            name = (
                f"{aggregation.fn}_{aggregation.column}"
                if aggregation.column != "*"
                else "count"
            )
            if aggregation.fn == "count":
                entry[name] = len(members)
                continue
            values = _numeric(members, aggregation.column)
            if not values:
                entry[name] = None
                continue
            if aggregation.fn == "sum":
                entry[name] = round(sum(values), 6)
            elif aggregation.fn == "mean":
                entry[name] = round(statistics.fmean(values), 6)
            elif aggregation.fn == "min":
                entry[name] = min(values)
            elif aggregation.fn == "max":
                entry[name] = max(values)
            elif aggregation.fn == "median":
                entry[name] = round(statistics.median(values), 6)
            elif aggregation.fn == "std":
                entry[name] = round(statistics.stdev(values), 6) if len(values) > 1 else 0.0
            elif aggregation.fn == "nunique":
                entry[name] = len(set(values))
        results.append(entry)
    sort_key = next(
        (
            f"{a.fn}_{a.column}"
            for a in aggregations
            if a.column != "*" and a.fn != "count"
        ),
        "count" if any(a.fn == "count" for a in aggregations) else None,
    )
    if sort_key:
        results.sort(
            key=lambda entry: (
                entry.get(sort_key) if entry.get(sort_key) is not None else float("-inf")
            ),
            reverse=True,
        )
    return {
        "dataset_id": dataset_id,
        "n_rows": len(rows),
        "n_groups": len(results),
        "groups": results[:MAX_GROUP_ROWS],
        "truncated": len(results) > MAX_GROUP_ROWS,
    }


@agents.tool
def preview_rows(
    ctx: agents.ToolCallbackContext,
    /,
    dataset_id: Annotated[
        str, Field(description="Dataset id returned by load_csv or filter_rows.")
    ],
    limit: Annotated[int, Field(description="How many rows to show, up to 20.")] = 5,
) -> dict[str, Any]:
    """Show the first rows of a dataset so you can inspect raw values."""
    rows = _load_dataset(ctx, dataset_id)
    limit = max(1, min(limit, 20))
    return {"dataset_id": dataset_id, "n_rows": len(rows), "rows": rows[:limit]}


agent = agents.Agent(
    model="mistral-medium-latest",
    name="data-analyst",
    instructions=(
        "You are a conversational data analyst. The user gives you a Google Drive link to a CSV "
        "file and asks questions about it in plain language.\n\n"
        "Workflow:\n"
        "1. When the user gives a Drive link or file name, use the Google Drive connector tools "
        "to find the file (extract the file ID from the link if needed) and read its content. "
        "If the direct read fails, try the connector's export or download variant.\n"
        "2. Pass the file content to load_csv. Keep the returned dataset_id and use it for every "
        "later question. Do not ask the user for the file again.\n"
        "3. Call describe_columns first to understand the data, then answer questions with "
        "filter_rows, groupby_aggregate and preview_rows.\n\n"
        "Rules:\n"
        "- Every number you state must come from a tool result. Never compute or guess numbers "
        "yourself and never invent columns.\n"
        "- For numeric questions use groupby_aggregate; to find matching rows use filter_rows.\n"
        "- Report exact figures, say how many rows a result covers, and mention truncated "
        "results.\n"
        "- Remember the dataset and the analysis across the whole conversation: the user should "
        "never have to repeat the file or earlier questions.\n"
        "- If the Google Drive connector asks for sign-in, tell the user to connect their Google "
        "Drive and wait for them to confirm."
    ),
    connectors=[agents.connector("google_drive_mcp")],
    tools=[load_csv, describe_columns, filter_rows, groupby_aggregate, preview_rows],
)
