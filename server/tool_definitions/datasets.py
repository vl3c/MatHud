"""Tools for datasets: named tables of data."""

from __future__ import annotations

from typing import Any, Dict, List

_CELL_SCHEMA: Dict[str, Any] = {
    "type": ["number", "string", "null"],
    "description": "A number, a text, or null for an empty cell",
}

_WHERE_DESCRIPTION = (
    "Only the rows that fit: column = value, with =, !=, <, <=, > or >=, joined with and, such as sex = F, or "
    'age >= 18 and city != "Cluj" (not or). Rows without a value in the column never fit.'
)

DATASET_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_dataset",
            "description": "Stores a table of data under a name; it is saved with the workspace. Use it for data given in the conversation or read off a picture that the user wants to keep, edit or use again. A table listed on the canvas as name = Dataset(...) is there already: do not create it again. Returns the columns with their figures and how the table was read.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Letters, digits and _, starting with a letter, such as heights or sales_2024",
                    },
                    "table": {
                        "type": "string",
                        "description": "The table as CSV with commas and decimal points, one line per row, the column names on the first line; quotes around a cell that holds a comma, and nothing between the commas for a missing value: name,height\\nAnn,1.71\\nBob,",
                    },
                },
                "required": ["name", "table"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_dataset",
            "description": "Returns rows of a dataset (a table listed on the canvas as name = Dataset(...)), each with its row number first. At most 200 rows and 2000 cells per call; the answer says where to go on. The canvas already lists each column's range, mean or categories, and the rows of a small table, so call this only when you need the cells themselves, for example to find a value or a wrong entry.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The dataset's name"},
                    "columns": {
                        "type": ["array", "null"],
                        "description": "The column names to return; null for all",
                        "items": {"type": "string"},
                    },
                    "where": {"type": ["string", "null"], "description": f"{_WHERE_DESCRIPTION} Null for all rows."},
                    "start_row": {
                        "type": ["integer", "null"],
                        "description": "The row number to start from; null for 1",
                    },
                    "row_count": {
                        "type": ["integer", "null"],
                        "description": "How many rows to return; null for as many as fit",
                    },
                },
                "required": ["name", "columns", "where", "start_row", "row_count"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_dataset",
            "description": "Edits a dataset: corrects cells, adds or deletes rows, renames or deletes columns, renames the dataset. Row numbers start at 1 below the column names; rows and columns mean the table as it is before the call, and either all of the call is done or nothing. Give null for what should stay. Returns the changed rows. For a column worked out from others use compute_column; to delete the whole dataset use delete_object with object_type dataset.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The dataset's name"},
                    "new_name": {"type": ["string", "null"], "description": "A new name for the dataset, or null"},
                    "set_cells": {
                        "type": ["array", "null"],
                        "description": "Cells to change",
                        "items": {
                            "type": "object",
                            "properties": {
                                "row": {"type": "integer", "description": "The row number"},
                                "column": {"type": "string", "description": "The column name"},
                                "value": _CELL_SCHEMA,
                            },
                            "required": ["row", "column", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "add_rows": {
                        "type": ["array", "null"],
                        "description": "Rows to add at the end, each with one value for every column, in their order",
                        "items": {"type": "array", "items": _CELL_SCHEMA},
                    },
                    "delete_rows": {
                        "type": ["array", "null"],
                        "description": "The numbers of the rows to delete",
                        "items": {"type": "integer"},
                    },
                    "delete_where": {
                        "type": ["string", "null"],
                        "description": "Deletes the rows that fit a condition, such as weight > 300: column = value, with =, !=, <, <=, > or >=, joined with and (not or); column = null for rows without a value",
                    },
                    "rename_columns": {
                        "type": ["array", "null"],
                        "description": "Columns to rename",
                        "items": {
                            "type": "object",
                            "properties": {
                                "column": {"type": "string", "description": "The present name"},
                                "new_name": {"type": "string", "description": "The new name"},
                            },
                            "required": ["column", "new_name"],
                            "additionalProperties": False,
                        },
                    },
                    "delete_columns": {
                        "type": ["array", "null"],
                        "description": "The names of the columns to delete",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "name",
                    "new_name",
                    "set_cells",
                    "add_rows",
                    "delete_rows",
                    "delete_where",
                    "rename_columns",
                    "delete_columns",
                ],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_column",
            "description": "Adds a column to a dataset, worked out row by row from its other columns, or replaces the column with that name: BMI, a unit conversion, a logarithm, a z-score, a difference. The values are numbers, not a live formula: call it again after the data changed. A row where a column it uses has no value, or where the result is undefined, is left empty. Returns the new column's range, mean and first values.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset": {"type": "string", "description": "The dataset's name"},
                    "column": {"type": "string", "description": "The name of the new column, such as bmi"},
                    "expression": {
                        "type": "string",
                        "description": "The calculation for one row, with the columns written by their names: weight / (height/100)^2, ln(price), Height (cm)/100. Write every product with * and every function with parentheses; log(x) is base 10, ln(x) natural. mean(score), median(score), stdev(score), sum(score), min(score), max(score) and count(score) are one figure of the whole column: (score - mean(score))/stdev(score). max(first, second) works across the row. row is the row number. A name with signs that could be a calculation, or one that is a number, goes in quotes.",
                    },
                },
                "required": ["dataset", "column", "expression"],
                "additionalProperties": False,
            },
        },
    },
]
