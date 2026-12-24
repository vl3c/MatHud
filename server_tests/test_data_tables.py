"""Tables of data: reading text, the decimal mark, conditions on rows and computed columns."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import pytest

from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from utils.data.cell_numbers import COMMA, POINT, number_text, read_number
from utils.data.column_expression import compute_column
from utils.data.row_filter import rows_where
from utils.data.table import MAX_COLUMNS, MAX_ROWS, Table, table_of, unique_headings
from utils.data.table_text import read_table, with_first_row_as_headings, with_headings_as_first_row

PEOPLE = read_table(
    "name;sex;age;Height (cm);weight;city;date\n"
    "Ann;F;20;170;65;Cluj;2024-01-02\n"
    "Bob;M;18;180;;Bosnia and Herzegovina;2024-02-02\n"
    "Cid;M;30;175,5;81;Iași;2024-03-05\n"
    "Dee;F;NA;160;50;Cluj;2025-01-02"
).table


def _cells(text: str, comma_locale: bool = False) -> List[List[str]]:
    table = read_table(text, comma_locale).table
    return [table.headings, *table.rows()]


@pytest.mark.parametrize(
    ("text", "decimal", "number"),
    [
        ("12", POINT, 12.0),
        ("-3.5", POINT, -3.5),
        (".5", POINT, 0.5),
        ("5.", POINT, 5.0),
        ("1e-3", POINT, 0.001),
        ("1,234", POINT, 1234.0),
        ("1,234,567.8", POINT, 1234567.8),
        ("1,234", COMMA, 1.234),
        ("1.234", COMMA, 1234.0),
        ("1.234,56", COMMA, 1234.56),
        ("721 123 456", POINT, 721123456.0),
        ("1 234,5", COMMA, 1234.5),
        ("1'234.5", POINT, 1234.5),
        ("\u22125", POINT, -5.0),
        ("45%", POINT, 45.0),
        ("$1,200.50", POINT, 1200.5),
        ("-$5", POINT, -5.0),
        ("12 €", POINT, 12.0),
        ("12,34", POINT, None),
        ("1.2.3", POINT, None),
        ("12o", POINT, None),
        ("inf", POINT, None),
        ("nan", POINT, None),
        ("1_000", POINT, None),
        ("e5", POINT, None),
        ("-", POINT, None),
        ("", POINT, None),
        (".", POINT, None),
        ("%", POINT, None),
        ("1e999", POINT, None),
        ("2024-01-05", POINT, None),
        ("10:30", POINT, None),
    ],
)
def test_reads_numbers_as_people_write_them(text: str, decimal: str, number: Optional[float]) -> None:
    assert read_number(text, decimal) == number


@pytest.mark.parametrize("value", [0.0, -0.0, 1.5, -1234.5678, 1e-7, 1.5e20, 123456.789012, 1 / 3])
@pytest.mark.parametrize("decimal", [POINT, COMMA])
def test_a_computed_number_reads_back(value: float, decimal: str) -> None:
    assert read_number(number_text(value, decimal), decimal) == pytest.approx(value, rel=1e-11)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x,y\n1,2\n3,4", [["x", "y"], ["1", "2"], ["3", "4"]]),
        ("1,2\n3,4", [["x", "y"], ["1", "2"], ["3", "4"]]),
        ("x\ty\r\n1\t2\r\n", [["x", "y"], ["1", "2"]]),
        ("\ufeffx;y\n1,5;2\n", [["x", "y"], ["1,5", "2"]]),
        ("sep=;\na;b\n1;2", [["a", "b"], ["1", "2"]]),
        ("4\n8\n15", [["values"], ["4"], ["8"], ["15"]]),
        ("height\n4\n\n15", [["height"], ["4"], [""], ["15"]]),
        ("height\n12,5\n13,1\n14", [["height"], ["12,5"], ["13,1"], ["14"]]),
        ("2010\n1985\n2050", [["values"], ["2010"], ["1985"], ["2050"]]),
        ("John, 25\nMary, 30", [["column_1", "column_2"], ["John", "25"], ["Mary", "30"]]),
        ("5\t7\t9", [["column_1", "column_2", "column_3"], ["5", "7", "9"]]),
        ("country,2019,2020\nRO,5,6", [["country", "2019", "2020"], ["RO", "5", "6"]]),
        ("name,age,2020\nAnn,3,4\nBob,5,6", [["name", "age", "2020"], ["Ann", "3", "4"], ["Bob", "5", "6"]]),
        ("a,a,,\n1,2,3,", [["a", "a_2", "column_3"], ["1", "2", "3"]]),
        ('a,b\n"x, ""y""",3\n"two\nlines",4', [["a", "b"], ['x, "y"', "3"], ["two lines", "4"]]),
        ('size\tn\n5" pipe\t3\n6" pipe\t4', [["size", "n"], ['5" pipe', "3"], ['6" pipe', "4"]]),
        ("| a | b |\n|---|---|\n| 1 | 2 |", [["a", "b"], ["1", "2"]]),
        ("Report;;\n\nname;a;b\nx;1;2\ny;3;4", [["name", "a", "b"], ["x", "1", "2"], ["y", "3", "4"]]),
        ("red\nblue\nred", [["values"], ["red"], ["blue"], ["red"]]),
    ],
)
def test_reads_rows_and_headings(text: str, expected: List[List[str]]) -> None:
    assert _cells(text) == expected


def test_lines_of_two_numbers_are_decimals_where_people_write_decimal_commas() -> None:
    assert _cells("12,5\n13,1", comma_locale=True) == [["values"], ["12,5"], ["13,1"]]


@pytest.mark.parametrize(
    ("text", "numbers", "guess"),
    [
        ("item\tprice\nA\t1,234\nB\t2,500", (1234.0, 2500.0), "1,234"),
        ("item\tprice\nA\t1,234\nB\t2,5", (1.234, 2.5), None),
        ("item;price\nA;1.234\nB;2.500", (1234.0, 2500.0), "1.234"),
        ("item;price\nA;1.234\nB;2.5", (1.234, 2.5), None),
        ('item,price\nA,"1,250"\nB,"3,125"', (1250.0, 3125.0), "1,250"),
        ("item,price\nA,1.234\nB,2.500", (1.234, 2.5), None),
    ],
)
def test_one_decimal_mark_for_the_whole_table(text: str, numbers: Sequence[float], guess: Optional[str]) -> None:
    read = read_table(text)
    assert read.table.columns[1].numbers(read.table.decimal) == numbers
    assert read.guessed_number == guess


def test_missing_words_count_only_among_numbers() -> None:
    table = read_table("id,x,test\n1,NA,+\n2,-,-\n3,5,-").table
    assert table.columns[1].numbers(POINT) == (None, None, 5.0)
    assert table.columns[2].numbers(POINT) is None
    assert table.columns[2].figures(POINT)["categories"] == {"+": 1, "-": 2}


def test_the_first_row_and_the_headings_change_places() -> None:
    table = with_headings_as_first_row(read_table("a,b\n1,2").table)
    assert [table.headings, *table.rows()] == [["column_1", "column_2"], ["a", "b"], ["1", "2"]]
    back = with_first_row_as_headings(table)
    assert [back.headings, *back.rows()] == [["a", "b"], ["1", "2"]]


@pytest.mark.parametrize("text", ["", "  \n\n", ",,\n,,"])
def test_refuses_a_text_without_cells(text: str) -> None:
    with pytest.raises(ValueError):
        read_table(text)


def test_refuses_too_much() -> None:
    with pytest.raises(ValueError, match="rows"):
        read_table("\n".join(["1"] * (MAX_ROWS + 1)))
    with pytest.raises(ValueError, match="columns"):
        read_table("\t".join(["1"] * (MAX_COLUMNS + 1)))


def test_text_round_trip_keeps_empty_cells() -> None:
    table = table_of(["a", "b"], [["", ""], ["1", ""], ["", ""]])
    assert Table.from_text(table.to_text()).rows() == table.rows()
    empty = table_of(["a"], [])
    assert Table.from_text(empty.to_text()).row_count == 0


def test_headings_become_unique_regardless_of_case() -> None:
    assert unique_headings(["a", "A", "", "a_2"]) == ["a", "A_3", "column_3", "a_2"]


def test_an_edit_shares_the_columns_it_did_not_touch() -> None:
    edited = PEOPLE.with_cells({(0, 2): "21"})
    assert edited.columns[1] is PEOPLE.columns[1]
    assert edited.columns[2].cells[0] == "21"
    assert PEOPLE.columns[2].cells[0] == "20"


@pytest.mark.parametrize(
    ("where", "rows"),
    [
        ("sex = F", [0, 3]),
        ("sex=f", [0, 3]),
        ("sex != F", [1, 2]),
        ("age >= 18", [0, 1, 2]),
        ("age != 20", [1, 2]),
        ('age>=18 and city != "Cluj"', [1, 2]),
        ("city = 'Cluj' and sex = F", [0, 3]),
        ("city = Bosnia and Herzegovina", [1]),
        ("city = Bosnia and Herzegovina and age < 20", [1]),
        ("Height (cm) > 170,2", [1, 2]),
        ("Height (cm) > 170.2", [1, 2]),
        ('"Height (cm)" > 170', [1, 2]),
        ("height_cm > 170", [1, 2]),
        ("where age > 18", [0, 2]),
        ("age > 18 && weight > 70", [2]),
        ("date >= 2024-02", [1, 2, 3]),
        ("date >= 2024-02-02 and date < 2025-01-01", [1, 2]),
    ],
)
def test_conditions_choose_rows(where: str, rows: List[int]) -> None:
    assert rows_where(PEOPLE, where) == rows


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("sex = F or sex = M", "'or' is not possible"),
        ("hight > 3", "no column 'hight'; the columns are 'name'"),
        ("age > 18 and foo = 3", "no column 'foo'"),
        ("sex = X", "its values are 'F', 'M'"),
        ("name > B", "holds text"),
        ("age = old", "holds numbers"),
        ("age", "not a condition"),
        ("age >", "compares with nothing"),
        ('weight = ""', "without a value never fit"),
    ],
)
def test_refused_conditions_say_why(where: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rows_where(PEOPLE, where)


def test_names_that_differ_only_in_case_stay_apart() -> None:
    table = read_table("n,genotype\n1,aa\n2,Aa\n3,AA").table
    assert rows_where(table, "genotype = Aa") == [1]
    with pytest.raises(ValueError, match="no cell"):
        rows_where(table, "genotype = aA")


def _computed(table: Table, expression: str) -> List[Any]:
    cells = compute_column(table, expression).cells
    return [read_number(cell, table.decimal) for cell in cells]


@pytest.mark.parametrize(
    ("expression", "values"),
    [
        ("weight / (Height (cm)/100)^2", [22.4913494810, None, 26.2984878369, 19.53125]),
        ("max(weight) - weight", [16, None, 0, 31]),
        ("age - mean(age)", [-2.66666666667, -4.66666666667, 7.33333333333, None]),
        ("std(age)", [6.42910050733] * 4),
        ("max(age, weight)", [65, None, 81, None]),
        ("mean(age, weight)", [42.5, None, 55.5, None]),
        ("count(weight)", [3, 3, 3, 3]),
        ("log(weight)", [1.81291335664, None, 1.90848501888, 1.69897000434]),
        ("ln(age - 20)", [None, None, 2.30258509299, None]),
        ("height_cm*2", [340, 360, 351, 320]),
        ("2weight", [130, None, 162, 100]),
        ("row", [1, 2, 3, 4]),
    ],
)
def test_computes_a_column(expression: str, values: List[Optional[float]]) -> None:
    assert _computed(PEOPLE, expression) == [None if value is None else pytest.approx(value) for value in values]


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("sum(age*2)", "takes one column"),
        ("city*2", "'city' holds text"),
        ("foo*2", "no column, function or slider; the columns are"),
        ("weight^", "missing after"),
        ("sqrt(-weight)", "no value in any row"),
    ],
)
def test_refused_expressions_say_why(expression: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compute_column(PEOPLE, expression)


def test_names_that_could_be_something_else_need_quotes() -> None:
    table = table_of(["2020", "a-b", "a", "b", "max"], [["5", "9", "4", "3", "2"]])
    assert _computed(table, '"2020"*2') == [10]
    assert _computed(table, '"a-b"') == [9]
    assert _computed(table, "a - b") == [1]
    assert _computed(table, "max + max(a, b)") == [6]
    for expression in ("2020*2", "a-b"):
        with pytest.raises(ValueError, match="in quotes for the column"):
            compute_column(table, expression)


def test_a_bad_cell_is_named() -> None:
    table = read_table("x\n1\n12o\n3\n4").table
    with pytest.raises(ValueError, match="'12o' in row 2"):
        compute_column(table, "x*2")
