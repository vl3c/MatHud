"""Tables of data: reading text, the decimal mark, conditions on rows and computed columns."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import pytest

from server_tests import client_renderer  # noqa: F401  (installs the browser stubs)
from utils.data.cell_numbers import COMMA, POINT, number_text, read_number
from utils.data.column_expression import compute_column
from utils.data.row_filter import rows_where
from utils.data.pasted_table import table_in_pasted_text
from utils.data.table import MAX_COLUMNS, MAX_ROWS, Table, table_of, unique_headings
from utils.data.table_text import (
    read_block,
    read_table,
    with_first_row_as_headings,
    with_headings_as_first_row,
)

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


def test_headings_become_unique() -> None:
    assert unique_headings(["a", "a", "A", "", "a_2"]) == ["a", "a_3", "A", "column_4", "a_2"]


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


@pytest.mark.parametrize(
    "text, heading, values",
    [
        ("Pret\n1.234,50\n999,00\n12,50", "Pret", [1234.5, 999, 12.5]),
        ("Rata\n45,5%\n12,3%\n7,1%", "Rata", [45.5, 12.3, 7.1]),
        ("Pret\n12,50 €\n3,20 €", "Pret", [12.5, 3.2]),
        ("Inaltime\n1,71\nNA\n1,80\n1,65", "Inaltime", [1.71, None, 1.8, 1.65]),
        ("Population\n1,234,567\n2,345,678", "Population", [1234567, 2345678]),
        ("Salary\n12,345.67\n1,200.00", "Salary", [12345.67, 1200]),
        ("999,00\n12,50\n1.234,50", "values", [999, 12.5, 1234.5]),
        ("$1,234\n$950", "values", [1234, 950]),
        ("1,234,567.8\n234,567", "values", [1234567.8, 234567]),
    ],
)
def test_commas_inside_one_column_of_numbers(text: str, heading: str, values: List[Optional[float]]) -> None:
    table = read_table(text).table
    assert table.headings == [heading]
    assert [table.value(row, 0) for row in range(table.row_count)] == values


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Name\nSmith, John\nDoe, Jane", [["Name"], ["Smith, John"], ["Doe, Jane"]]),
        ("x, y\n1,2\n3,4", [["x", "y"], ["1", "2"], ["3", "4"]]),
        ("1,2\n3,4", [["x", "y"], ["1", "2"], ["3", "4"]]),
        ("name, age\nAnn, 3\nBob, 4", [["name", "age"], ["Ann", "3"], ["Bob", "4"]]),
        ("1.5,2\n2.5,3", [["x", "y"], ["1.5", "2"], ["2.5", "3"]]),
        ("1,\n2,3\n4,5", [["x", "y"], ["1", ""], ["2", "3"], ["4", "5"]]),
        ("Sales\nQ1\na,b\n1,2\n3,4", [["a", "b"], ["1", "2"], ["3", "4"]]),
        (
            "Country,2021,2020,2019\nRO,20.1,19.2,18.3",
            [["Country", "2021", "2020", "2019"], ["RO", "20.1", "19.2", "18.3"]],
        ),
        (
            "Ann,1990,2012\nBob,1985,2007",
            [["column_1", "column_2", "column_3"], ["Ann", "1990", "2012"], ["Bob", "1985", "2007"]],
        ),
        ("name,notes\nAnn,tall\tthin", [["name", "notes"], ["Ann", "tall thin"]]),
    ],
)
def test_tells_cells_titles_and_headings_apart(text: str, expected: List[List[str]]) -> None:
    table = read_table(text).table
    assert [table.headings, *table.rows()] == expected
    assert Table.from_text(table.to_text()).rows() == table.rows()


@pytest.mark.parametrize(
    "text, column, values, guess",
    [
        ("Ora\tTemp\n8.30\t21,5\n9.30\t22,1", 1, [21.5, 22.1], None),
        ("Luna\tValoare\n01.2024\t1.234,50\n02.2024\t999,10", 1, [1234.5, 999.1], None),
        ("item;price;stock\nA;12.50;1,250\nB;3.75;1,375", 2, [1250, 1375], "1,250"),
        ("a\tb\n30.5\t1,5\n31.5\t2,5", 1, [1.5, 2.5], "30.5"),
    ],
)
def test_times_and_months_do_not_choose_the_decimal_mark(
    text: str, column: int, values: List[float], guess: Optional[str]
) -> None:
    read = read_table(text)
    assert [read.table.value(row, column) for row in range(2)] == values
    assert read.guessed_number == guess


@pytest.mark.parametrize(
    "cells, where, rows",
    [
        (["A-", "O+", "B+", "A+"], "blood = A+", [3]),
        (["A+", "a +"], "blood = A+", [0]),
        (["Cluj  Napoca", "x"], "blood = cluj napoca", [0]),
    ],
)
def test_values_match_with_their_signs(cells: List[str], where: str, rows: List[int]) -> None:
    assert rows_where(table_of(["blood"], [[cell] for cell in cells]), where) == rows


@pytest.mark.parametrize(
    "cells, where", [(["A-", "O+"], "g = A+"), (["A", "B+"], "g = B"), ([">18", "0-18"], "g = <18")]
)
def test_a_value_that_differs_in_signs_is_refused(cells: List[str], where: str) -> None:
    with pytest.raises(ValueError, match="its values are"):
        rows_where(table_of(["g"], [[cell] for cell in cells]), where)


def test_numbers_with_exponents_are_not_columns() -> None:
    table = table_of(["E", "strain", "E5"], [["210000", "2", "3"], ["70000", "3", "4"]])
    assert _computed(table, "1E-3*strain") == [0.002, 0.003]
    assert _computed(table, "1e5*strain") == [200000, 300000]
    assert _computed(table, "E*strain*1E-6") == [0.42, 0.21]
    assert _computed(table, "2E5") == [200000, 200000]
    assert _computed(table, "E5*2") == [6, 8]
    assert _computed(table, "factorial(strain)") == [2, 6]
    assert _computed(table, "mean([strain, E5])") == [2.5, 3.5]


def test_a_comma_in_a_condition_follows_the_table() -> None:
    table = table_of(["p"], [["1,5"], ["2,5"]], COMMA)
    assert rows_where(table, "p > 1,600") == [1]
    assert rows_where(table, "p > 1.6") == [1]


@pytest.mark.parametrize(
    "text, column, values",
    [
        ("n\tpret\tkg\n1\t12 500,00\t1,250\n2\t8 250,50\t2,500", 1, [12500, 8250.5]),
        ("n\tpret\tkg\n1\t12 500,00\t1,250\n2\t8 250,50\t2,500", 2, [1.25, 2.5]),
        ("n\tc\n1\t1,23E+05\n2\t6,02E+23", 1, [123000, 6.02e23]),
        ("n;v\n1;12'500.50\n2;8'250.00", 1, [12500.5, 8250]),
        ("n;c\n1;1.5E-3\n2;2.5E-3", 1, [0.0015, 0.0025]),
        ("Start;End;Pret\n30.12;31.12;1,5\n28.12;30.12;2,5", 2, [1.5, 2.5]),
        ("item;pret\na;12,50 lei\nb;3 lei", 1, [12.5, 3]),
    ],
)
def test_grouped_numbers_and_exponents_show_the_decimal_mark(text: str, column: int, values: List[float]) -> None:
    table = read_table(text).table
    assert [table.value(row, column) for row in range(2)] == values


@pytest.mark.parametrize(
    "text",
    [
        "Country,2020\nRO,19.2\nDE,83.2",
        "Country,Code,2020\nRO,A1,19.2",
        "Luna;2024\nian;1200",
        "Student,1,2,3\nAnn,5,6,7",
        "Dose,0,10,20\nControl,1.1,1.2,1.3",
        "Name;01.2024;02.2024\nAna;5;6",
    ],
)
def test_years_months_and_steps_name_columns(text: str) -> None:
    read = read_table(text)
    assert read.has_headings
    assert read.table.headings == text.split("\n")[0].replace(";", ",").split(",")


def test_numbers_in_the_first_row_of_data_are_no_headings() -> None:
    for text in ("Ann,5\nBob,6", "Ann,1990\nBob,1985", "Ann,5,6,7\nBob,7,8,9", "A,1200\nB,900", "Ann,\nBob,5\nCid,6"):
        read = read_table(text)
        assert read.table.row_count == len(text.split("\n")) - read.has_headings, text
        assert not read.title
        assert not read.has_headings or text.startswith("Ann,\n"), text


def test_the_first_line_is_trusted_where_the_names_were_asked_for() -> None:
    assert read_table("Dose,5,10\nA,1,2", headings_first=True).table.headings == ["Dose", "5", "10"]
    assert not read_table("1,2\n3,4", headings_first=True).has_headings


def test_a_name_after_a_digit_is_the_column() -> None:
    table = table_of(["k", "h", "pi"], [["10", "1", "2"], ["20", "2", "3"]])
    assert _computed(table, "2k + h") == [21, 42]
    assert _computed(table, "3pi") == [6, 9]
    assert _computed(table, "k - avg(k)") == [-5, 5]


def test_codes_are_shown_as_written() -> None:
    table = table_of(["postcode", "id"], [["010011", "9007199254740993"], ["400001", "12"]])
    assert [table.value(0, 0), table.value(1, 0), table.value(0, 1)] == ["010011", 400001, "9007199254740993"]
    assert rows_where(table, "postcode = 10011") == [0]
    assert rows_where(table, "row > 1 and postcode > 5") == [1]


@pytest.mark.parametrize(
    "text, headings, rows",
    [
        ("1,120,130\n2,125,135\n3,140,150", ["column_1", "column_2", "column_3"], 3),
        ("Umsatz\nMonat;Umsatz, EUR\nJan;1,5\nFeb;2,5", ["Monat", "Umsatz, EUR"], 2),
        ("name,hobbies\nAnn,chess; music\nBob,golf; tennis", ["name", "hobbies"], 2),
        ('question,options\nQ1,"yes; no"\nQ2,"a; b"', ["question", "options"], 2),
        ("id,authors,year\n1,A; B,2020\n2,C; D,2021\n3,E,2022\n4,F; G,2019", ["id", "authors", "year"], 4),
        ("|name|q1|q2|\n|-|:-:|-|\n|Ann|1|2|\n||3|4|", ["name", "q1", "q2"], 2),
        ("```\na,b\n1,2\n```", ["a", "b"], 1),
        ("Results\n\n| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", ["a", "b"], 2),
    ],
)
def test_reads_tables_with_other_things_around(text: str, headings: List[str], rows: int) -> None:
    table = read_table(text).table
    assert table.headings == headings
    assert table.row_count == rows


def test_long_numbers_compare_as_written() -> None:
    table = table_of(["id"], [["202412240000000001"], ["202412240000000002"], ["010011"], ["10011"]])
    assert rows_where(table, "id = 202412240000000002") == [1]
    assert rows_where(table, "id = 010011") == [2]
    assert rows_where(table_of(["month"], [["5"], ["6"]]), "month = 05") == [0]


def test_rows_without_a_value() -> None:
    table = table_of(["name", "x"], [["Ann", "1"], ["", "NA"], ["Cid", ""]])
    assert rows_where(table, "x = null") == [1, 2]
    assert rows_where(table, "x != null") == [0]
    assert rows_where(table, 'name = ""') == [1]
    assert rows_where(table_of(["a"], [["none"], [""]]), "a = none") == [0]


def test_a_word_for_nothing_may_be_a_value() -> None:
    table = table_of(["t"], [["None"], ["Aspirin"], ["None"]])
    assert rows_where(table, "t = none") == [0, 2]
    assert rows_where(table, "t != none") == [1]


def test_conditions_in_brackets_and_years() -> None:
    table = table_of(["age", "sex", "born"], [["19", "F", "2004-05-01"], ["17", "F", "2006-01-31"]])
    assert rows_where(table, "(age > 18) and (sex = F)") == [0]
    assert rows_where(table, "(age < 18 and sex = F)") == [1]
    assert rows_where(table, "born >= 2005") == [1]


def test_names_that_differ_in_case_are_two_columns() -> None:
    table = read_table("t,T\n0,90\n5,70").table
    assert table.headings == ["t", "T"]
    assert _computed(table, "T - t") == [90, 65]
    assert rows_where(table, "T > 80") == [0]
    assert table.with_headings({0: "time"}).with_column("TIME", ["1", "2"]).headings == ["time", "T", "TIME"]


def test_a_square_in_a_name_is_not_ignored() -> None:
    table = table_of(["L", "T²"], [["0.5", "2"], ["1", "4"]])
    with pytest.raises(ValueError, match="no column"):
        compute_column(table, "L/T^2")
    assert _computed(table, "L/T²") == [0.25, 0.25]
    assert _computed(table_of(["Qty*"], [["3"]]), "Qty*2") == [6]


def test_reads_a_block_copied_from_a_spreadsheet() -> None:
    assert read_block("a\tb\r\n1,5\t\r\n") == [["a", "b"], ["1,5", ""]]
    assert read_block("one, two") == [["one, two"]]
    assert read_block("12\n") == [["12"]]
    assert read_block('"two\nlines"\t3') == [["two lines", "3"]]


def test_writes_a_block_over_a_table() -> None:
    table = table_of(["x", "y"], [["1", "2"], ["3", "4"]])
    inside = table.with_block(0, 1, [["a"], ["b"]])
    assert inside.rows() == [["1", "a"], ["3", "b"]]
    over = table.with_block(1, 1, [["a", "b"], ["c"]])
    assert over.headings == ["x", "y", "column_3"]
    assert over.rows() == [["1", "2", ""], ["3", "a", "b"], ["", "c", ""]]
    assert table_of(["x"], []).with_block(0, 0, [["1"]]).rows() == [["1"]]
    with pytest.raises(ValueError, match="columns"):
        table.with_block(0, 0, [["1"] * (MAX_COLUMNS + 1)])


@pytest.mark.parametrize(
    "text",
    [
        "1\n2\n3",
        "height\n170\n180\n175",
        "a,b\nx,1\ny,2\nz,3",
        "name\tsex\theight (cm)\nAnn\tF\t170\nBob\tM\t180\nCid\tM\t\nDee\tF\t160",
        "name\theight\nAnn\t170\nBob\t180\nCid\t175",
        "Results 2024\t\nx\ty\n1\t2\n2\t4\n3\t9",
        "1;2,5\n2;3,5\n3;4,5\n",
        "| x | y |\n|---|---|\n| 1 | 2 |\n| 2 | 4 |\n| 3 | 9 |",
        "Ann, 23\nBob, 25\nCid, 30",
        "year,value\n2020,5\n2021,6\n2022,7",
        "1\t2.5\n2\t3.5\n3\t5.5",
        "Results\nName\tScore\nAnn\t5\nBob\t6\nCid\t7",
    ],
)
def test_takes_a_pasted_table(text: str) -> None:
    assert table_in_pasted_text(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "a,b\n1,2",
        "a, b\nc, d\ne, f",
        "The table shows time and distance.\nt (s)\td (m)\n0\t0\n1\t4.9\n2\t19.6\n3\t44.1\nFind the acceleration.",
        "t,d\n0,0\n1,4.9\n2,19.6\n3,44.1\nFind the acceleration, and predict d at t = 5.",
        "Use this:\n\n| x | y |\n|---|---|\n| 1 | 2 |\n| 2 | 4 |\n| 3 | 9 |",
        "| x | y |\n|---|---|\n| 1 | 2 |\n| 2 | 4 |\n| 3 | 9 |\n\nPlot it.",
        "1.\tSolve x+2=3\n2.\tFind y\n3.\tSketch f",
        "1\tdef f(x):\n2\t    return x\n3\tprint(f(2))",
        "[1, 2, 3]\n[4, 5, 6]\n[7, 8, 9]",
        "(1, 2, 3)\n(4, 5, 6)\n(7, 8, 9)",
        "A = 1, 2\nB = 3, 4\nC = 5, 6",
        "rect(10, 20, 30, 40)\nrect(1, 2, 3, 4)\nrect(5, 6, 7, 8)",
        "What is 2+2?\n3\n4\n5\n6",
        "1, solve for x\n2, solve for y\n3, solve for z",
        "Solve\n1. x+2=3\n2. y=4\n3. z=5",
        "Add these\n3\n4\n5",
        "x^2, 4\nx^3, 8\nx^4, 16",
        "1,\n2,\n3,\n4,",
    ],
)
def test_leaves_pasted_text_alone(text: str) -> None:
    assert table_in_pasted_text(text) is None


def test_conditions_name_what_they_cannot_do() -> None:
    table = read_table("where,weight,height\na,60,170\nb,80,180").table
    assert rows_where(table, "where = b") == [1]
    assert rows_where(table, "where weight = 60") == [0]
    with pytest.raises(ValueError, match="a column is compared with a value only"):
        rows_where(table, "height > weight")
