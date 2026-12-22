from __future__ import annotations

import unittest
from typing import Any, List

from name_generator.drawable import DrawableNameGenerator
from .simple_mock import SimpleMock


class TestDrawableNameGenerator(unittest.TestCase):
    def setUp(self) -> None:
        self.canvas: Any = SimpleMock()
        # Ensure canvas has the get_drawables_by_class_name method from the start
        self.get_drawables_mock = SimpleMock(return_value=[])
        setattr(self.canvas, "get_drawables_by_class_name", self.get_drawables_mock)
        self.generator = DrawableNameGenerator(self.canvas)

    def test_get_drawable_names(self) -> None:
        # Here, get_drawables_by_class_name is expected to be a callable that returns a list of mocks when called
        set_drawables = SimpleMock(return_value=[SimpleMock(name="Point1"), SimpleMock(name="Point2")])
        setattr(self.canvas, "get_drawables_by_class_name", set_drawables)
        result = self.generator.get_drawable_names("Point")
        self.assertEqual(result, ["Point1", "Point2"])

    def test_filter_string(self) -> None:
        # Test with a string that contains letters, digits, apostrophes, and parentheses
        result = self.generator.filter_string("Test(123)'")
        self.assertEqual(result, "Test(123)'")
        # Test with a string that contains special characters
        result = self.generator.filter_string("Hello, World!")
        self.assertEqual(result, "HelloWorld")
        # Test with a string that contains whitespace
        result = self.generator.filter_string("Hello World")
        self.assertEqual(result, "HelloWorld")
        # Test with a string that contains only disallowed characters
        result = self.generator.filter_string("!@#$%^&*")
        self.assertEqual(result, "")
        # Test with an empty string
        result = self.generator.filter_string("")
        self.assertEqual(result, "")

    def test_split_point_names_basic(self) -> None:
        result = self.generator.split_point_names("A'B'CD", 4)
        self.assertEqual(result, ["A'", "B'", "C", "D"])

    def test_split_point_names_empty(self) -> None:
        # Test with empty expression
        result = self.generator.split_point_names("", 3)
        self.assertEqual(result, ["", "", ""])

        # Test with None expression
        result = self.generator.split_point_names(None, 2)
        self.assertEqual(result, ["", ""])

    def test_split_point_names_with_special_chars(self) -> None:
        # Test with expression containing special characters
        result = self.generator.split_point_names("A@B#C", 3)
        self.assertEqual(result, ["A", "B", "C"])

    def test_split_point_names_with_repeated_calls(self) -> None:
        # First call should return first n letters
        result1 = self.generator.split_point_names("ABCDE", 2)
        self.assertEqual(result1, ["A", "B"])

        # Second call with same expression should return next n letters
        result2 = self.generator.split_point_names("ABCDE", 2)
        self.assertEqual(result2, ["C", "D"])

        # Third call with same expression should return remaining letters and empty strings if needed
        result3 = self.generator.split_point_names("ABCDE", 2)
        self.assertEqual(result3, ["E", ""])

    def test_generate_unique_point_name(self) -> None:
        self.get_drawables_mock = SimpleMock(return_value=[])
        setattr(self.canvas, "get_drawables_by_class_name", self.get_drawables_mock)
        point_names = []
        for _ in range(52):
            new_name = self.generator._generate_unique_point_name()
            point_names.append(new_name)
            # Update the return_value of get_drawables_by_class_name with each new name
            self.get_drawables_mock.return_value.append(SimpleMock(name=new_name))
        # The next point name should be 'A'' (A with two apostrophes)
        result = self.generator._generate_unique_point_name()
        self.assertEqual(result, "A''")

    def test_generate_point_name(self) -> None:
        setattr(
            self.canvas,
            "get_drawables_by_class_name",
            SimpleMock(return_value=[SimpleMock(name="A")]),
        )
        result = self.generator.generate_point_name(None)
        self.assertEqual(result, "B")

    def test_generate_point_name_with_preferred_name(self) -> None:
        setattr(
            self.canvas,
            "get_drawables_by_class_name",
            SimpleMock(return_value=[SimpleMock(name="A")]),
        )
        result = self.generator.generate_point_name("B")
        self.assertEqual(result, "B")

    def test_generate_point_name_with_used_preferred_name(self) -> None:
        setattr(
            self.canvas,
            "get_drawables_by_class_name",
            SimpleMock(return_value=[SimpleMock(name="A"), SimpleMock(name="B")]),
        )
        result = self.generator.generate_point_name("B")
        self.assertNotEqual(result, "B")

    def test_generate_point_name_with_complex_preferred_name(self) -> None:
        # When we pass "AB'C" as preferred_name, and 'A' is already used,
        # the code should attempt to generate 'A'' (A with an apostrophe)
        # rather than moving to next letter 'B''
        setattr(
            self.canvas,
            "get_drawables_by_class_name",
            SimpleMock(return_value=[SimpleMock(name="A"), SimpleMock(name="B'")]),
        )

        # Reset the dictionary for a clean test
        self.generator.used_letters_from_names = {}

        result = self.generator.generate_point_name("AB'C")
        # The algorithm tries A first, but it's taken
        # So it adds an apostrophe to get A', which is not taken
        self.assertEqual(result, "A'")  # Should return A', not C

    def _generate_points_with_preferred(self, count: int, preferred_template: str) -> List[str]:
        existing: List[Any] = []
        setattr(self.canvas, "get_drawables_by_class_name", SimpleMock(return_value=existing))
        self.generator.reset_state()
        names: List[str] = []
        for i in range(count):
            name = self.generator.generate_point_name(preferred_template.format(i=i))
            names.append(name)
            existing.append(SimpleMock(name=name))
        return names

    def test_generate_point_name_preferred_regression_names_unique(self) -> None:
        # fit_regression asks for "<fn>_pt<i>" names; 30 points used to collapse onto a bare "F".
        names = self._generate_points_with_preferred(30, "f1_pt{i}")
        self.assertEqual(len(names), len(set(names)), f"Duplicate names generated: {names}")

    def test_generate_point_name_sixty_preferred_names_unique(self) -> None:
        names = self._generate_points_with_preferred(60, "f1_pt{i}")
        self.assertEqual(len(names), len(set(names)), f"Duplicate names generated: {names}")
        self.assertTrue(all(names))

    def test_generate_point_name_same_preferred_letter_never_duplicates(self) -> None:
        names = self._generate_points_with_preferred(60, "A")
        self.assertEqual(len(names), len(set(names)), f"Duplicate names generated: {names}")

    def test_increment_function_name(self) -> None:
        # Test with a function name that ends with a number
        result = self.generator._increment_function_name("f4")
        self.assertEqual(result, "f5")
        # Test with a function name that does not end with a number
        result = self.generator._increment_function_name("f")
        self.assertEqual(result, "f1")
        # Test with a function name that ends with a large number
        result = self.generator._increment_function_name("f99")
        self.assertEqual(result, "f100")
        # Test with a function name that ends with a number and has other numbers in it
        result = self.generator._increment_function_name("f4f4")
        self.assertEqual(result, "f4f5")
        # Test with a function name that does not end with a number and has other numbers in it
        result = self.generator._increment_function_name("f4f")
        self.assertEqual(result, "f4f1")

    def test_generate_unique_function_name(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(return_value=[])
        function_names = []
        for _ in range(42):
            new_name = self.generator._generate_unique_function_name()
            function_names.append(new_name)
            # Update the return_value of get_drawables_by_class_name with each new name
            self.canvas.get_drawables_by_class_name.return_value.append(SimpleMock(name=new_name))
        # The next function name should be 'r1'
        result = self.generator._generate_unique_function_name()
        self.assertEqual(result, "v1")

    def test_generate_function_name(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(return_value=[SimpleMock(name="f"), SimpleMock(name="f1")])
        result = self.generator.generate_function_name(None)
        self.assertEqual(result, "g")

    def test_generate_function_name_with_preferred_name(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(return_value=[SimpleMock(name="f1")])
        result = self.generator.generate_function_name("f2")
        self.assertEqual(result, "f2")

    def test_generate_function_name_with_used_preferred_name(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(
            return_value=[SimpleMock(name="f1"), SimpleMock(name="f2")]
        )
        result = self.generator.generate_function_name("f2")
        self.assertEqual(result, "f3")

    def test_generate_function_name_with_preferred_name_and_parentheses(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(return_value=[SimpleMock(name="f1")])
        result = self.generator.generate_function_name("f2(x)")
        self.assertEqual(result, "f2")

    def test_generate_function_name_with_used_preferred_name_and_parentheses(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(
            return_value=[SimpleMock(name="f1"), SimpleMock(name="f2")]
        )
        result = self.generator.generate_function_name("f2(x)")
        self.assertEqual(result, "f3")

    def test_generate_function_name_with_complex_expression(self) -> None:
        self.canvas.get_drawables_by_class_name = SimpleMock(
            return_value=[SimpleMock(name="f1"), SimpleMock(name="f2")]
        )
        result = self.generator.generate_function_name("g(x) = sin(x)")
        self.assertEqual(result, "g")

    # -------------------------------------------------------------------------
    # Arc Name Generation Tests
    # -------------------------------------------------------------------------

    def test_extract_point_names_from_arc_name_simple(self) -> None:
        """Test extracting point names from simple arc name suggestions."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("AB")
        self.assertEqual(p1, "A")
        self.assertEqual(p2, "B")

    def test_extract_point_names_from_arc_name_with_primes(self) -> None:
        """Test extracting point names with prime symbols."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("A'B''")
        self.assertEqual(p1, "A'")
        self.assertEqual(p2, "B''")

    def test_extract_point_names_from_arc_name_with_prefix(self) -> None:
        """Test extracting point names when arc prefix is present."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("ArcMin_CD")
        self.assertEqual(p1, "C")
        self.assertEqual(p2, "D")

        p1, p2 = self.generator.extract_point_names_from_arc_name("ArcMaj_E'F''")
        self.assertEqual(p1, "E'")
        self.assertEqual(p2, "F''")

        p1, p2 = self.generator.extract_point_names_from_arc_name("arc_XY")
        self.assertEqual(p1, "X")
        self.assertEqual(p2, "Y")

    def test_extract_point_names_from_arc_name_prefix_only(self) -> None:
        """Test extracting from names that are just prefixes with nothing after."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("ArcMajor")
        self.assertIsNone(p1)
        self.assertIsNone(p2)

        p1, p2 = self.generator.extract_point_names_from_arc_name("ArcMinor")
        self.assertIsNone(p1)
        self.assertIsNone(p2)

    def test_extract_point_names_from_arc_name_empty(self) -> None:
        """Test extracting from empty or None arc names."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("")
        self.assertIsNone(p1)
        self.assertIsNone(p2)

        p1, p2 = self.generator.extract_point_names_from_arc_name(None)
        self.assertIsNone(p1)
        self.assertIsNone(p2)

    def test_extract_point_names_from_arc_name_complex(self) -> None:
        """Test extracting point names from complex expressions."""
        p1, p2 = self.generator.extract_point_names_from_arc_name("A''E'")
        self.assertEqual(p1, "A''")
        self.assertEqual(p2, "E'")

    def test_generate_arc_name_minor(self) -> None:
        """Test generating minor arc names."""
        result = self.generator.generate_arc_name(None, "A", "B", False, set())
        self.assertEqual(result, "ArcMin_AB")

    def test_generate_arc_name_major(self) -> None:
        """Test generating major arc names."""
        result = self.generator.generate_arc_name(None, "A", "B", True, set())
        self.assertEqual(result, "ArcMaj_AB")

    def test_generate_arc_name_with_primes(self) -> None:
        """Test generating arc names with prime symbols in point names."""
        result = self.generator.generate_arc_name(None, "A'", "B''", False, set())
        self.assertEqual(result, "ArcMin_A'B''")

        result = self.generator.generate_arc_name(None, "C''", "D'''", True, set())
        self.assertEqual(result, "ArcMaj_C''D'''")

    def test_generate_arc_name_avoids_collision(self) -> None:
        """Test that arc name generation avoids existing names."""
        existing = {"ArcMin_AB"}
        result = self.generator.generate_arc_name(None, "A", "B", False, existing)
        self.assertEqual(result, "ArcMin_AB_1")

        existing = {"ArcMin_AB", "ArcMin_AB_1"}
        result = self.generator.generate_arc_name(None, "A", "B", False, existing)
        self.assertEqual(result, "ArcMin_AB_2")

    def test_generate_arc_name_uses_proposed_with_prefix(self) -> None:
        """Test that proposed name with proper prefix is used directly."""
        result = self.generator.generate_arc_name("ArcMaj_CustomName", "A", "B", True, set())
        self.assertEqual(result, "ArcMaj_CustomName")

        result = self.generator.generate_arc_name("ArcMin_XY", "A", "B", False, set())
        self.assertEqual(result, "ArcMin_XY")

    def test_generate_arc_name_extracts_from_proposed(self) -> None:
        """Test that point names are extracted from proposed name."""
        # "arc_XY" strips prefix, extracts X and Y
        result = self.generator.generate_arc_name("arc_XY", "C", "D", False, set())
        self.assertEqual(result, "ArcMin_XY")

        # "ArcMaj_PQ" strips prefix, extracts P and Q
        result = self.generator.generate_arc_name("ArcMaj_PQ", "C", "D", True, set())
        self.assertEqual(result, "ArcMaj_PQ")

    def test_generate_arc_name_fallback_when_prefix_only(self) -> None:
        """Test fallback to point names when proposed name has nothing after prefix."""
        # "ArcMajor" strips to empty, falls back to provided point names
        result = self.generator.generate_arc_name("ArcMajor", "C", "D", True, set())
        self.assertEqual(result, "ArcMaj_CD")

        # "ArcMinor" strips to empty, falls back to provided point names
        result = self.generator.generate_arc_name("ArcMinor", "E", "F", False, set())
        self.assertEqual(result, "ArcMin_EF")

    def test_generate_arc_name_proposed_with_collision(self) -> None:
        """Test proposed name with collision gets suffix."""
        existing = {"ArcMaj_AB"}
        result = self.generator.generate_arc_name("ArcMaj_AB", "A", "B", True, existing)
        self.assertEqual(result, "ArcMaj_AB_1")
