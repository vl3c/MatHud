"""Tests for check_steps on equations and inequalities (utils.cas.relation_checker) in CPython.

relation_steps_harness stands in for math.js. The browser suite (client_tests/
test_relation_steps.py) pins what differs there: math.js's own reading of the steps.
"""

from __future__ import annotations

import math
import random
import unittest
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Sequence

from server_tests.relation_steps_harness import check

TURN = ["0 <= x <= 2*pi"]
DAY = ["0 <= t <= 24"]


class Case(NamedTuple):
    steps: List[str]
    given: Optional[List[str]] = None


RIGHT: List[Case] = [
    Case(["2x+1=5", "2x=4", "x=2"]),
    Case(["(x+1)/3=(x-2)/5", "5(x+1)=3(x-2)", "5x+5=3x-6", "2x=-11", "x=-5.5"]),
    Case(["x^2-5x+6=0", "(x-2)(x-3)=0", "x=2 or x=3"]),
    Case(["x^2+6x+5=0", "(x+3)^2=4", "x+3=±2", "x=-1 or x=-5"]),
    Case(["x^4-4x^2+4=0", "(x^2-2)^2=0", "x^2=2", "x=±sqrt(2)"]),
    Case(["x^2-2x-1=0", "x=(2±sqrt(8))/2", "x=1±sqrt(2)", "x=2.41 or x=-0.41"]),
    Case(["x^3=27", "x=3"]),
    Case(["x/3+x/4=7", "7x/12=7", "x=12"]),
    # double roots, where the sign never changes
    Case(["3x^2-2*sqrt(3)*x+1=0", "(sqrt(3)*x-1)^2=0", "x=1/sqrt(3)"]),
    Case(["e^(2x)-4e^x+4=0", "(e^x-2)^2=0", "x=ln(2)"]),
    Case(["ln(x)^2-2ln(x)+1=0", "(ln(x)-1)^2=0", "x=e"]),
    # exponentials and logarithms
    Case(["2^x=5", "x*ln(2)=ln(5)", "x=ln(5)/ln(2)"]),
    Case(["5000=1000*e^(0.05t)", "5=e^(0.05t)", "ln(5)=0.05t", "t=ln(5)/0.05", "t=32.19"]),
    Case(["ln(A)=20", "A=e^20"]),  # near 5*10^8, beyond the usual grid
    Case(["sqrt(A)=12345.6", "A=152413839.36"]),
    Case(["A=1763491511", "log10(A)=log10(1763491511)"]),
    Case(["ln(x)=13.4", "x=e^13.4"]),
    Case(["ln(x)^2-39ln(x)+374=0", "x=e^17 or x=e^22"]),
    Case(["x-5000sqrt(x)+6000000=0", "x=4000000 or x=9000000"]),
    # solutions and coefficients near 0
    Case(["(4/3)*pi*r^3=1e-15", "r^3=2.39e-16", "r=6.2e-6"]),
    Case(["x^4=8.1e-15", "x=±0.0003"]),
    Case(["(x-20)^10=1", "x=21 or x=19"]),
    # the end of a domain, which no float hits
    Case(["sqrt(x-0.41)<2", "0.41<=x<4.41"]),
    Case(["sqrt(3x-0.7)<3", "0.7/3<=x<9.7/3"]),
    Case(["sqrt(3x+0.9)=0", "x=-0.3"]),
    Case(["ln(3x-0.7)<0", "0.7/3<x<1.7/3"]),
    Case(["ln(x^2-5)<0", "0<x^2-5<1", "5<x^2<6"]),
    Case(["ln(3x-0.6)<=0", "0<3x-0.6<=1", "0.2<x<=1.6/3"]),
    Case(["sqrt(3x-0.15)>0", "x>0.05"]),
    Case(["(2x-5)^(1/3)>0", "2x-5>0", "x>2.5"]),
    Case(["(x-2)^(1/4)=0", "x=2"]),
    Case(["(x^2-9)/sqrt(x-3)<10", "x>3"], ["x<4"]),
    Case(["0.5^(t/5730)=0.2", "t/5730=ln(0.2)/ln(0.5)", "t=5730*ln(0.2)/ln(0.5)"]),
    Case(["5*(1-e^(-t/2e-6))=3", "e^(-t/2e-6)=0.4", "t=-2e-6*ln(0.4)"]),
    Case(["-log10(h)=4.5", "log10(h)=-4.5", "h=10^(-4.5)"]),
    # extraneous roots, dropped again
    Case(["sqrt(x+2)=x", "x+2=x^2", "x=2 or x=-1", "x=2"]),
    Case(["ln(x)+ln(x-1)=ln(2)", "x^2-x-2=0", "x=2 or x=-1", "x=2"]),
    Case(["x/(x-1)=1/(x-1)", "x=1", "no solution"]),
    Case(["|2x-1|=x-5", "2x-1=x-5 or 2x-1=-(x-5)", "x=-4 or x=2", "no solution"]),
    Case(["sqrt(2x+3)-sqrt(x+1)=1", "2x+3=1+2sqrt(x+1)+x+1", "(x+1)^2=4(x+1)", "x=3 or x=-1"]),
    # inequalities
    Case(["5-2x<11", "-2x<6", "x>-3"]),
    Case(["1<2x+1<=5", "0<x<=2"]),
    Case(["x^2 ≥ 4", "x ≤ -2 or x ≥ 2"]),
    Case(["(x+1)/(x-2)>=0", "x<=-1 or x>2"]),
    Case(["0.5^x<8", "x*ln(0.5)<ln(8)", "x>-3"]),
    Case(["|2x+1|<7", "-7<2x+1<7", "-8<2x<6", "-4<x<3"]),
    Case(["(x-1)^2>0", "x!=1"]),
    Case(["sqrt(x)<3", "x<9", "0<=x<9"]),
    Case(["|x|<3", "-3<x and x<3"]),
    # trig, in an interval
    Case(["sin(x)=1/2", "x=pi/6 or x=5pi/6"], TURN),
    Case(["2sin(x)^2-sin(x)-1=0", "(2sin(x)+1)(sin(x)-1)=0", "sin(x)=-1/2 or sin(x)=1"], TURN),
    Case(["9sin(x)^2-6sin(x)+1=0", "(3sin(x)-1)^2=0", "sin(x)=1/3"], TURN),
    Case(["sin(2x)=sin(x)", "sin(x)(2cos(x)-1)=0", "sin(x)=0 or cos(x)=1/2"]),
    Case(["sin(pi*t/12)=1/2", "t=2 or t=10"], DAY),
    Case(["sin(x)=1/2", "x=30°"], ["0<x<pi/2"]),
    # given values and a substitution
    Case(["A=b*h/2", "A=6*4/2", "A=12"], ["b=6", "h=4"]),
    Case(["c^2=a^2+b^2", "c^2=9+16", "c^2=25", "c=5"], ["a=3", "b=4", "c>0"]),
    Case(["x^4-5x^2+4=0", "u^2-5u+4=0", "u=1 or u=4", "x^2=1 or x^2=4", "x=±1 or x=±2"], ["u=x^2"]),
    # rounded numbers
    Case(["1000*1.05^t=2000", "1.05^t=2", "t=ln(2)/ln(1.05)", "t=14.2"]),
    Case(["1/r=1/3+1/7", "1/r=0.476", "r=2.1"]),
    Case(["4/3*pi*r^3=500", "r^3=119.37", "r=4.92"]),
    Case(["3x=2", "x≈1"]),
    Case(["F=m*g", "F=70*9.81", "F=687"], ["m=70", "g=9.81"]),
    # everything or nothing
    Case(["2x+4=2(x+3)", "4=6", "no solution"]),
    Case(["x^2+2x+5=0", "(x+1)^2=-4", "no real solution"]),
    Case(["2(x+3)=2x+6", "all real numbers"]),
    # true on a ray, or everywhere but at a hole
    Case(["|x|=x", "x>=0"]),
    Case(["|x-3|=3-x", "x<=3"]),
    Case(["sqrt(x)*sqrt(x)=x", "x>=0"]),
    Case(["ln(x^2)=2ln(x)", "x>0"]),
    Case(["log(x)=2", "x=100"]),
    Case(["log(x)+log(x-3)=1", "log(x(x-3))=1", "x(x-3)=10", "x=5 or x=-2", "x=5"]),
    Case(["2^x=5", "x*log(2)=log(5)", "x=log(5)/log(2)"]),
    Case(["pH=-log(h)", "log(h)=-pH", "h=10^(-pH)"]),
    Case(["L=10*log(I/I0)", "I=I0*10^(L/10)"]),
    Case(["A=P*(1+r)^t", "t=log(A/P)/log(1+r)"]),  # any base
    Case(["(x^2-1)/(x-1)=x+1", "x!=1"]),
    Case(["1/x-1/(x+1)=1/(x(x+1))", "x!=0 and x!=-1"]),
    # a rounded step on the way, then the answer worked out without rounding
    Case(["3x>10", "x>3.33"]),
    Case(["1/f=1/10+1/15", "1/f=0.167", "f=6"]),
    Case(["1/R=1/100+1/220", "1/R=0.01+0.0045", "1/R=0.0145", "R=68.75"]),
    Case(["A=pi*5^2", "A=3.14*25", "A=78.54"]),
    Case(["x=2/3", "x=0.67", "3x=2"]),
    Case(["e^x=2", "x=0.693147"]),
    Case(["cos(x)=x", "x=0.739085"]),
    # zeros at the end of a number that are rounded places
    Case(["F=70*9.81", "F≈690"]),
    Case(["c=299792458", "c=3*10^8"]),
    Case(["h=10^-7.4", "h=4*10^-8"]),
    Case(["x=37.4", "x≈40"]),
    Case(["3x=8", "x≈3"]),
    Case(["1.5x=2.2", "x=1.5"]),
    # several new numbers, each a rounded part of the step before
    Case(["x^2=12.3^2+15.4^2", "x^2=151+237", "x^2=388", "x=19.7"], ["x>0"]),
    Case(["R=1000/7+1000/3", "R=143+333", "R=476"]),
    Case(["c^2=10^2+14^2-2*10*14*cos(65°)", "c^2=296-118", "c^2=178", "c=13.3"], ["c>0"]),
    Case(["1.05^t=2", "t=0.6931/0.04879", "t=14.2"]),
    Case(["f=3*10^8/(550*10^(-9))", "f=5.5*10^14"]),
    Case(["8.53*(x-4.50)=3.51*(x+8.74)", "8.53*x-38.39=3.51*x+30.68"]),
    Case(["x=sqrt(11.5^2+6.9^2-2*11.5*6.9*cos(69°))", "x=sqrt(180-56.9)", "x=11.1"]),
    # an answer from the number kept in the calculator two rounded steps ago
    Case(["2=2*pi*sqrt(L/9.81)", "0.318=sqrt(L/9.81)", "0.101=L/9.81", "L=0.992"]),
    # angles in degrees
    Case(["tan(A)=3/4", "A=36.87°"], ["0<A<90°"]),
    Case(["cos(x)=0.6", "x≈53° or x≈307°"], ["0<=x<=360°"]),
    # given values that need each other, in any order
    Case(["A=b*h", "A=20"], ["h=5", "b=h-1"]),
    Case(["0x=5", "no solution"]),
]

# (steps, given, the first wrong step, its verdict)
WRONG = [
    (["3x-7=5", "3x=-2", "x=-2/3"], None, 2, "not_equivalent"),
    (["3(x-2)=4x+1", "3x-2=4x+1", "-x=3", "x=-3"], None, 2, "not_equivalent"),
    (["x^2=4x", "x=4"], None, 2, "loses_solutions"),
    (["log10(x)^2-13log10(x)+42=0", "x=10^7"], None, 2, "loses_solutions"),
    (["(x-50)^8=1", "x=50"], None, 2, "not_equivalent"),
    (["ln(3x-0.6)<=0", "0.2<=x<=1.6/3"], None, 2, "gains_solutions"),
    (["x^2=9", "x=3"], None, 2, "loses_solutions"),
    (["sqrt(x^2)=3", "x=3"], None, 2, "loses_solutions"),
    (["x^3=x", "x^2=1", "x=±1"], None, 2, "loses_solutions"),
    (["x^3=27", "x=±3"], None, 2, "gains_solutions"),
    (["sqrt(x+2)=x", "x+2=x^2", "x=2 or x=-1"], None, 2, "gains_solutions"),
    (["sqrt(x+2)=x", "x+2=x^2", "x=2 or x=-1", "x=-1"], None, 4, "loses_solutions"),
    (["sqrt(x)=-3", "x=9"], None, 2, "gains_solutions"),
    (["1/(x-2)+1/(x+2)=4/(x^2-4)", "(x+2)+(x-2)=4", "2x=4", "x=2"], None, 2, "gains_solutions"),
    (["x^2-2x-1=0", "x=(2±sqrt(8))/2", "x=1±2sqrt(2)"], None, 3, "not_equivalent"),
    (["0.5^(t/5730)=0.2", "t/5730=ln(0.5)/ln(0.2)"], None, 2, "not_equivalent"),
    (["5000=1000*e^(0.05t)", "ln(5)=0.05t", "t=0.05*ln(5)"], None, 3, "not_equivalent"),
    (["-2x>6", "x>-3"], None, 2, "not_equivalent"),
    (["0.5^x<8", "x*ln(0.5)<ln(8)", "x<-3"], None, 3, "not_equivalent"),
    (["x^2<9", "x<3"], None, 2, "gains_solutions"),
    (["x^2>9", "x>3 or x>-3"], None, 2, "not_equivalent"),
    (["x^2-x-6>0", "x<=-2 or x>=3"], None, 2, "gains_solutions"),
    (["1/x>2", "1>2x", "x<1/2"], None, 2, "gains_solutions"),
    (["sin(x)=1/2", "x=pi/6"], TURN, 2, "loses_solutions"),
    (["sin(x)cos(x)=cos(x)", "sin(x)=1"], TURN, 2, "loses_solutions"),
    (["2cos(x)+1=0", "x=pi/3 or x=5pi/3"], TURN, 2, "not_equivalent"),
    (["sin(pi*t/12)=1/2", "t=2"], DAY, 2, "loses_solutions"),
    (["A=b*h/2", "A=6*4/2", "A=24"], ["b=6", "h=4"], 3, "not_equivalent"),
    # rounding explains no more than half a unit in the last place
    (["x^2=2", "x=1.42 or x=-1.42"], None, 2, "not_equivalent"),
    (["x^2+3x-7=0", "x≈1.541 or x≈-4.451"], None, 2, "not_equivalent"),
    (["ln(x)=3", "x=3/e"], None, 2, "not_equivalent"),
    (["e^x=3x", "x≈0.619"], None, 2, "loses_solutions"),
    (["3x>10", "x>3.33", "x>100"], None, 3, "loses_solutions"),
    (["x^2<2", "x<1.41"], None, 2, "not_equivalent"),
    (["3x>10", "3.33<x<7"], None, 2, "not_equivalent"),
    (["1/f=1/10+1/15", "1/f=0.167", "f=7"], None, 3, "not_equivalent"),
    # a slip of one in the last digit is no rounding
    (["x+1.5=3.2", "x+2.5=4.3"], None, 2, "not_equivalent"),
    (["3x=400", "3x+120=521"], None, 2, "not_equivalent"),
    (["0.15x+0.2x=7", "0.3x=7"], None, 2, "not_equivalent"),
    (["4x=50", "x=12"], None, 2, "not_equivalent"),
    (["1/f=1/20+1/30", "1/f=0.05+0.037"], None, 2, "not_equivalent"),
    (["x=1/2*sqrt(3)", "x=0.5*1.632"], None, 2, "not_equivalent"),
    (["x=144/7+13/3", "x=20.6+4.4"], None, 2, "not_equivalent"),
    # after ≈ too, a number copied from a step before is not rounded
    (["x^2-6x+4=0", "x=3±sqrt(5)", "x≈3±2.42"], None, 3, "not_equivalent"),
    (["1.05^t=2", "t=ln(2)/ln(1.05)", "t≈0.6936/0.0488"], None, 3, "not_equivalent"),
    (["2^x=63", "x=ln(63)/ln(2)", "x≈4.134/0.693"], None, 3, "not_equivalent"),
    (["(x-3)^2=11", "x-3≈±3.0"], None, 2, "not_equivalent"),
    (["pi*5^2*x=500", "75.8*x≈500"], None, 2, "not_equivalent"),
    (["tan(A)=3/4", "A=36.78°"], ["0<A<90°"], 2, "not_equivalent"),
    (["tan(A)=3/4", "A≈38°"], ["0<A<90°"], 2, "not_equivalent"),
    (["x=6.8*1.6+3.4/2", "x=10.87+1.7"], None, 2, "not_equivalent"),
    (["x=12^2+13^2+14^2", "x=144+169+197"], None, 2, "not_equivalent"),
    # numbers far from 1
    (["5*(1-e^(-t/2e-6))=3", "e^(-t/2e-6)=0.6"], None, 2, "not_equivalent"),
    (["6.63e-34*f=3.315e-19", "6.63e-34*f=6.63e-19"], None, 2, "not_equivalent"),
    (["d/3e8=1.28", "d=3e8/1.28"], None, 2, "not_equivalent"),
]

# A convention or a spelling explains the difference: (steps, given, what the reason says)
UNDECIDED = [
    (["log(x)=2", "x=e^2"], None, "write ln(...)"),
    (["2log(x)=4", "x=e^2"], None, "write ln(...)"),
    (["log|x|=2", "x=e^2 or x=-e^2"], None, "write ln(...)"),
    (["e^x=5", "x=log(5)"], None, "write ln(...)"),
    (["A=P*e^(r*t)", "t=log(A/P)/r"], None, "write ln(...)"),
    (["pH=-log(h)", "h=e^(-pH)"], None, "write ln(...)"),
    (["x^(2/3)=4", "x=±8"], None, "write cbrt(x)"),
    (["x^3=-8", "x=(-8)^(1/3)"], None, "write cbrt(...)"),
    (["x^2+x+1=0", "x=(-1±sqrt(-3))/2"], None, "is not a real number"),
    (["tan(x)=3/4", "x=atan(3/4)"], None, "['0 < x < pi/2'] for an acute angle"),
    (["sin(pi*t/12)=1/2", "t=2"], None, "['0 <= t <= 24']"),
    (["sin(x)=1/2", "x=30"], ["0<x<90"], "write 30°"),
    (["h=50*tan(35)", "h=35.0"], None, "write 35°"),
    (["3x=2", "x=0.66"], None, "round to the nearest digit"),
    (["2x=295", "x=147"], None, "round to the nearest digit"),
    (["x=6170", "x=6200"], None, "6200 looks like 6170 rounded; if it is, write ≈"),
    (["x=250/7", "x=36"], None, "if it is, write ≈"),
    (["sin(A)=0.6", "A=37°"], ["0<A<90°"], "if it is, write ≈"),
    (["3x=357.6", "x=119.2", "x=120"], None, "120 looks like 119.2 rounded; if it is, write ≈"),
    (["x/7=-5.1", "x=-36"], None, "if it is, write ≈"),
    (["F=3.5*9.81+5.2*6.1", "F=34+32"], None, "if it is, write ≈"),
    (["3^n=24", "n*ln(3)=ln(24)", "1.098*n=3.178"], None, "if it is, write ≈"),
    (["2.3x+4.7=9.1x-3.3", "8.1=6.8x"], None, "if it is, write ≈"),
    (["x+2.2=4.8", "0.5x+1.1=2.3"], None, "if it is, write ≈"),
    (["log(x)+log(x-3)=1", "log(x(x-3))=1", "x(x-3)=e"], None, "write ln(...)"),
    (["sinx=1/2", "x=pi/6"], None, "write sin(x)"),
    (["1/2x=3", "x=1/6"], None, "ambiguous"),
    (["sin(x)=1/2", "x=pi/6+2*pi*n"], None, "n is not in the steps before"),
]

# The call is refused: (steps, given, message)
REFUSED = [
    (["E=2*3", "E=7"], None, "E is read as the number e"),
    (["x^2=-1", "x=i"], None, "i is the imaginary unit"),
    (["x=2", "x=2, x=3"], None, "not with commas"),
    (["x^2=4", "x=2 or 3"], None, "write each one in full"),
    (["x^2-5x+6=0", "x=2 and x=3"], None, "write alternatives with 'or'"),
    (["x^2=4", "x=+-2"], None, "write ± for both signs"),
    (["x=6/2=3", "x=3"], None, "one equation per step"),
    (["x^2-4", "x=2"], None, "step 1 (x^2-4) is an expression"),
    (["x^2-5x+6=0", "D=25-24", "x=(5±1)/2"], None, "leave side computations out of steps"),
    (["x^2-5x+6=0", "x_1=2 or x_2=3"], None, "write x = ... or x = ..."),
    (["log_2(x)=3", "x=8"], None, "write log(x, 2)"),
    (["lg(x)=3", "x=1000"], None, "write log10(...)"),
    (["foo(x)=3", "x=3"], None, "foo is no function known here"),
    (["[x+1]*2=6", "x=2"], None, "write ( and )"),
    (["x+20%x=60", "x=50"], None, "write 20% as 0.2"),
    (["e=1.6e-19", "e=1.6e-19"], None, "e is read as the number e"),
    (["x=k", "x=2"], ["k=2", "k=3"], "two values for k"),
    (["x=a", "x=2"], ["a=b+1", "b=a-1"], "by itself"),
    (["x+1", "1+x"], ["x>0"], "given goes with equations"),
    (["x=1", "x=1"], "x>0", "given must be a list"),
    (["x=1", "x=1"], ["x"], "is no fact"),
    (["x=1", "x=1"], ["x>0 and x<0"], "no x satisfies the conditions"),
]


def _checked(steps: Sequence[str], given: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    result = check(steps, given)
    assert isinstance(result, dict), result
    return result


class TestVerdicts(unittest.TestCase):
    def test_right_derivations(self) -> None:
        for steps, given in RIGHT:
            with self.subTest(steps=steps):
                result = _checked(steps, given)
                self.assertEqual((result["verdict"], result["first_wrong_step"]), ("equivalent", None), result)

    def test_wrong_derivations(self) -> None:
        for steps, given, number, verdict in WRONG:
            with self.subTest(steps=steps):
                result = _checked(steps, given)
                self.assertEqual(result["verdict"], "not_equivalent", result)
                self.assertEqual(result["first_wrong_step"], number)
                self.assertEqual(result["steps"][number - 2]["verdict"], verdict)

    def test_a_convention_is_no_mistake(self) -> None:
        for steps, given, reason in UNDECIDED:
            with self.subTest(steps=steps):
                result = _checked(steps, given)
                self.assertEqual((result["verdict"], result["first_wrong_step"]), ("undecided", None), result)
                self.assertIn(reason, result["summary"])

    def test_refusals(self) -> None:
        for steps, given, message in REFUSED:
            with self.subTest(steps=steps, given=given):
                result = check(steps, given)
                self.assertIsInstance(result, str)
                self.assertTrue(result.startswith("Error: "), result)
                self.assertIn(message, result)

    def test_later_steps_are_judged_after_a_wrong_one(self) -> None:
        result = _checked(["2x+1=5", "2x=6", "x=3"])
        self.assertEqual([step["verdict"] for step in result["steps"]], ["not_equivalent", "equivalent"])
        self.assertEqual(result["first_wrong_step"], 2)


class TestText(unittest.TestCase):
    def test_a_lost_root_is_named(self) -> None:
        result = _checked(["x^2 = 4x", "x = 4"])
        self.assertEqual(result["solutions"], "x = 0 or x = 4")
        self.assertEqual(
            result["steps"],
            [
                {
                    "step": 2,
                    "verdict": "loses_solutions",
                    "method": "numeric",
                    "reason": "x = 0 solves step 1 but not step 2; dividing by something that can be 0, or keeping "
                    "only one of several roots, loses solutions",
                    "lost": "x = 0",
                }
            ],
        )

    def test_an_extraneous_root_shows_both_sides(self) -> None:
        result = _checked(["sqrt(x+2) = x", "x+2 = x^2", "x = 2 or x = -1", "x = 2"])
        self.assertIn("(there sqrt(x+2) = 1 and x = -1)", result["steps"][0]["reason"])
        self.assertEqual(result["steps"][2]["note"], "drops x = -1, which does not solve step 1")
        self.assertTrue(result["summary"].endswith("The last step has exactly the solutions of step 1."))

    def test_an_undefined_side_is_named(self) -> None:
        result = _checked(["x/(x-1) = 1/(x-1)", "x = 1"])
        self.assertIn("(where x/(x-1) is undefined)", result["steps"][0]["reason"])
        self.assertIn("The last step still has x = 1", result["summary"])

    def test_a_lost_root_is_told_from_a_rounded_one(self) -> None:
        self.assertEqual(_checked(["e^x = 3x", "x ≈ 0.619"])["steps"][0]["lost"], "x = 1.51213")

    def test_the_sign_not_turned(self) -> None:
        result = _checked(["-2x > 6", "x > -3"])
        self.assertIn("a negative number turns the inequality sign", result["summary"])
        self.assertNotIn("turns the inequality sign", _checked(["x^2 < 9", "x < 3"])["summary"])

    def test_solutions_are_exact_where_they_can_be(self) -> None:
        for steps, given, solutions in (
            (["x^2 = 2", "x = ±sqrt(2)"], None, "x = -sqrt(2) or x = +sqrt(2)"),
            (["1.5x = 4.2", "x = 2.8"], None, "x = 2.8"),
            (["3x = 1", "x = 1/3"], None, "x = 1/3"),
            (["sin(x) = 1/2", "2sin(x) = 1"], TURN, "x = pi/6 or x = 5*pi/6 (under the given conditions)"),
            (["x + 1 = x", "1 = 0"], None, "no real solution"),
            (["x^2 - 4 < 0", "-2 < x < 2"], None, "-2 < x < 2"),
        ):
            with self.subTest(steps=steps):
                self.assertEqual(_checked(steps, given)["solutions"], solutions)

    def test_rounding_is_noted(self) -> None:
        result = _checked(["3x = 2", "x = 0.67"])
        self.assertEqual(result["steps"][0]["note"], "the numbers are rounded (0.666667 is written as 0.67)")

    def test_a_step_back_to_unrounded_numbers_is_noted(self) -> None:
        result = _checked(["x = 2/3", "x = 0.67", "3x = 2"])
        self.assertEqual(result["steps"][1]["note"], "it is right with unrounded numbers")

    def test_very_small_and_large_numbers_are_written_out(self) -> None:
        self.assertIn("W = 3.3e-18 solves", _checked(["W = 6.63e-34*5e14", "W = 3.3e-18"])["summary"])
        self.assertIn("x = 1.2e23 solves", _checked(["x = 6.02e23*2", "x = 1.2e23"])["summary"])

    def test_a_periodic_equation_says_where_it_was_compared(self) -> None:
        result = _checked(["2cos(x) + 1 = 0", "cos(x) = -1/2"])
        self.assertEqual(result["notes"], ["Trig equations were compared on [-2*pi, 2*pi]."])


class TestConstantParts(unittest.TestCase):
    def test_sums_and_products_of_the_constants(self) -> None:
        from server_tests.real_sets_harness import ast_tree
        from utils.cas.constant_parts import constant_parts, roots_and_logs

        found = constant_parts(ast_tree("0.5*1200*x^2 - 3/4"))
        for value in (0.5, 1200.0, 600.0, 3.0, 0.75):
            self.assertIn(value, found)
        self.assertNotIn(450.0, found)
        self.assertIn(5.0, constant_parts(ast_tree("x + 7 - 2")))
        self.assertIn(3.0, roots_and_logs({9.0}))


class TestBreakpoints(unittest.TestCase):
    def test_infinity_is_near_no_number(self) -> None:
        from utils.cas.relation_readings import same_breakpoint

        self.assertFalse(same_breakpoint(math.inf, 3.33))
        self.assertFalse(same_breakpoint(-math.inf, math.inf))
        self.assertTrue(same_breakpoint(math.inf, math.inf))
        self.assertTrue(same_breakpoint(1.0, 1.0 + 1e-9))


def _nonzero(rng: random.Random, low: int, high: int) -> int:
    return rng.choice([value for value in range(low, high + 1) if value])


def _signed(value: int) -> str:
    return f"+{value}" if value >= 0 else str(value)


def _families(rng: random.Random) -> Iterator[Any]:
    """(right derivation, wrong derivation, given) for one draw of the numbers."""
    a, b = _nonzero(rng, -6, 6), _nonzero(rng, -9, 9)
    p, q, s = rng.randint(2, 9), rng.randint(2, 40), 1
    square = f"x^2{_signed(2 * a)}x{_signed(a * a - q)}=0"
    yield (
        [square, f"(x{_signed(a)})^2={q}", f"x{_signed(a)}=±sqrt({q})", f"x={-a}±sqrt({q})"],
        [square, f"(x{_signed(a)})^2={q}", f"x{_signed(a)}=sqrt({q})"],
        None,
    )
    quadratic, root = f"{p}x^2{_signed(b)}x-{q}=0", f"sqrt({b * b + 4 * p * q})"
    yield [quadratic, f"x=({-b}±{root})/(2*{p})"], [quadratic, f"x=({b}±{root})/(2*{p})"], None
    growth = f"{p}*2^(x/{q})={q * 7}"
    yield (
        [growth, f"2^(x/{q})={q * 7}/{p}", f"x={q}*ln({q * 7}/{p})/ln(2)"],
        [growth, f"2^(x/{q})={q * 7}/{p}", f"x={q}*ln({q * 7}/{p})"],
        None,
    )
    hidden = f"e^(2x)-{p + q}*e^x+{p * q}=0"
    yield [hidden, f"e^x={p} or e^x={q}", f"x=ln({p}) or x=ln({q})"], [hidden, f"e^x={p + q}"], None
    logs = f"ln(x)+ln(x+{p})=ln({q})"
    yield [logs, f"ln(x^2+{p}x)=ln({q})", f"x=(-{p}+sqrt({p * p + 4 * q}))/2"], [logs, f"2x+{p}={q}"], None
    yield (
        [f"{p}*sin(x)={s}", f"sin(x)={s}/{p}", f"x=asin({s}/{p}) or x=pi-asin({s}/{p})"],
        [f"{p}*sin(x)={s}", f"x=asin({s}/{p})"],
        TURN,
    )
    radical = f"sqrt(x+{q})=x-{p}"
    top, disc = 2 * p + 1, (2 * p + 1) ** 2 - 4 * (p * p - q)
    yield (
        [radical, f"x+{q}=(x-{p})^2", f"x=({top}±sqrt({disc}))/2", f"x=({top}+sqrt({disc}))/2"],
        [radical, f"x+{q}=x^2-{p * p}"],
        None,
    )
    rational = f"{p}/x+{q}/(x+1)=1"
    yield (
        [rational, f"{p}(x+1)+{q}x=x(x+1)", f"x=({p + q - 1}±sqrt({(1 - p - q) ** 2 + 4 * p}))/2"],
        [rational, f"{p}+{q}=x+x+1"],
        None,
    )
    between = f"(x-{p})^2<{q}"
    yield [between, f"{p}-sqrt({q})<x<{p}+sqrt({q})"], [between, f"x-{p}<sqrt({q})"], None
    size = f"|{p}x-{q}|=x+{q}"
    yield [size, f"{p}x-{q}=x+{q} or {p}x-{q}=-x-{q}", f"x={2 * q}/{p - 1} or x=0"], [size, f"{p}x-{q}=x+{q}"], None


class TestGeneratedDerivations(unittest.TestCase):
    """The same kinds of solution with other numbers."""

    def test_families(self) -> None:
        rng = random.Random(7)
        for _ in range(12):
            for right, wrong, given in _families(rng):
                with self.subTest(right=right):
                    self.assertEqual(_checked(right, given)["verdict"], "equivalent")
                with self.subTest(wrong=wrong):
                    self.assertEqual(_checked(wrong, given)["verdict"], "not_equivalent")


if __name__ == "__main__":
    unittest.main()
