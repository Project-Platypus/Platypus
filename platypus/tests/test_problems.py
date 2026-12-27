# Copyright 2015-2024 David Hadka
#
# This file is part of Platypus, a Python module for designing and using
# evolutionary algorithms (EAs) and multiobjective evolutionary algorithms
# (MOEAs).
#
# Platypus is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Platypus is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Platypus.  If not, see <http://www.gnu.org/licenses/>.
import importlib
import inspect
import pytest

from ..core import Problem
from ..operators import RandomGenerator
from ..problems import (WFG, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9, ZDT, ZDT4,
                        _b_flat)


def problem_filter(x):
    return inspect.isclass(x) and issubclass(x, Problem) and x not in (Problem, WFG, ZDT)

problem_module = importlib.import_module("platypus.problems")
problems = [v for _, v in inspect.getmembers(problem_module, problem_filter)]

@pytest.mark.parametrize("problem", problems)
def test_problem(problem):
    p = problem()
    s = RandomGenerator().generate(p)
    p.evaluate(s)
    assert all([x is not None for x in s.variables])
    assert all([x is not None for x in s.objectives])
    assert all([x is not None for x in s.constraints])
    assert all([isinstance(x, (int, float)) for x in s.objectives])
    assert all([isinstance(x, (int, float)) for x in s.constraints])

def test_zdt4_bounds():
    bounds = [(t.min_value, t.max_value) for t in ZDT4().types]
    assert bounds == [(0.0, 1.0)] + [(-5.0, 5.0)]*9

@pytest.mark.parametrize("y, expected", [
    (0.0, 0.0), (0.375, 0.4), (0.75, 0.8), (0.8, 0.8), (0.85, 0.8), (0.925, 0.9), (1.0, 1.0)
])
def test_b_flat(y, expected):
    assert _b_flat(y, A=0.8, B=0.75, C=0.85) == pytest.approx(expected)

@pytest.mark.parametrize("nobjs", [2, 3])
@pytest.mark.parametrize("problem", [WFG4, WFG5, WFG6, WFG7, WFG8, WFG9])
def test_wfg_random_is_pareto_optimal(problem, nobjs):
    # the Pareto fronts of WFG4 to WFG9 are ellipsoids with radii 2, 4, 6, ...
    p = problem(nobjs)
    for _ in range(20):
        s = p.random()
        radius = sum([(f / (2.0*(i+1)))**2 for i, f in enumerate(s.objectives)])
        assert radius == pytest.approx(1.0)
