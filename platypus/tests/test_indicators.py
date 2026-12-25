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
import math
import pytest

from .._math import POSITIVE_INFINITY
from ..core import Direction, Problem, Solution
from ..indicators import (EpsilonIndicator, GenerationalDistance, Hypervolume,
                          InvertedGenerationalDistance, Spacing)
from ._utils import createSolution


@pytest.fixture
def reference_set():
    return [createSolution(0, 1), createSolution(1, 0)]

def test_gd(reference_set):
    gd = GenerationalDistance(reference_set)

    set = []
    assert POSITIVE_INFINITY == gd(set)

    set = [createSolution(0.0, 1.0)]
    assert 0.0 == gd(set)

    set = [createSolution(0.0, 1.0), createSolution(1.0, 0.0)]
    assert 0.0 == gd(set)

    set = [createSolution(2.0, 2.0)]
    assert math.sqrt(5.0) == gd(set)

    set = [createSolution(0.5, 0.0), createSolution(0.0, 0.5)]
    assert math.sqrt(0.5)/2.0 == gd(set)

def test_igd(reference_set):
    igd = InvertedGenerationalDistance(reference_set)

    set = []
    assert POSITIVE_INFINITY == igd(set)

    set = [createSolution(0.0, 1.0)]
    assert math.sqrt(2.0)/2.0 == igd(set)

    set = [createSolution(0.0, 1.0), createSolution(1.0, 0.0)]
    assert 0.0 == igd(set)

    set = [createSolution(2.0, 2.0)]
    assert 2.0*math.sqrt(5.0)/2.0 == igd(set)

def test_eps(reference_set):
    ei = EpsilonIndicator(reference_set)

    set = []
    assert POSITIVE_INFINITY == ei(set)

    set = [createSolution(0.0, 1.0)]
    assert 1.0 == ei(set)

    set = [createSolution(0.0, 1.0), createSolution(1.0, 0.0)]
    assert 0.0 == ei(set)

    set = [createSolution(2.0, 2.0)]
    assert 2.0 == ei(set)

def test_spacing():
    sp = Spacing()

    set = []
    assert 0.0 == sp(set)

    set = [createSolution(0.5, 0.5)]
    assert 0.0 == sp(set)

    set = [createSolution(0.0, 1.0), createSolution(1.0, 0.0)]
    assert 0.0 == sp(set)

    set = [createSolution(0.0, 1.0), createSolution(0.5, 0.5), createSolution(1.0, 0.0)]
    assert 0.0 == sp(set)

    set = [createSolution(0.0, 1.0), createSolution(0.25, 0.75), createSolution(1.0, 0.0)]
    assert sp(set) > 0.0

def test_hyp(reference_set):
    hyp = Hypervolume(reference_set)

    set = []
    assert 0.0 == hyp(set)

    set = [createSolution(0.5, 0.5)]
    assert 0.25 == hyp(set)

    set = [createSolution(0.0, 0.0)]
    assert 1.0 == hyp(set)

    set = [createSolution(1.0, 1.0)]
    assert 0.0 == hyp(set)

    set = [createSolution(0.5, 0.0), createSolution(0.0, 0.5)]
    assert 0.75 == hyp(set)

def test_hyp_maximize(reference_set):
    hyp = Hypervolume(reference_set)

    problem = Problem(0, 2)
    problem.directions[:] = Direction.MAXIMIZE
    s1 = Solution(problem)
    s2 = Solution(problem)
    s1.objectives[:] = [0.5, 1.0]
    s2.objectives[:] = [1.0, 0.5]

    assert 0.75 == hyp([s1, s2])

@pytest.mark.parametrize("directions", [
    (Direction.MAXIMIZE, Direction.MAXIMIZE),
    (Direction.MINIMIZE, Direction.MAXIMIZE),
    (Direction.MAXIMIZE, Direction.MINIMIZE)])
@pytest.mark.parametrize("indicator", [EpsilonIndicator, Hypervolume])
@pytest.mark.parametrize("points", [
    [(0.4, 1.0), (1.0, 0.4)],     # within the range of the reference set
    [(-0.5, 0.5), (0.5, -0.5)],   # better than the reference set
    [(1.5, 0.5), (0.5, 0.75)],    # one solution worse than the reference set
    [(1.5, -0.5), (-0.5, 1.5)]])  # both better and worse
def test_direction_invariant(directions, indicator, points):
    """Negating an objective and its direction must not change the result."""
    def evaluate(directions):
        problem = Problem(0, 2)
        problem.directions[:] = directions

        def solutions(points):
            result = []
            for point in points:
                s = Solution(problem)
                s.objectives[:] = [x if d == Direction.MINIMIZE else -x for x, d in zip(point, directions)]
                result.append(s)
            return result

        return indicator(solutions([(0.0, 1.0), (1.0, 0.0)]))(solutions(points))

    expected = evaluate((Direction.MINIMIZE, Direction.MINIMIZE))
    assert expected == pytest.approx(evaluate(directions))
