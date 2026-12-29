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
import pytest

from ..core import Problem, Solution
from ..weights import pbi


@pytest.mark.parametrize("weights, objectives, d1, d2", [
    ([0.5, 0.5], [1.0, 1.0], 2**0.5, 0.0),
    ([0.5, 0.5], [2.0, 0.0], 2**0.5, 2**0.5),
    ([0.2, 0.8], [0.2, 0.8], 0.68**0.5, 0.0),
    ([1.0, 0.0], [3.0, 4.0], 3.0, 4.0),
])
@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_pbi(weights, objectives, d1, d2, scale):
    s = Solution(Problem(1, 2))
    s.objectives[:] = objectives

    result = pbi(s, [0.0, 0.0], [scale * w for w in weights], theta=5.0)
    assert result == pytest.approx(d1 + 5.0 * d2)
