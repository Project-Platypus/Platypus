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

import copy
import math

from ._math import POSITIVE_INFINITY
from .core import Direction, Indicator, normalize
from .distance import distance_to_nearest, manhattan_dist
from .errors import PlatypusError


def _copy_feasible(solutions):
    """Returns shallow copies of the feasible solutions.

    Each copy keeps its own normalized objectives, as the given solutions can
    be normalized again, e.g., by another indicator.

    Parameters
    ----------
    solutions : iterable of Solution
        The solutions.
    """
    return [copy.copy(s) for s in solutions if s.constraint_violation == 0.0]


class GenerationalDistance(Indicator):
    """Generational distance (GD) performance indicator.

    Parameters
    ----------
    reference_set : iterable of Solution
        The reference set used for normalization.
    d : float, default=2.0
        The power used when computing the distance.
    """

    def __init__(self, reference_set, d=2.0):
        super().__init__()
        self.d = d
        self.minimum, self.maximum = normalize(reference_set)
        self.reference_set = _copy_feasible(reference_set)

    def calculate(self, set):
        feasible = [s for s in set if s.constraint_violation == 0.0]

        if len(feasible) == 0:
            return POSITIVE_INFINITY

        normalize(feasible, self.minimum, self.maximum)
        return math.pow(sum([math.pow(distance_to_nearest(s, self.reference_set), self.d) for s in feasible]), 1.0 / self.d) / len(feasible)

class InvertedGenerationalDistance(Indicator):
    """Inverged generational distance (IGD) performance indicator.

    Parameters
    ----------
    reference_set : iterable of Solution
        The reference set used for normalization.
    d : float, default=1.0
        The power used when computing the distance.
    """

    def __init__(self, reference_set, d=1.0):
        super().__init__()
        self.d = d
        self.minimum, self.maximum = normalize(reference_set)
        self.reference_set = _copy_feasible(reference_set)

    def calculate(self, set):
        feasible = [s for s in set if s.constraint_violation == 0.0]
        normalize(feasible, self.minimum, self.maximum)
        return math.pow(sum([math.pow(distance_to_nearest(s, feasible), self.d) for s in self.reference_set]), 1.0 / self.d) / len(self.reference_set)

class EpsilonIndicator(Indicator):
    """Additive epsilon-indicator (AEI) performance indicator.

    Parameters
    ----------
    reference_set : iterable of Solution
        The reference set used for normalization.
    """

    def __init__(self, reference_set):
        super().__init__()
        self.minimum, self.maximum = normalize(reference_set)
        self.reference_set = _copy_feasible(reference_set)

    def calculate(self, set):
        feasible = [s for s in set if s.constraint_violation == 0.0]

        if len(feasible) == 0:
            return POSITIVE_INFINITY

        normalize(feasible, self.minimum, self.maximum)
        signs = [1.0 if d == Direction.MINIMIZE else -1.0 for d in feasible[0].problem.directions]
        return max([min([max([signs[k] * (s2.normalized_objectives[k] - s1.normalized_objectives[k]) for k in range(s2.problem.nobjs)]) for s2 in feasible]) for s1 in self.reference_set])

class Spacing(Indicator):
    """Spacing performance indicator."""

    def __init__(self):
        super().__init__()

    def calculate(self, set):
        feasible = [s for s in set if s.constraint_violation == 0.0]
        distances = []

        if len(feasible) < 2:
            return 0.0

        for s1 in feasible:
            distances.append(min([manhattan_dist(s1, s2) for s2 in feasible if s1 != s2]))

        avg_distance = sum(distances) / len(feasible)
        return math.sqrt(sum([math.pow(d - avg_distance, 2.0) for d in distances]) / (len(feasible)-1))

class Hypervolume(Indicator):
    """Hypervolume performance indicator.

    Parameters
    ----------
    reference_set : iterable of Solution, optional
        The reference set used for normalization.
    minimum : list of float, optional
        The minimum bounds for normalization.
    maximum : list of float, optional
        The maximum bounds for normalization.
    """

    def __init__(self, reference_set=None, minimum=None, maximum=None):
        if reference_set is not None:
            if minimum is not None or maximum is not None:
                raise PlatypusError("minimum and maximum must not be specified if reference_set is defined")
            self.minimum, self.maximum = normalize(reference_set)
            self.reference_set = _copy_feasible(reference_set)
        else:
            if minimum is None or maximum is None:
                raise PlatypusError("minimum and maximum must be specified when no reference_set is defined")
            self.minimum, self.maximum = minimum, maximum

    def invert(self, solution):
        for i in range(solution.problem.nobjs):
            value = max(0.0, min(1.0, solution.normalized_objectives[i]))
            if solution.problem.directions[i] == Direction.MINIMIZE:
                value = 1.0 - value
            solution.normalized_objectives[i] = value

    def within_reference_point(self, solution):
        return all([o <= 1.0 if d == Direction.MINIMIZE else o >= 0.0
                    for o, d in zip(solution.normalized_objectives, solution.problem.directions)])

    def dominates(self, solution1, solution2, nobjs):
        better = False
        worse = False

        for i in range(nobjs):
            if solution1.normalized_objectives[i] > solution2.normalized_objectives[i]:
                better = True
            else:
                worse = True
                break

        return not worse and better

    def swap(self, solutions, i, j):
        solutions[i], solutions[j] = solutions[j], solutions[i]

    def filter_nondominated(self, solutions, nsols, nobjs):
        i = 0
        n = nsols

        while i < n:
            j = i + 1

            while j < n:
                if self.dominates(solutions[i], solutions[j], nobjs):
                    n -= 1
                    self.swap(solutions, j, n)
                elif self.dominates(solutions[j], solutions[i], nobjs):
                    n -= 1
                    self.swap(solutions, i, n)
                    i -= 1
                    break
                else:
                    j += 1

            i += 1

        return n

    def surface_unchanged_to(self, solutions, nsols, obj):
        return min([solutions[i].normalized_objectives[obj] for i in range(nsols)])

    def reduce_set(self, solutions, nsols, obj, threshold):
        i = 0
        n = nsols

        while i < n:
            if solutions[i].normalized_objectives[obj] <= threshold:
                n -= 1
                self.swap(solutions, i, n)
            i += 1

        return n

    def calc_internal(self, solutions, nsols, nobjs):
        volume = 0.0
        distance = 0.0
        n = nsols

        while n > 0:
            nnondom = self.filter_nondominated(solutions, n, nobjs-1)

            if nobjs < 3:
                temp_volume = solutions[0].normalized_objectives[0]
            else:
                temp_volume = self.calc_internal(solutions, nnondom, nobjs-1)

            temp_distance = self.surface_unchanged_to(solutions, n, nobjs-1)
            volume += temp_volume * (temp_distance - distance)
            distance = temp_distance
            n = self.reduce_set(solutions, n, nobjs-1, distance)

        return volume

    def calculate(self, set):
        feasible = _copy_feasible(set)
        normalize(feasible, self.minimum, self.maximum)
        feasible = [s for s in feasible if self.within_reference_point(s)]

        if len(feasible) == 0:
            return 0.0

        for s in feasible:
            self.invert(s)

        return self.calc_internal(feasible, len(feasible), set[0].problem.nobjs)
