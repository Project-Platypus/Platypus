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
import pickle
import random
import jsonpickle
import pytest

from ..algorithms import (CMAES, GDE3, IBEA, MOEAD, NSGAII, NSGAIII, OMOPSO,
                          SMPSO, SPEA2, AbstractGeneticAlgorithm, EpsMOEA,
                          EpsNSGAII, ParticleSwarm)
from ..core import (AttributeDominance, Direction, Problem, Variator,
                    crowding_distance, crowding_distance_key)
from ..errors import PlatypusError
from ..extensions import LoggingExtension
from ..operators import PM
from ..problems import CF1, DTLZ2
from ..types import Real
from ..weights import normal_boundary_weights, pbi
from ._utils import similar

problems = [DTLZ2, CF1]

algorithms = {
    NSGAII: [{}],
    NSGAIII: [{"divisions_outer": 24},
              {"divisions_outer": 1, "divisions_inner": 4}],
    CMAES: [{},
            {"indicator": "hypervolume"}],
    GDE3: [{}],
    IBEA: [{}],
    MOEAD: [{},
            {"weight_generator": normal_boundary_weights, "divisions_outer": 24},
            {"scalarizing_function": pbi}],
    OMOPSO: [{"epsilons": [0.01]}],
    SMPSO: [{}],
    SPEA2: [{}],
    EpsMOEA: [{"epsilons": [0.01]}],
    EpsNSGAII: [{"epsilons": [0.01]}],
}

constraints_not_supported = {IBEA}

def create_instances():
    instances = []

    for problem in problems:
        for algorithm in algorithms.keys():
            for i, kwargs in enumerate(algorithms[algorithm]):
                id = f"{problem.__name__}-{algorithm.__name__}-{i+1}"
                p = problem()

                uses_hypervolume = algorithm in constraints_not_supported or kwargs.get("indicator") == "hypervolume"

                if uses_hypervolume and p.nconstrs > 0:
                    continue

                instances.append(pytest.param(algorithm(p, **kwargs), id=id))

    return instances

@pytest.mark.parametrize("algorithm", create_instances())
def test_pickle(algorithm):
    s = pickle.dumps(algorithm)
    copy = pickle.loads(s)
    similar(algorithm, copy)

@pytest.mark.parametrize("algorithm", create_instances())
def test_jsonpickle(algorithm):
    s = jsonpickle.dumps(algorithm, keys=True)
    copy = jsonpickle.loads(s, keys=True)
    similar(algorithm, copy)

@pytest.mark.parametrize("algorithm", create_instances())
def test_run(algorithm):
    assert algorithm.nfe == 0
    algorithm.run(500)
    assert algorithm.nfe >= 500

    if isinstance(algorithm, AbstractGeneticAlgorithm):
        assert algorithm.nfe % algorithm.population_size == 0
    elif isinstance(algorithm, ParticleSwarm):
        assert algorithm.nfe % algorithm.swarm_size == 0
    elif isinstance(algorithm, CMAES):
        assert algorithm.nfe % algorithm.offspring_size == 0

    assert len(algorithm.result) > 0

def test_spea2_selects_low_fitness():
    def mean_fitness(solutions):
        return sum([s.fitness for s in solutions]) / len(solutions)

    random.seed(1)
    algorithm = SPEA2(DTLZ2())
    algorithm.step()
    parents = algorithm.selection.select(1000, algorithm.population)

    # nondominated solutions have the lowest fitness
    assert mean_fitness(parents) < mean_fitness(algorithm.population)

class RecordMates(Variator):
    """Records the mates without producing any offspring."""

    def __init__(self):
        super().__init__(2)
        self.mates = []

    def evolve(self, parents):
        self.mates.append(parents)
        return []

@pytest.mark.parametrize("delta", [0.0, 1.0])
def test_moead_random_mates(delta):
    random.seed(1)
    variator = RecordMates()
    algorithm = MOEAD(DTLZ2(), delta=delta, variator=variator)
    algorithm.step()  # initialize
    algorithm.step()

    assert len(variator.mates) == 100
    assert len({id(mate) for _, mate in variator.mates}) > 10
    assert sum(parent is not mate for parent, mate in variator.mates) > 50

@pytest.fixture
def maximized_problem():
    problem = Problem(1, 1)
    problem.directions[:] = Direction.MAXIMIZE
    return problem

@pytest.mark.parametrize("algorithm", [MOEAD, NSGAIII])
def test_fail_maximization(maximized_problem, algorithm):
    with pytest.raises(PlatypusError):
        algorithm(maximized_problem, **algorithms[algorithm][0])

@pytest.mark.parametrize("direction, sign", [(Direction.MINIMIZE, 1), (Direction.MAXIMIZE, -1)])
def test_cmaes_direction(direction, sign):
    problem = Problem(2, 1, function=lambda x: sign*((x[0] - 1)**2 + (x[1] - 1)**2))
    problem.types[:] = Real(-3, 4)
    problem.directions[:] = direction

    random.seed(1)
    algorithm = CMAES(problem)
    algorithm.run(2000)

    assert algorithm.result[0].variables[:] == pytest.approx([1.0, 1.0], abs=1e-3)

def test_cmaes_constraint():
    problem = Problem(2, 1, 1, function=lambda x: ((x[0] - 1)**2 + (x[1] - 1)**2, x[0]))
    problem.types[:] = Real(-3, 4)
    problem.constraints[:] = ">=2"

    random.seed(1)
    algorithm = CMAES(problem)
    algorithm.run(3000)

    assert algorithm.result[0].feasible
    assert algorithm.result[0].variables[:] == pytest.approx([2.0, 1.0], abs=1e-3)

def test_extensions():
    algorithm = NSGAII(DTLZ2())

    # always start with the LoggingExtension
    assert len(algorithm._extensions) == 1

    algorithm.remove_extension(LoggingExtension)
    assert len(algorithm._extensions) == 0

    l1 = LoggingExtension()
    l2 = LoggingExtension()

    algorithm.add_extension(l1)
    algorithm.add_extension(l2)
    assert [l2, l1] == algorithm._extensions

    algorithm.remove_extension(l2)
    assert [l1] == algorithm._extensions

def test_particle_swarm_mutation():
    mutated = []

    class RecordMutation(PM):
        def mutate(self, parent):
            mutated.append(parent)
            return super().mutate(parent)

    algorithm = ParticleSwarm(DTLZ2(),
                              swarm_size=20,
                              leader_size=20,
                              mutate=RecordMutation(),
                              leader_comparator=AttributeDominance(crowding_distance_key),
                              fitness=crowding_distance,
                              fitness_getter=crowding_distance_key)
    algorithm.run(60)

    assert algorithm.nfe == 60
    assert len(mutated) == 40
    assert len(algorithm.result) > 0
