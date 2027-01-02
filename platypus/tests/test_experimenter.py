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
import io

from ..experimenter import display


def test_display_writes_to_file(capsys):
    file = io.StringIO()
    display({"NSGAII": {"DTLZ2": {"Hypervolume": [0.25, 0.5]}}}, file=file)

    assert file.getvalue() == ("NSGAII:\n"
                               "    DTLZ2:\n"
                               "        Hypervolume: [0.25, 0.5]\n")
    assert capsys.readouterr().out == ""
