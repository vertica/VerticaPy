"""
Copyright  (c)  2018-2025 Open Text  or  one  of its
affiliates.  Licensed  under  the   Apache  License,
Version 2.0 (the  "License"); You  may  not use this
file except in compliance with the License.

You may obtain a copy of the License at:
http://www.apache.org/licenses/LICENSE-2.0

Unless  required  by applicable  law or  agreed to in
writing, software  distributed  under the  License is
distributed on an  "AS IS" BASIS,  WITHOUT WARRANTIES
OR CONDITIONS OF ANY KIND, either express or implied.
See the  License for the specific  language governing
permissions and limitations under the License.
"""

import datetime

import numpy as np
import pytest

from verticapy.core.tablesample.base import TableSample


class TestTableSample:
    """
    test class for TableSample
    """

    @pytest.mark.parametrize(
        "values, expected",
        [
            (["a", "b"], "text"),
            ([True, False], "bool"),
            ([1, 2], "int"),
            ([1.5, 2.5], "float"),
            ([np.float64(1.5), np.float64(2.5)], "float"),
            ([None, 2.5], "float"),
            ([datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)], "date"),
            ([datetime.datetime(2024, 1, 1, 10), None], "date"),
            ([None, None], "undefined"),
        ],
    )
    def test_category(self, values, expected):
        """
        test function - category

        Float, date and undefined columns are only classified after the
        float check, which used ``np.float_`` (removed in NumPy 2.0).
        """
        tb = TableSample({"x": values})
        assert tb.category("x") == expected
