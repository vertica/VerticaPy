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
import pytest
from vertica_python.errors import QueryError

from verticapy import get_option, set_option
from verticapy._utils._sql._format import format_schema_table
from verticapy._utils._sql._sys import _executeSQL
from verticapy.sql import drop, rename_table


def _snapshot(schema, table):
    """
    Returns the table id, its columns definition and
    its data, or None if the table doesn't exist.
    """
    info = _executeSQL(
        f"""
        SELECT t.table_id, c.column_name, c.data_type, c.ordinal_position
        FROM v_catalog.tables t
        JOIN v_catalog.columns c ON t.table_id = c.table_id
        WHERE t.table_schema = '{schema}' AND t.table_name = '{table}'
        ORDER BY c.ordinal_position;""",
        method="fetchall",
        print_time_sql=False,
    )
    if not info:
        return None
    data = _executeSQL(
        f"SELECT * FROM {format_schema_table(schema, table)} ORDER BY 1;",
        method="fetchall",
        print_time_sql=False,
    )
    return [list(r) for r in info], [list(r) for r in data]


@pytest.fixture(name="src_table")
def create_src_table(schema_loader):
    """
    Creates a table with a quoted, case-sensitive
    name and drops all the test relations at the end.
    """
    names = [
        "Rename Src-1",
        "renamed_tbl",
        "Renamed Tbl.2",
        'Renamed "Q" Tbl',
        "x; DROP TABLE y",
        "dst",
    ]
    src = format_schema_table(schema_loader, names[0])
    _executeSQL(
        f"""CREATE TABLE {src}
            (id INT, "Mixed Col" VARCHAR(20), amount NUMERIC(10, 2));""",
        print_time_sql=False,
    )
    _executeSQL(
        f"INSERT INTO {src} SELECT 1, 'a', 1.5 UNION ALL SELECT 2, NULL, -3;",
        print_time_sql=False,
    )
    _executeSQL("COMMIT;", print_time_sql=False)
    yield names[0]
    for name in names:
        drop(format_schema_table(schema_loader, name), method="table")
    drop(format_schema_table(schema_loader, "v_rename"), method="view")


class TestRenameTable:
    """
    test class for rename_table
    """

    @pytest.mark.parametrize(
        "new_name, expected",
        [
            ("renamed_tbl", "renamed_tbl"),
            ('"Renamed Tbl.2"', "Renamed Tbl.2"),
            ('"Renamed ""Q"" Tbl"', 'Renamed "Q" Tbl'),
            ("x; DROP TABLE y", "x; DROP TABLE y"),
        ],
    )
    def test_rename_table(self, schema_loader, src_table, new_name, expected):
        """
        test function - rename_table: data, structure and
        table id are preserved and only the name changes.
        """
        before = _snapshot(schema_loader, src_table)
        assert rename_table(f'"{schema_loader}"."{src_table}"', new_name)
        assert _snapshot(schema_loader, src_table) is None
        assert _snapshot(schema_loader, expected) == before

    def test_rename_table_embedded_quotes_source(self, schema_loader, src_table):
        """
        test function - rename_table with a source name
        containing escaped double quotes
        """
        before = _snapshot(schema_loader, src_table)
        assert rename_table(f'"{schema_loader}"."{src_table}"', '"Renamed ""Q"" Tbl"')
        assert rename_table(f'"{schema_loader}"."Renamed ""Q"" Tbl"', "renamed_tbl")
        assert _snapshot(schema_loader, 'Renamed "Q" Tbl') is None
        assert _snapshot(schema_loader, "renamed_tbl") == before

    def test_rename_table_same_schema_qualified(self, schema_loader, src_table):
        """
        test function - rename_table with a schema-qualified new name
        """
        before = _snapshot(schema_loader, src_table)
        name = format_schema_table(schema_loader, src_table)
        assert rename_table(name, f"{schema_loader}.renamed_tbl")
        assert _snapshot(schema_loader, src_table) is None
        assert _snapshot(schema_loader, "renamed_tbl") == before

    def test_rename_table_temp_schema(self, schema_loader, src_table):
        """
        test function - rename_table with an unqualified
        name uses the temp_schema option
        """
        before = _snapshot(schema_loader, src_table)
        temp_schema = get_option("temp_schema")
        set_option("temp_schema", schema_loader)
        try:
            assert rename_table(f'"{src_table}"', "renamed_tbl")
        finally:
            set_option("temp_schema", temp_schema)
        assert get_option("temp_schema") == temp_schema
        assert _snapshot(schema_loader, src_table) is None
        assert _snapshot(schema_loader, "renamed_tbl") == before

    @pytest.mark.parametrize("raise_error", [False, True])
    def test_rename_table_other_schema(self, schema_loader, src_table, raise_error):
        """
        test function - rename_table can not move the table
        """
        before = _snapshot(schema_loader, src_table)
        name = format_schema_table(schema_loader, src_table)
        with pytest.raises(ValueError):
            rename_table(name, "other_schema.renamed_tbl", raise_error=raise_error)
        assert _snapshot(schema_loader, src_table) == before

    def test_rename_table_errors(self, schema_loader, src_table):
        """
        test function - rename_table failures leave the
        relations untouched.
        """
        name = format_schema_table(schema_loader, src_table)
        dst = format_schema_table(schema_loader, "dst")
        view = format_schema_table(schema_loader, "v_rename")
        _executeSQL(f"CREATE TABLE {dst} (c INT);", print_time_sql=False)
        _executeSQL(f"INSERT INTO {dst} VALUES (7);", print_time_sql=False)
        _executeSQL("COMMIT;", print_time_sql=False)
        _executeSQL(f"CREATE VIEW {view} AS SELECT 1 AS c;", print_time_sql=False)
        before = [_snapshot(schema_loader, t) for t in (src_table, "dst")]
        for source, new_name in [
            # nonexistent source table
            (format_schema_table(schema_loader, "rename_missing"), "renamed_tbl"),
            # existing destination table
            (name, "dst"),
            # invalid new name
            (name, ""),
            # views are not tables
            (view, "renamed_tbl"),
        ]:
            assert not rename_table(source, new_name)
            with pytest.raises(QueryError):
                rename_table(source, new_name, raise_error=True)
        assert [_snapshot(schema_loader, t) for t in (src_table, "dst")] == before
        assert _snapshot(schema_loader, "renamed_tbl") is None
        assert _executeSQL(
            f"SELECT c FROM {view};", method="fetchfirstelem", print_time_sql=False
        )
