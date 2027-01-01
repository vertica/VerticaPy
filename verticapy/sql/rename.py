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
from vertica_python.errors import QueryError

from verticapy._utils._sql._format import quote_ident, schema_relation
from verticapy._utils._sql._sys import _executeSQL


def rename_table(
    name: str,
    new_name: str,
    raise_error: bool = False,
) -> bool:
    """
    Renames an existing table. Only the table name
    is changed: its data,  columns, and structure
    remain untouched,  and the table stays in its
    current schema.

    Parameters
    ----------
    name: str
        Name of the table to rename. It can be
        schema-qualified, for example
        ``"my_schema.my_table"``. If no schema
        is specified, the temporary schema is used
        (see the ``temp_schema`` option).
    new_name: str
        New table name. It can be schema-qualified
        only if the schema is the same as the one
        of the input table.
    raise_error: bool, optional
        If the table couldn't be renamed, raises
        the entire error.

    Returns
    -------
    bool
        True  if  the  table  was  successfully
        renamed, False otherwise.

    Raises
    ------
    ValueError
        If ``new_name`` is in a different schema
        than ``name``, regardless of ``raise_error``.
        No SQL is executed in this case.

    Examples
    --------
    Create a table:

    .. ipython:: python

        from verticapy.sql import create_table

        create_table(
            table_name = "employees",
            schema = "public",
            dtype = {"name": "VARCHAR(60)", "salary": "FLOAT"},
        )

    Rename the table:

    .. ipython:: python

        from verticapy.sql import rename_table

        rename_table(name = "public.employees", new_name = "staff")

    .. ipython:: python
        :suppress:

        from verticapy.sql import drop

        drop("public.staff")

    .. note::

        Existing vDataFrames built on the old table
        name still reference it and must be
        recreated using the new name.

    .. seealso::
        | :py:func:`~verticapy.create_table` : Creates a table.
        | :py:func:`~verticapy.drop` : Drops a relation.
    """
    schema, relation = schema_relation(name, do_quote=False)
    new_schema, new_relation = schema_relation(new_name, do_quote=False)
    # Unqualified names are returned unchanged by schema_relation.
    is_qualified = new_relation != new_name
    # schema_relation keeps '""' escapes; unescape them so that
    # quote_ident does not escape the embedded quotes twice.
    schema, relation, new_schema, new_relation = (
        quote_ident(x.replace('""', '"'))
        for x in (schema, relation, new_schema, new_relation)
    )
    if is_qualified and new_schema.lower() != schema.lower():
        raise ValueError(
            f"The table cannot be moved to another schema: '{new_name}' "
            f"must be in the same schema as '{name}'."
        )
    query = f"ALTER TABLE {schema}.{relation} RENAME TO {new_relation};"
    try:
        _executeSQL(query, title="Renaming the table.")
        return True
    except QueryError:
        if raise_error:
            raise
        return False
