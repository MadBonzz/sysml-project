"""Original W3 exact-text admission rule on immutable benchmark tables."""
import sqlglot
from sqlglot import exp


def eligible(sql, tables):
    try:
        trees = sqlglot.parse(sql, read="duckdb")
    except (ValueError, sqlglot.errors.SqlglotError, RecursionError):
        return "unparsed"
    if len(trees) != 1 or not isinstance(trees[0], exp.Select) or trees[0].args.get("with_"):
        return "not_plain_select"
    tree = trees[0]
    if any(s.args.get("limit") and not s.args.get("order") for s in tree.find_all(exp.Select)):
        return "unordered_limit"
    # Only functions known to be deterministic on the benchmark snapshots.
    allowed = {
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "ROUND",
        "ABS",
        "COALESCE",
        "CAST",
        "EXTRACT",
        "YEAR",
        "MONTH",
        "DAY",
        "SUBSTRING",
        "LOWER",
        "UPPER",
        "CASE",
        "IF",
        "AND",
        "OR",
        "DATE_TRUNC",
        "TIMESTAMP_TRUNC",
        "NULLIF",
    }
    if any(f.sql_name() not in allowed for f in tree.find_all(exp.Func)):
        return "unapproved_function"
    if any(
        t.db or t.catalog or not isinstance(t.this, exp.Identifier) or t.name.lower() not in tables
        for t in tree.find_all(exp.Table)
    ):
        return "non_benchmark_source"
    if any(
        type(n).__name__
        in {
            "Into",
            "Lock",
            "TableSample",
            "Sample",
            "Parameter",
            "Placeholder",
            "CurrentUser",
            "SessionUser",
            "CurrentRole",
        }
        for n in tree.walk()
    ):
        return "context_dependent"
    return None
