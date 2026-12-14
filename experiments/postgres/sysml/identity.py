"""Conservative PostgreSQL identities. Only the original SQL is executed."""

import json
import re
from dataclasses import dataclass, field

import sqlglot
from pglast import parser

from .common import digest

# Closed grammar for a controlled schema with pg_catalog operators and scalar types.
NODES = set(
    """SelectStmt ResTarget ColumnRef String A_Star A_Const Integer Float Boolean
RangeVar Alias A_Expr BoolExpr NullTest BooleanTest ParamRef FuncCall SortBy JoinExpr
RangeSubselect SubLink List TypeCast TypeName CommonTableExpr WithClause CaseExpr CaseWhen
CoalesceExpr MinMaxExpr""".split()
)
AGGREGATES = {"count", "min", "max", "sum", "avg"}
FUNCS = AGGREGATES | {"abs", "lower", "upper", "length", "round"}
OPS = {"=", "<>", "<", ">", "<=", ">=", "+", "-", "*", "/", "~~", "!~~", "||"}
INTS = {"int2", "int4", "int8"}
TEMPORAL_TYPES = {"date", "timestamp"}
TYPES = INTS | TEMPORAL_TYPES | {"numeric", "text", "varchar", "bpchar", "bool"}
SYSTEM_COLUMNS = {"ctid", "xmin", "xmax", "cmin", "cmax", "tableoid"}
SELECT_EXCLUSIONS = ("lockingClause", "intoClause", "limitCount", "limitOffset", "distinctClause", "windowClause")
FUNCTIONS = {(name,) for name in FUNCS}
OPERATORS = {(name,) for name in OPS}
TEMPORAL_LITERAL = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?")
CONTEXT = {
    "role": "bench",
    "search_path": "pg_catalog,public",
    "timezone": "UTC",
    "schema_epoch": 1,
}


def nodes(obj):
    if isinstance(obj, list):
        for part in obj:
            yield from nodes(part)
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key[0].isupper() and isinstance(val, dict):
                yield key, val
            yield from nodes(val)


def clean(obj):
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, dict):
        return {
            k: clean(v)
            for k, v in obj.items()
            if k not in {"location", "stmt_location", "stmt_len"}
        }
    return obj


def tree(sql):
    stmts = json.loads(parser.parse_sql_json(sql))["stmts"]
    if len(stmts) != 1 or "SelectStmt" not in stmts[0]["stmt"]:
        raise ValueError("not a single SELECT")
    return clean(stmts[0]["stmt"])


def strings(xs):
    return [x.get("String", {}).get("sval", "") for x in xs]


def int_test(expr, params, columns):
    a = expr.get("A_Expr", {})
    names = strings(a.get("name", []))
    col = strings(a.get("lexpr", {}).get("ColumnRef", {}).get("fields", []))
    if (
        len(col) != 1
        or columns.get(col[0]) not in INTS
        or names not in ([x] for x in ("=", "<", ">", "<=", ">="))
    ):
        return None
    rhs = a.get("rexpr", {})
    if "ParamRef" in rhs:
        pos = rhs["ParamRef"]["number"] - 1
        v = params[pos] if 0 <= pos < len(params) else None
    else:
        atom = rhs.get("A_Const", {})
        v = atom["ival"].get("ival", 0) if "ival" in atom else None
    return (col[0], names[0], v) if type(v) is int else None


@dataclass
class Analysis:
    key: str | None = None
    tables: set = field(default_factory=set)
    columns: set | None = None
    predicate: tuple | None = None
    shape: str = "unsupported"
    reason: str = ""
    ordered: bool = False
    proposal: str = ""


def analyze(sql, params, context, policy, catalog):
    a = Analysis()
    try:
        ast = tree(sql)
        s = ast["SelectStmt"]
        ns = list(nodes(ast))
        a.ordered = bool(s.get("sortClause"))
        literals = [v.get("sval", "") for kind, v in ns if kind == "String"]
        literals += [
            v.get("sval", {}).get("sval", "") for kind, v in ns if kind == "A_Const"
        ]
        if any(
            re.search(
                r"\b(now|today|tomorrow|yesterday|current_time|current_date)\b", v, re.I
            )
            for v in [*literals, *params]
            if isinstance(v, str)
        ):
            raise ValueError("relative temporal input")
        for kind, node in ns:
            if kind not in NODES:
                raise ValueError("unsupported " + kind)
            if kind == "ColumnRef" and SYSTEM_COLUMNS.intersection(strings(node.get("fields", []))):
                raise ValueError("physical/system column")
            if kind == "RangeVar":
                if node.get("alias", {}).get("colnames"):
                    raise ValueError("renamed relation columns")
                relation = node["relname"]
                if node.get("schemaname", "public") != "public" or node.get("catalogname") or relation not in catalog:
                    raise ValueError("untracked relation")
                a.tables.add(relation)
            if kind == "SelectStmt":
                if any(node.get(key) for key in SELECT_EXCLUSIONS):
                    raise ValueError("unsupported locking/limit/distinct/window")
                if node.get("op", "SETOP_NONE") != "SETOP_NONE":
                    raise ValueError("set operation")
            if kind == "FuncCall" and (tuple(strings(node["funcname"])) not in FUNCTIONS or node.get("over")):
                raise ValueError("unsupported function")
            if kind == "A_Expr" and tuple(strings(node.get("name", []))) not in OPERATORS:
                raise ValueError("unsupported operator")
            if kind == "TypeName":
                names = strings(node.get("names", []))
                if not names or names[-1] not in TYPES:
                    raise ValueError("unsupported cast")
                if names[:-1] not in ([], ["pg_catalog"]):
                    raise ValueError("non-builtin cast")
            if kind == "TypeCast":
                typ = node.get("typeName", {})
                names = strings(typ.get("names", []))
                if not names or names[-1] not in TYPES or names[:-1] not in ([], ["pg_catalog"]) or typ.get("arrayBounds"):
                    raise ValueError("unmodeled cast target")
                literal = node.get("arg", {}).get("A_Const", {}).get("sval", {}).get("sval", "")
                if names[-1] in TEMPORAL_TYPES and not TEMPORAL_LITERAL.fullmatch(literal):
                    raise ValueError("nonliteral temporal cast")
        if not a.tables:
            raise ValueError("no tracked relation")
        simple = (
            len(a.tables) == 1
            and sum(k == "SelectStmt" for k, _ in ns) == 1
            and sum(k == "RangeVar" for k, _ in ns) == 1
        )
        if simple:
            cols = catalog[next(iter(a.tables))]
            refs = [strings(v["fields"]) for k, v in ns if k == "ColumnRef"]
            if all(x and x[-1] in cols for x in refs):
                a.columns = {x[-1] for x in refs}
            a.predicate = int_test(s.get("whereClause", {}), params, cols)
        if len(a.tables) > 1 or any(k == "JoinExpr" for k, _ in ns):
            a.shape = "join"
        elif any(k == "FuncCall" and strings(v["funcname"])[-1] in AGGREGATES for k, v in ns):
            a.shape = "aggregate"
        elif a.predicate:
            a.shape = "point" if a.predicate[1] == "=" else "range"
        else:
            a.shape = "other"
        if policy == "N0":
            identity = sql
        elif policy == "N2":
            # Keep the PostgreSQL tree to guard against SQLGlot serialization collisions.
            canonical = sqlglot.parse_one(sql, read="postgres").sql(
                dialect="postgres", normalize=True, comments=False
            )
            identity = [canonical, ast]
        else:
            raise ValueError("unknown normalizer")
        a.key = digest([policy, context, params, identity])
    except (
        ValueError,
        KeyError,
        IndexError,
        parser.ParseError,
        sqlglot.errors.SqlglotError,
    ) as e:
        a.reason = str(e)
    return a
