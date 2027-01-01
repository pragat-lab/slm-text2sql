"""Safety check: the API must only ever return read-only queries.

The model could, in theory, write `DROP TABLE users;`. If someone ran that on a real
database, data would be lost. So we reject anything that isn't a single SELECT.

This is strict on purpose: it may reject a harmless query (e.g. one that searches for the
text 'update'), but it should never let a harmful one through. Safer to say no.
"""

import re

# Words that change or damage a database. \b = whole word only, so a column called
# "update_date" is fine, but the command UPDATE is not.
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


def is_read_only(sql: str) -> bool:
    body = sql.strip().rstrip(";").strip()

    # 1. Must start like a read query
    if not body.upper().startswith(("SELECT", "WITH")):
        return False

    # 2. Only one statement: "SELECT 1; DROP TABLE x" has a ; in the middle
    if ";" in body:
        return False

    # 3. No data-changing words anywhere (e.g. "WITH x AS (...) DELETE FROM ...")
    return FORBIDDEN.search(body) is None
