import re
from typing import Any

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\u2028\u2029]")


def sanitize_csv_field(value: Any) -> str:
    """Return a CSV-safe string with control characters removed.

    Replaces newlines, carriage returns, tabs, and other control characters with
    spaces so that CSV readers do not misinterpret malformed model outputs as
    new rows.
    """
    if value is None:
        return ""
    return _CONTROL_CHARS.sub(" ", str(value))
