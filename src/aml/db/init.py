"""Create tables:  python -m aml.db.init"""

from pathlib import Path

from sqlalchemy import text

from aml.db.session import get_engine

SCHEMA = Path(__file__).with_name("schema.sql")


def main() -> None:
    with get_engine().begin() as conn:
        conn.execute(text(SCHEMA.read_text()))
    print("Schema created.")


if __name__ == "__main__":
    main()
