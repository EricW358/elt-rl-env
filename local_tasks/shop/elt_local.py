"""The pipeline tools of the local task. They stand in for Airbyte and dbt.

    python elt_local.py load <table>      extract + load: APPEND the source file's rows to the warehouse
    python elt_local.py run <file.sql>    transform: run a SQL file in the warehouse
    python elt_local.py sql "<query>"     run one SQL statement and print the result
    python elt_local.py tables            list the warehouse's tables with their row counts

The warehouse is the SQLite file named in config.yaml.
"""

import csv
import sqlite3
import sys

import yaml

MAX_ROWS_SHOWN = 50


def number_or_text(value):
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    return value


def show(cursor):
    if cursor.description is None:
        print("OK")
        return
    rows = cursor.fetchall()
    print(" | ".join(column[0] for column in cursor.description))
    for row in rows[:MAX_ROWS_SHOWN]:
        print(" | ".join(str(value) for value in row))
    if len(rows) > MAX_ROWS_SHOWN:
        print(f"[showing the first {MAX_ROWS_SHOWN} of {len(rows)} rows]")
    else:
        print(f"[{len(rows)} row(s)]")


def main():
    config = yaml.safe_load(open("config.yaml"))
    command, arguments = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command not in ("load", "run", "sql", "tables") or (command != "tables" and len(arguments) != 1):
        raise SystemExit(__doc__)
    warehouse = sqlite3.connect(config["local"]["config"]["database"])
    try:
        if command == "load":
            source = next((s for s in config["sources"] if s["table"] == arguments[0]), None)
            if source is None:
                raise SystemExit(f"Unknown source table: {arguments[0]}")
            with open(source["path"], newline="") as file:
                rows = list(csv.DictReader(file))
            columns = list(rows[0].keys())
            warehouse.execute(f'CREATE TABLE IF NOT EXISTS "{source["table"]}" ({", ".join(columns)})')
            warehouse.executemany(
                f'INSERT INTO "{source["table"]}" VALUES ({", ".join("?" for _ in columns)})',
                [[number_or_text(row[column]) for column in columns] for row in rows],
            )
            print(f"Appended {len(rows)} rows to {source['table']}")
        elif command == "run":
            warehouse.executescript(open(arguments[0]).read())
            print(f"Ran {arguments[0]}")
        elif command == "sql":
            show(warehouse.execute(arguments[0]))
        else:
            names = warehouse.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            for (name,) in names:
                count = warehouse.execute('SELECT COUNT(*) FROM "' + name + '"').fetchone()[0]
                print(f"{name}: {count} rows")
            if not names:
                print("(the warehouse has no tables)")
        warehouse.commit()
    except sqlite3.Error as error:
        raise SystemExit(f"SQL error: {error}")
    finally:
        warehouse.close()


if __name__ == "__main__":
    main()
