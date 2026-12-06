"""Execute the five documented OLAP queries and export their results."""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parent


def main():
    db = ROOT / 'data' / 'complaints.duckdb'
    if not db.is_file():
        raise FileNotFoundError('Run prepare.py first')
    out = ROOT / 'results' / 'olap'
    out.mkdir(parents=True, exist_ok=True)
    names = ['rollup', 'drilldown', 'slice', 'dice', 'pivot']
    with duckdb.connect(str(db), read_only=True) as con:
        statements = con.extract_statements((ROOT / 'olap.sql').read_text())
        if len(statements) != len(names):
            raise RuntimeError('Expected five OLAP queries')
        for name, stmt in zip(names, statements):
            frame = con.execute(stmt.query).df()
            frame.to_csv(out / f'{name}.csv', index=False)
            print(f'{name}: {len(frame)} rows')


if __name__ == '__main__':
    main()
