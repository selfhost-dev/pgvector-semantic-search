import os, sys
import psycopg
from dotenv import load_dotenv

load_dotenv()
c = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)

if len(sys.argv) > 1:
    pid = int(sys.argv[1])
    print(pid, c.execute("select pg_terminate_backend(%s)", (pid,)).fetchone()[0])
else:
    rows = c.execute(
        "select pid, state, now() - query_start, left(query, 60) "
        "from pg_stat_activity "
        "where datname = 'postgres' and pid <> pg_backend_pid()"
    ).fetchall()
    for r in rows:
        print(r)
    print(len(rows), "other sessions")