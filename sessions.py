from sqlite3 import Connection


def get_last_session(conn: Connection) -> str | None:
    ensure_session_table(conn)
    row = conn.execute("SELECT thread_id FROM cli_session WHERE id = 1").fetchone()
    return row[0] if row else None


def remember_session(conn: Connection, thread_id: str) -> None:
    with conn:
        ensure_session_table(conn)
        conn.execute(
            "INSERT INTO cli_session (id, thread_id) VALUES (1, ?) "
            "ON CONFLICT(id) DO UPDATE SET thread_id = excluded.thread_id",
            (thread_id,),
        )


def ensure_session_table(conn: Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cli_session (id INTEGER PRIMARY KEY CHECK (id = 1), "
        "thread_id TEXT NOT NULL)"
    )
