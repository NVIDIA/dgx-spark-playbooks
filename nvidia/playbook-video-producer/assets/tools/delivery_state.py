"""Durable, project-scoped reframe delivery state. SQLite serializes writers."""
from contextlib import contextmanager, closing
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def connection():
    path = ROOT / 'data/index/delivery.sqlite3'
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute('''CREATE TABLE IF NOT EXISTS renders (
            project TEXT NOT NULL, timeline TEXT NOT NULL, output_dir TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending', job TEXT, output TEXT, error TEXT,
            PRIMARY KEY (project, timeline))''')
        yield db


def current_project():
    import resolve_op
    result = resolve_op.run('result = {"id": project.GetUniqueId(), "name": project.GetName()}')
    if not result or not result.get('id'):
        raise RuntimeError('Open a saved Resolve project before reframing or resuming delivery.')
    return result['id']


def enqueue(project, timeline, output_dir):
    with connection() as db:
        old = db.execute('SELECT state FROM renders WHERE project=? AND timeline=?',
                         (project, timeline)).fetchone()
        if old and old['state'] in ('starting', 'rendering'):
            raise RuntimeError(f'{timeline} has an unfinished render; finish delivery before reframing it again.')
        db.execute('INSERT OR REPLACE INTO renders(project,timeline,output_dir) VALUES (?,?,?)',
                   (project, timeline, str(output_dir)))


def entries(project):
    with connection() as db:
        return [dict(row) for row in db.execute('SELECT * FROM renders WHERE project=? ORDER BY rowid', (project,))]


def has_entries():
    if not (ROOT / 'data/index/delivery.sqlite3').is_file():
        return False
    with connection() as db:
        return db.execute('SELECT 1 FROM renders LIMIT 1').fetchone() is not None


def claim(project, timeline):
    with connection() as db:
        return db.execute("UPDATE renders SET state='starting',error=NULL WHERE project=? AND timeline=? AND state='pending'",
                          (project, timeline)).rowcount == 1


def update(project, timeline, state, *, job=None, output=None, error=None):
    with connection() as db:
        db.execute('UPDATE renders SET state=?,job=?,output=?,error=? WHERE project=? AND timeline=?',
                   (state, job, output, error, project, timeline))


def delivered(project, timelines):
    with connection() as db:
        db.executemany("DELETE FROM renders WHERE project=? AND timeline=? AND state='complete'",
                       [(project, name) for name in timelines])
