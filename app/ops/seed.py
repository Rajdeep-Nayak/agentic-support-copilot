"""Create the orders schema and load demo data. Usage: python -m app.ops.seed"""

from app import db
from app.ops import store

if __name__ == "__main__":
    with db.connect() as conn:
        store.init_schema(conn)
        store.seed(conn)
    print("Seeded customers C001-C003 with demo orders.")
