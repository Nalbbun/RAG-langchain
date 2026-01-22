# database.py 
import sqlite3

class DBConnection:
    """SQLite DB 연결을 관리하는 Context Manager"""
    def __init__(self, db_name="reviews.db"):
        self.db_name = db_name
        self.conn = None

    def __enter__(self):
        self.conn = sqlite3.connect(self.db_name)
        return self.conn

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.conn:
            self.conn.close()

def init_schema(db_name="reviews.db"):
    """테이블 초기 생성"""
    with sqlite3.connect(db_name) as conn:
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS parsed_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_name TEXT,
                full_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.commit()
