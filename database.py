"""
database.py — MySQL (asosiy) + SQLite (fallback) integratsiya
"""
import os
import sqlite3
import datetime
import warnings
warnings.filterwarnings('ignore')

try:
    import mysql.connector
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False

# ── MySQL sozlamalari (environment variables orqali) ──────────────────────
MYSQL_CONFIG = {
    'host':     os.getenv('DB_HOST',     'localhost'),
    'port':     int(os.getenv('DB_PORT', '3306')),
    'user':     os.getenv('DB_USER',     'root'),
    'password': os.getenv('DB_PASSWORD', ''),
    'database': os.getenv('DB_NAME',     'cardio_db'),
}

SQLITE_PATH = 'cardio_predictions.db'

CREATE_TABLE_SQLITE = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT,
    age         INTEGER,
    gender      INTEGER,
    height      INTEGER,
    weight      REAL,
    bmi         REAL,
    ap_hi       INTEGER,
    ap_lo       INTEGER,
    cholesterol INTEGER,
    gluc        INTEGER,
    smoke       INTEGER,
    alco        INTEGER,
    active      INTEGER,
    prediction  INTEGER,
    probability REAL,
    risk_level  TEXT
)
"""

CREATE_TABLE_MYSQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    created_at  DATETIME,
    age         INT,
    gender      TINYINT,
    height      INT,
    weight      FLOAT,
    bmi         FLOAT,
    ap_hi       INT,
    ap_lo       INT,
    cholesterol TINYINT,
    gluc        TINYINT,
    smoke       TINYINT,
    alco        TINYINT,
    active      TINYINT,
    prediction  TINYINT,
    probability FLOAT,
    risk_level  VARCHAR(32)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


class DB:
    def __init__(self):
        self.use_mysql = False
        self._mysql_conn = None
        self._init()

    def _init(self):
        # MySQL urinish
        if MYSQL_AVAILABLE:
            try:
                conn = mysql.connector.connect(
                    host=MYSQL_CONFIG['host'],
                    port=MYSQL_CONFIG['port'],
                    user=MYSQL_CONFIG['user'],
                    password=MYSQL_CONFIG['password'],
                )
                cur = conn.cursor()
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{MYSQL_CONFIG['database']}` "
                            f"CHARACTER SET utf8mb4;")
                cur.execute(f"USE `{MYSQL_CONFIG['database']}`;")
                cur.execute(CREATE_TABLE_MYSQL)
                conn.commit()
                self._mysql_conn = conn
                self.use_mysql = True
                return
            except Exception:
                pass

        # SQLite fallback
        conn = sqlite3.connect(SQLITE_PATH)
        conn.execute(CREATE_TABLE_SQLITE)
        conn.commit()
        conn.close()

    def _sqlite(self):
        return sqlite3.connect(SQLITE_PATH)

    def save(self, user_input: dict, result: dict) -> bool:
        """Bashorat natijasini saqlaydi."""
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        vals = (
            now,
            int(user_input.get('age_years', 0)),
            int(user_input.get('gender', 1)),
            int(user_input.get('height', 0)),
            float(user_input.get('weight', 0)),
            float(user_input.get('bmi', 0)),
            int(user_input.get('ap_hi', 0)),
            int(user_input.get('ap_lo', 0)),
            int(user_input.get('cholesterol', 1)),
            int(user_input.get('gluc', 1)),
            int(user_input.get('smoke', 0)),
            int(user_input.get('alco', 0)),
            int(user_input.get('active', 1)),
            int(result.get('prediction', 0)),
            float(result.get('probability', 0)),
            result.get('risk_level', ''),
        )

        sql_sqlite = """INSERT INTO predictions
            (created_at, age, gender, height, weight, bmi, ap_hi, ap_lo,
             cholesterol, gluc, smoke, alco, active, prediction, probability, risk_level)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""

        sql_mysql = sql_sqlite.replace('?', '%s')

        if self.use_mysql:
            try:
                cur = self._mysql_conn.cursor()
                cur.execute(sql_mysql, vals)
                self._mysql_conn.commit()
                return True
            except Exception as e:
                print(f"MySQL saqlash xatosi: {e}")
                return False
        else:
            try:
                conn = self._sqlite()
                conn.execute(sql_sqlite, vals)
                conn.commit()
                conn.close()
                return True
            except Exception as e:
                print(f"SQLite saqlash xatosi: {e}")
                return False

    def history(self, limit=100):
        """Oxirgi bashoratlarni qaytaradi."""
        sql = f"""SELECT id, created_at, age, gender, height, weight, bmi,
                         ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active,
                         prediction, probability, risk_level
                  FROM predictions ORDER BY id DESC LIMIT {limit}"""

        if self.use_mysql:
            try:
                cur = self._mysql_conn.cursor(dictionary=True)
                cur.execute(sql)
                return cur.fetchall()
            except Exception:
                return []
        else:
            try:
                conn = self._sqlite()
                conn.row_factory = sqlite3.Row
                rows = [dict(r) for r in conn.execute(sql).fetchall()]
                conn.close()
                return rows
            except Exception:
                return []

    def stats(self):
        """Umumiy statistika."""
        sql = """SELECT COUNT(*) as total,
                        SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) as positive,
                        SUM(CASE WHEN prediction=0 THEN 1 ELSE 0 END) as negative,
                        AVG(probability) as avg_prob
                 FROM predictions"""
        if self.use_mysql:
            try:
                cur = self._mysql_conn.cursor(dictionary=True)
                cur.execute(sql)
                return cur.fetchone() or {}
            except Exception:
                return {}
        else:
            try:
                conn = self._sqlite()
                conn.row_factory = sqlite3.Row
                row = conn.execute(sql).fetchone()
                conn.close()
                return dict(row) if row else {}
            except Exception:
                return {}

    @property
    def backend(self):
        return "MySQL" if self.use_mysql else "SQLite"


_db = None

def get_db() -> DB:
    global _db
    if _db is None:
        _db = DB()
    return _db
