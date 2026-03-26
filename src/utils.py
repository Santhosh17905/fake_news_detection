import sqlite3
from datetime import datetime
from newspaper import Article

def extract_from_url(url):
    article = Article(url)
    article.download()
    article.parse()
    return article.text

def init_db():
    conn = sqlite3.connect("database/history.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            prediction TEXT,
            probability REAL,
            date TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_history(text, prediction, probability):
    conn = sqlite3.connect("database/history.db")
    c = conn.cursor()
    c.execute("INSERT INTO history (text, prediction, probability, date) VALUES (?, ?, ?, ?)",
              (text, prediction, probability, datetime.now()))
    conn.commit()
    conn.close()

def fetch_history():
    conn = sqlite3.connect("database/history.db")
    c = conn.cursor()
    c.execute("SELECT * FROM history ORDER BY id DESC")
    data = c.fetchall()
    conn.close()
    return data