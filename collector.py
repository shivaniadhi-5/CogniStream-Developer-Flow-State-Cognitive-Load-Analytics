import datetime
import sqlite3
import time
import psutil
try:
    import pygetwindow as gw
except ImportError:
    gw = None

DB_NAME = "cognistream.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS live_sessions (
            session_id TEXT,
            developer_id TEXT,
            team TEXT,
            task_type TEXT,
            start_time TEXT,
            duration_minutes REAL,
            focus_minutes REAL,
            interruptions INTEGER,
            context_switches INTEGER,
            flow_score REAL
        )
    """)
    conn.commit()
    conn.close()

def log_telemetry():
    init_db()
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    
    dev_id = "dev_local_01"
    team = "Engineering-Live"
    task_type = "Coding & Debugging"
    
    print("Starting CogniStream live telemetry collector... Press Ctrl+C to stop.")
    
    while True:
        start_time = datetime.datetime.utcnow().isoformat()
        
        # Simple tracking metrics simulation based on active state
        active_title = "Unknown IDE"
        if gw:
            try:
                active_window = gw.getActiveWindow()
                if active_window:
                    active_title = active_window.title
            except Exception:
                pass

        # Calculate mock metrics for this 1-minute window block
        duration = 1.0
        focus_mins = 0.85 if any(k in active_title.lower() for k in ["code", "terminal", "cursor", "pycharm"]) else 0.4
        interruptions = 0 if focus_mins > 0.7 else 2
        switches = 1 if "Chrome" in active_title or "Browser" in active_title else 0
        flow_score = min(100.0, max(10.0, (focus_mins * 70) + (10 - interruptions * 5)))

        cursor.execute("""
            INSERT INTO live_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            f"session_{int(time.time())}",
            dev_id,
            team,
            task_type,
            start_time,
            duration,
            focus_mins * 60, # convert to minutes representation
            interruptions,
            switches,
            flow_score
        ))
        conn.commit()
        time.sleep(60) # Log a data point every minute

if __name__ == "__main__":
    log_telemetry()