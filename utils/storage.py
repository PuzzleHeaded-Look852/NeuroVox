import json
import os
from datetime import datetime
import numpy as np
import pandas as pd

DB_FILE = "data/database.json"
BACKUP_DIR = "data/backups"

# --- THE FIX: CUSTOM ENCODER ---
class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)

def init_db():
    """Initialize database with proper error handling."""
    # Create data folder
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # Create backups folder
    if not os.path.exists(BACKUP_DIR):
        os.makedirs(BACKUP_DIR)
    
    # Create or reset database file if corrupted
    if not os.path.exists(DB_FILE) or os.stat(DB_FILE).st_size == 0:
        with open(DB_FILE, 'w') as f:
            json.dump([], f)

def save_session(session_data):
    """Save session with automatic backup."""
    init_db()
    
    try:
        with open(DB_FILE, 'r') as f:
            history = json.load(f)
    except json.JSONDecodeError:
        history = []
        print("Warning: Database was corrupted. Starting fresh.")
    
    # Add timestamp and session ID
    session_data['date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    session_data['session_id'] = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Append to history
    history.append(session_data)
    
    # Save to main database using the CUSTOM ENCODER
    with open(DB_FILE, 'w') as f:
        json.dump(history, f, indent=4, cls=NumpyEncoder)
    
    # Create automatic backup every 5 sessions
    if len(history) % 5 == 0:
        create_backup(history)
    
    return session_data['session_id']

def load_history():
    """Load session history with error recovery."""
    init_db()
    
    try:
        with open(DB_FILE, 'r') as f:
            history = json.load(f)
            return history
    except json.JSONDecodeError:
        print("Error: Could not read database. Attempting recovery from backup...")
        return recover_from_backup()

def create_backup(history):
    """Create timestamped backup."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = os.path.join(BACKUP_DIR, f"backup_{timestamp}.json")
    
    with open(backup_file, 'w') as f:
        json.dump(history, f, indent=4, cls=NumpyEncoder)
    
    # Keep only last 10 backups
    cleanup_old_backups()

def cleanup_old_backups():
    """Remove old backups, keeping only the 10 most recent."""
    try:
        backups = sorted([f for f in os.listdir(BACKUP_DIR) if f.startswith('backup_')])
        if len(backups) > 10:
            for old_backup in backups[:-10]:
                os.remove(os.path.join(BACKUP_DIR, old_backup))
    except Exception:
        pass

def recover_from_backup():
    """Attempt to recover data from most recent backup."""
    if not os.path.exists(BACKUP_DIR):
        return []
    
    try:
        backups = sorted([f for f in os.listdir(BACKUP_DIR) if f.startswith('backup_')])
        if not backups:
            return []
        
        latest_backup = os.path.join(BACKUP_DIR, backups[-1])
        with open(latest_backup, 'r') as f:
            recovered_data = json.load(f)
            print(f"Successfully recovered {len(recovered_data)} sessions from backup.")
            return recovered_data
    except:
        return []

def export_to_csv(output_path="data/export.csv"):
    """Export all session data to CSV for analysis."""
    history = load_history()
    
    if not history:
        return None
    
    # Flatten data for CSV
    rows = []
    for session in history:
        row = {
            'date': session['date'],
            'session_id': session.get('session_id', 'N/A'),
            'risk_score': session['risk']['score'],
            'risk_level': session['risk']['level'],
            'speech_rate': session['features']['acoustic']['speech_rate'],
            'pause_ratio': session['features']['acoustic']['pause_ratio'],
            'concept_score': session['features']['advanced']['concept_score'],
            'coherence_score': session['features']['advanced']['coherence_score'],
            'ttr': session['features']['linguistic']['ttr'],
            'word_count': session['features'].get('word_count', 0),
            'flags': '; '.join(session['risk']['flags'])
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    
    return output_path

def get_statistics():
    """Calculate aggregate statistics across all sessions."""
    history = load_history()
    
    if not history:
        return None
    
    risk_scores = [h['risk']['score'] for h in history]
    speech_rates = [h['features']['acoustic']['speech_rate'] for h in history]
    concept_scores = [h['features']['advanced']['concept_score'] for h in history]
    
    stats = {
        'total_sessions': len(history),
        'avg_risk_score': sum(risk_scores) / len(risk_scores),
        'min_risk_score': min(risk_scores),
        'max_risk_score': max(risk_scores),
        'avg_speech_rate': sum(speech_rates) / len(speech_rates),
        'avg_concept_recall': sum(concept_scores) / len(concept_scores),
        'first_session': history[0]['date'],
        'last_session': history[-1]['date'],
        'trend': 'improving' if len(history) > 1 and risk_scores[-1] < risk_scores[0] else 'declining' if len(history) > 1 and risk_scores[-1] > risk_scores[0] else 'stable'
    }
    
    return stats
