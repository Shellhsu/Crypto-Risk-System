# utils.py
from datetime import datetime, timedelta
from dateutil import parser

def is_recent(entry, days=7):
    # 优先 published_parsed
    if hasattr(entry, "published_parsed") and entry.published_parsed:
        dt = datetime(*entry.published_parsed[:6])
    else:
        # fallback
        try:
            dt = parser.parse(entry.get("published", ""))
        except:
            return True  # 没时间 → 默认保留

    return dt >= datetime.utcnow() - timedelta(days=days)



def keyword_hit(text, keywords):
    text = text.lower()
    return [k for k in keywords if k.lower() in text]
