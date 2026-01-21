from urllib.parse import quote

# Encode password (because it has @)
PASSWORD = quote("lloyds@123")

CAMERAS = {
    "gate": {
        "rtsp": f"rtsp://aditya:{PASSWORD}@192.168.2.173:554/Streaming/Channels/101",
        "save_dir": "dataset/raw/gate",
        "cooldown": 6  # seconds
    }
}
