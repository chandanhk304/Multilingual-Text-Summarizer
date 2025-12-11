import os, time

def cleanup_audio_files(directory="static/audio", age_limit=3600): 
    if not os.path.isdir(directory):
        print(f"Directory {directory} does not exist. Skipping cleanup.")
        return
        
    now = time.time()
    
    for fn in os.listdir(directory):
        if fn.startswith("tts_") and fn.endswith(".mp3"):
            fp = os.path.join(directory, fn)
            try:
                if now - os.path.getmtime(fp) > age_limit:
                    os.remove(fp)
                    print("Deleted old audio file:", fp)
            except Exception as e:
                print(f"Failed to delete {fp}: {e}")

if __name__ == "__main__":
    cleanup_audio_files(directory="static/audio")