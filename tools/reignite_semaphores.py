import sys
from multiprocessing import shared_memory

def forge_flag(name):
    try:
        shm = shared_memory.SharedMemory(name=name, create=True, size=1, track=False)
        shm.buf[0] = 1
        print(f"[+] Forged {name} (Immortalized)")
    except FileExistsError:
        print(f"[~] {name} already exists.")
    except Exception as e:
        print(f"[!] Failed to forge {name}: {e}")

if __name__ == "__main__":
    forge_flag("talos_feedback_flag")
    forge_flag("talos_sensory_lock")
