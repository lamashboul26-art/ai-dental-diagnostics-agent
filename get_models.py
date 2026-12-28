"""Download the trained model files from the GitHub release (v1.0).

Run by setup.bat. Files that already exist are skipped.
"""
import os
import sys
import urllib.request

URL = "https://github.com/lamashboul26-art/ai-dental-diagnostics-agent/releases/download/v1.0/"
MODELS = ["best.pt", "best_perio.pt", "best_dentex.pt", "best_bone.pt", "best_teeth.pt",
          "best_crack.pt", "best_wear.pt", "best_fc.pt", "sam2.1_t.pt"]


def download(name):
    tmp = name + ".part"
    with urllib.request.urlopen(URL + name) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {name}: {done * 100 // total}%", end="", flush=True)
    os.replace(tmp, name)
    print(f"\r  {name}: done   ")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    failed = []
    for name in MODELS:
        if os.path.exists(name):
            print(f"  {name} is already here.")
            continue
        try:
            download(name)
        except Exception as e:  # network error, file missing on the release, ...
            print(f"\n  Could not download {name}: {e}")
            if os.path.exists(name + ".part"):
                os.remove(name + ".part")
            failed.append(name)
    if failed:
        print("Missing models: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
