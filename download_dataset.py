from pathlib import Path
import zipfile
import requests

ARTICLE_ID = 1512427
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

def main():
    response = requests.get(
        f"https://api.figshare.com/v2/articles/{ARTICLE_ID}", timeout=60
    )
    response.raise_for_status()
    article = response.json()
    print("Dataset:", article.get("title"))
    print("Figshare licence metadata:", article.get("license", {}).get("name", "Check source page"))
    for item in article.get("files", []):
        target = RAW / item["name"]
        if target.exists() and target.stat().st_size == item.get("size"):
            print("Already downloaded:", target.name)
            continue
        print("Downloading:", item["name"])
        with requests.get(item["download_url"], stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(target, "wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if target.suffix.lower() == ".zip":
            print("Extracting:", target.name)
            with zipfile.ZipFile(target) as zf:
                zf.extractall(RAW)
    print("Download complete. Check data/raw for .mat files.")

if __name__ == "__main__":
    main()
