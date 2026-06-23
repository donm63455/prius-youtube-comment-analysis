from pathlib import Path
import csv
import json
import os
from urllib.parse import urlencode
from urllib.request import urlopen


VIDEOS = [
    ("Q2iv1vTSpFM", "owner_review"),
    ("ttpwIaaGfjQ", "owner_review"),
    ("rF3PRQtA_lo", "performance_review"),
    ("gfoAKK3JqIM", "performance_review"),
    ("XPq4FjFxke0", "critical_review"),
    ("VED6uQ4kg8s", "critical_review"),
]
MAX_PER_VIDEO = 200  # 1動画あたりの取得上限
OUT = Path(__file__).resolve().parent / "data" / "comments_api.csv"


def get_comments(video_id: str, api_key: str) -> list[dict]:
    comments = []
    next_page = None

    while len(comments) < MAX_PER_VIDEO:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(100, MAX_PER_VIDEO - len(comments)),
            "order": "relevance",
            "textFormat": "plainText",
            "key": api_key,
        }
        if next_page:
            params["pageToken"] = next_page

        url = "https://www.googleapis.com/youtube/v3/commentThreads?" + urlencode(params)
        with urlopen(url) as response:
            data = json.load(response)

        for item in data.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append(
                {
                    "video_id": video_id,
                    "like_count": snippet.get("likeCount", 0),
                    "published_at": snippet.get("publishedAt", ""),
                    "comment_text": snippet.get("textDisplay", ""),
                }
            )

        next_page = data.get("nextPageToken")
        if not next_page:
            break

    return comments


def main() -> None:
    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        raise SystemExit("環境変数 YOUTUBE_API_KEY を設定してください。")

    all_comments = []
    for video_id, video_type in VIDEOS:
        comments = get_comments(video_id, api_key)
        for comment in comments:
            comment["video_type"] = video_type
            all_comments.append(comment)
        print(video_id, len(comments), "件")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "video_id", "video_type", "like_count",
                "published_at", "comment_text",
            ],
        )
        writer.writeheader()
        writer.writerows(all_comments)

    print(f"合計{len(all_comments)}件を保存しました: {OUT}")


if __name__ == "__main__":
    main()
