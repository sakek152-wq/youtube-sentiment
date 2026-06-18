from googleapiclient.discovery import build
from transformers import pipeline

# ここに自分のAPIキーを入れる
API_KEY = "AIzaSyBvMBOhVauNMDBuQLhul6B0snTQk1LvvpY"

# 感情分析の準備
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="koheiduck/bert-japanese-finetuned-sentiment"
)

def get_comments(video_id, max_comments=50):
    youtube = build("youtube", "v3", developerKey=API_KEY)
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=max_comments,
        textFormat="plainText"
    )
    response = request.execute()
    
    comments = []
    for item in response["items"]:
        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        comments.append(comment)
    return comments

def analyze_comments(comments):
    results = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0}
    for comment in comments:
        try:
            result = sentiment_analyzer(comment[:512])[0]
            label = result["label"]
            results[label] = results.get(label, 0) + 1
        except:
            pass
    return results

if __name__ == "__main__":
    video_url = input("YouTubeのURLを入力してください: ")
    video_id = video_url.split("v=")[-1].split("&")[0]
    
    print("コメントを取得中...")
    comments = get_comments(video_id)
    print(f"{len(comments)}件のコメントを取得しました")
    
    print("感情分析中...")
    results = analyze_comments(comments)
    
    print("\n=== 結果 ===")
    total = sum(results.values())
    for label, count in results.items():
        percent = round(count / total * 100) if total > 0 else 0
        print(f"{label}: {count}件 ({percent}%)")