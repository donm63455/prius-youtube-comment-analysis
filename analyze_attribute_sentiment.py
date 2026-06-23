from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from janome.tokenizer import Tokenizer


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "comments_sample.csv"
OUT = ROOT / "sentiment_results"
OUT.mkdir(parents=True, exist_ok=True)

VIDEO_META = {
    "Q2iv1vTSpFM": ("owner_review", "半年所有レビュー"),
    "ttpwIaaGfjQ": ("owner_review", "半年間の正直レビュー"),
    "rF3PRQtA_lo": ("performance_review", "ワインディング試乗"),
    "gfoAKK3JqIM": ("performance_review", "公道試乗"),
    "XPq4FjFxke0": ("critical_review", "正直レビュー"),
    "VED6uQ4kg8s": ("critical_review", "8つの不満"),
}

ATTRIBUTES = {
    "design": [
        "デザイン", "外観", "見た目", "スタイル", "フォルム", "かっこ",
        "内装", "インテリア", "エクステリア", "色", "ホイール",
    ],
    "space_usability": [
        "広い", "狭い", "室内", "後席", "後部座席", "荷室", "ラゲッジ",
        "収納", "乗り降り", "車高", "実用", "ファミリー",
    ],
    "performance_comfort": [
        "走り", "加速", "速い", "遅い", "パワー", "ハンドリング",
        "乗り心地", "運転", "スポーツ", "静か", "静粛", "疲れ",
    ],
    "fuel_efficiency": [
        "燃費", "ハイブリッド", "給油", "リッター", "km/l", "低燃費",
    ],
    "price_value": [
        "価格", "値段", "高い", "安い", "割高", "コスパ", "万円",
        "高級", "手頃",
    ],
    "visibility_meter": [
        "視界", "視認", "メーター", "見やすい", "見にくい", "後方",
        "死角", "ハンドル", "ステアリング", "ピラー",
    ],
    "safety_equipment": [
        "安全", "装備", "アシスト", "支援", "センサー", "モニター",
        "ナビ", "機能", "ブレーキ", "カメラ",
    ],
    "purchase_delivery": [
        "買う", "買いたい", "欲しい", "購入", "契約", "納車", "納期",
        "注文", "検討", "乗り換え",
    ],
}

POSITIVE = [
    "良い", "いい", "最高", "素晴らしい", "満足", "好き", "かっこいい",
    "カッコいい", "快適", "楽しい", "優秀", "便利", "安心", "見やすい",
    "広い", "速い", "静か", "欲しい", "買いたい", "おすすめ", "正解",
    "気持ちいい", "凄い", "すごい", "魅力", "嬉しい",
]

NEGATIVE = [
    "悪い", "最悪", "不満", "嫌い", "ダサい", "高すぎ",
    "狭い", "遅い", "うるさい", "見にくい", "難しい", "疲れる",
    "残念", "問題", "欠点", "不便", "邪魔", "怖い", "危険",
    "いらない", "買わない", "敬遠", "落ちる", "悪化",
]

ATTRIBUTE_POLARITY = {
    "design": {
        "positive": ["良い", "いい", "好き", "かっこいい", "カッコいい", "素晴らしい", "魅力", "品がある"],
        "negative": ["悪い", "嫌い", "ダサい", "奇抜", "安っぽい", "貧乏くさい", "敬遠"],
    },
    "space_usability": {
        "positive": ["広い", "快適", "実用的", "使える", "使いやすい", "乗りやすい"],
        "negative": ["狭い", "窮屈", "乗りづらい", "使いにくい", "圧迫", "低すぎ", "届かない"],
    },
    "performance_comfort": {
        "positive": ["速い", "楽しい", "気持ちいい", "安定", "快適", "静か", "良い", "素晴らしい"],
        "negative": ["遅い", "うるさい", "疲れる", "悪い", "振り回され", "腰が痛い", "ロードノイズ"],
    },
    "fuel_efficiency": {
        "positive": ["燃費が良い", "燃費いい", "低燃費", "優秀", "伸びる", "すごい"],
        "negative": ["燃費が悪い", "燃費悪い", "燃費は落ち", "悪化"],
    },
    "price_value": {
        "positive": ["安い", "手頃", "コスパ", "お得", "価値", "納得"],
        "negative": ["高い", "高すぎ", "割高", "値上げ", "高価"],
    },
    "visibility_meter": {
        "positive": ["見やすい", "問題ない", "気にならない", "良い", "便利"],
        "negative": ["見にくい", "視界が悪い", "視界悪", "死角", "邪魔", "被る", "圧迫", "見えない"],
    },
    "safety_equipment": {
        "positive": ["安全", "安心", "便利", "進化", "優秀", "嬉しい", "良い"],
        "negative": ["危険", "事故", "うざい", "不便", "悪い", "足りない"],
    },
    "purchase_delivery": {
        "positive": ["欲しい", "買いたい", "購入", "契約", "納車", "買って良かった", "正解", "検討"],
        "negative": ["買わない", "買う気がない", "やめた", "敬遠", "いらない", "納期が長い", "待てない"],
    },
}

tokenizer = Tokenizer()


def clean_text(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", str(text))
    text = re.sub(r"[\r\n\t]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalized_text(text: str) -> str:
    """Janomeで原形を取得し、元の文章の後ろに追加する。"""
    bases = []
    for token in tokenizer.tokenize(text):
        base = token.base_form if token.base_form != "*" else token.surface
        bases.append(base)
    return text + " " + " ".join(bases)


def contains_any(text: str, words: list[str]) -> bool:
    return any(word.lower() in text.lower() for word in words)


def polarity(text: str) -> tuple[int, int, str]:
    pos = sum(text.lower().count(word.lower()) for word in POSITIVE)
    neg = sum(text.lower().count(word.lower()) for word in NEGATIVE)

    # 「問題ない」を「問題」という否定語だけで判定しないための補正
    if "問題ない" in text:
        neg = max(0, neg - 1)
        pos += 1
    if "気にならない" in text:
        neg = max(0, neg - 1)
        pos += 1

    if pos > 0 and neg > 0:
        label = "mixed"
    elif pos > neg:
        label = "positive"
    elif neg > pos:
        label = "negative"
    else:
        label = "neutral"
    return pos, neg, label


def attribute_polarity(text: str, attribute: str) -> str:
    terms = ATTRIBUTE_POLARITY[attribute]
    pos = sum(text.lower().count(word.lower()) for word in terms["positive"])
    neg = sum(text.lower().count(word.lower()) for word in terms["negative"])
    if "問題ない" in text or "気にならない" in text:
        pos += 1
        neg = max(0, neg - 1)
    if pos and neg:
        return "mixed"
    if pos:
        return "positive"
    if neg:
        return "negative"
    return "neutral"


def main() -> None:
    df = pd.read_csv(DATA)
    df["comment_text"] = df["comment_text"].map(clean_text)
    df = (
        df[df["comment_text"].str.len() >= 8]
        .drop_duplicates(["video_id", "comment_text"])
        .reset_index(drop=True)
    )
    df["video_type"] = df["video_id"].map(lambda x: VIDEO_META[x][0])
    df["video_label"] = df["video_id"].map(lambda x: VIDEO_META[x][1])
    df["analysis_text"] = df["comment_text"].map(normalized_text)

    sentiment = df["analysis_text"].map(polarity)
    df[["positive_hits", "negative_hits", "sentiment"]] = pd.DataFrame(
        sentiment.tolist(), index=df.index
    )
    for attribute, words in ATTRIBUTES.items():
        df[attribute] = df["analysis_text"].map(lambda x: contains_any(x, words))
        df[attribute + "_sentiment"] = df["analysis_text"].map(
            lambda x: attribute_polarity(x, attribute)
        )

    df.to_csv(OUT / "analyzed_comments.csv", index=False)

    # 動画タイプ別の基本感情比率
    sentiment_table = pd.crosstab(
        df["video_type"], df["sentiment"], normalize="index"
    )
    for col in ["positive", "negative", "mixed", "neutral"]:
        if col not in sentiment_table:
            sentiment_table[col] = 0.0
    sentiment_table = sentiment_table[
        ["positive", "negative", "mixed", "neutral"]
    ]
    sentiment_table.to_csv(OUT / "sentiment_by_video_type.csv")

    # 動画タイプ別の属性言及率
    mention_table = df.groupby("video_type")[list(ATTRIBUTES)].mean()
    mention_table.to_csv(OUT / "attribute_mention_rate.csv")

    # 属性に言及したコメントだけを使い、属性別の感情比率を計算
    rows = []
    for video_type, group in df.groupby("video_type"):
        for attribute in ATTRIBUTES:
            subset = group[group[attribute]]
            row = {
                "video_type": video_type,
                "attribute": attribute,
                "comments": len(subset),
                "mention_rate": len(subset) / len(group),
            }
            attribute_labels = subset[attribute + "_sentiment"]
            for label in ["positive", "negative", "mixed", "neutral"]:
                row[label + "_rate"] = (
                    (attribute_labels == label).mean() if len(subset) else 0
                )
            rows.append(row)
    attribute_sentiment = pd.DataFrame(rows)
    attribute_sentiment.to_csv(OUT / "attribute_sentiment.csv", index=False)

    # 各属性・感情について、いいね数の多いコメントを例として保存
    example_rows = []
    df["like_count"] = pd.to_numeric(df["like_count"], errors="coerce").fillna(0)
    for attribute in ATTRIBUTES:
        for label in ["positive", "negative", "mixed"]:
            subset = df[
                df[attribute] & df[attribute + "_sentiment"].eq(label)
            ].nlargest(
                5, "like_count"
            )
            for _, row in subset.iterrows():
                example_rows.append(
                    {
                        "attribute": attribute,
                        "sentiment": label,
                        "video_type": row["video_type"],
                        "like_count": row["like_count"],
                        "comment_text": row["comment_text"],
                    }
                )
    pd.DataFrame(example_rows).to_csv(
        OUT / "representative_comments.csv", index=False
    )

    # 図1：属性言及率のヒートマップ
    fig, ax = plt.subplots(figsize=(11, 4.8))
    values = mention_table.to_numpy()
    image = ax.imshow(values, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(len(ATTRIBUTES)))
    ax.set_xticklabels(
        [
            "Design", "Space", "Performance", "Fuel", "Price",
            "Visibility", "Safety/equipment", "Purchase/delivery",
        ],
        rotation=35,
        ha="right",
    )
    ax.set_yticks(range(len(mention_table)))
    ax.set_yticklabels(mention_table.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.0%}", ha="center", va="center")
    ax.set_title("Attribute mention rate by video type")
    fig.colorbar(image, ax=ax, label="Share of comments")
    fig.tight_layout()
    fig.savefig(OUT / "attribute_mention_heatmap.png", dpi=180)
    plt.close(fig)

    # 図2：基本感情比率
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sentiment_table.plot(
        kind="bar",
        stacked=True,
        color=["#4daf4a", "#e41a1c", "#ffbf00", "#bdbdbd"],
        ax=ax,
    )
    ax.set_ylabel("Share of comments")
    ax.set_xlabel("Video type")
    ax.set_title("Dictionary-based sentiment by video type")
    ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "sentiment_by_video_type.png", dpi=180)
    plt.close(fig)

    # 図3：属性別ネット感情値（ポジティブ率－ネガティブ率）
    pivot = attribute_sentiment.copy()
    pivot["net_sentiment"] = pivot["positive_rate"] - pivot["negative_rate"]
    net = pivot.pivot(
        index="video_type", columns="attribute", values="net_sentiment"
    ).reindex(columns=list(ATTRIBUTES))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    limit = max(0.3, float(np.nanmax(np.abs(net.to_numpy()))))
    image = ax.imshow(
        net.to_numpy(), cmap="RdYlGn", aspect="auto", vmin=-limit, vmax=limit
    )
    ax.set_xticks(range(len(ATTRIBUTES)))
    ax.set_xticklabels(
        [
            "Design", "Space", "Performance", "Fuel", "Price",
            "Visibility", "Safety/equipment", "Purchase/delivery",
        ],
        rotation=35,
        ha="right",
    )
    ax.set_yticks(range(len(net)))
    ax.set_yticklabels(net.index)
    for i in range(net.shape[0]):
        for j in range(net.shape[1]):
            ax.text(j, i, f"{net.iloc[i, j]:+.2f}", ha="center", va="center")
    ax.set_title("Net sentiment by attribute (positive rate - negative rate)")
    fig.colorbar(image, ax=ax, label="Net sentiment")
    fig.tight_layout()
    fig.savefig(OUT / "attribute_net_sentiment.png", dpi=180)
    plt.close(fig)

    summary = [
        "# Attribute sentiment analysis summary",
        "",
        f"- Raw comments: {len(pd.read_csv(DATA))}",
        f"- Valid unique comments: {len(df)}",
        "- Videos: 6 (2 per video type)",
        "- Method: Janome normalization + attribute dictionary + sentiment dictionary",
        "",
        "## Sentiment by video type",
        "",
        "```",
        sentiment_table.round(3).to_string(),
        "```",
        "",
        "## Attribute mention rate",
        "",
        "```",
        mention_table.round(3).to_string(),
        "```",
        "",
        "## Important limitation",
        "",
        "Dictionary matching is exploratory. Sarcasm, context and complex negation "
        "are not fully understood. Results describe the collected public comments, "
        "not all Prius owners or Japanese consumers.",
    ]
    (OUT / "analysis_summary.md").write_text("\n".join(summary), encoding="utf-8")

    print(f"raw={len(pd.read_csv(DATA))} valid={len(df)}")
    print("\nSentiment:\n", sentiment_table.round(3))
    print("\nMention rates:\n", mention_table.round(3))


if __name__ == "__main__":
    main()
