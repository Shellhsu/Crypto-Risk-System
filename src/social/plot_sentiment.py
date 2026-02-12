import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import scienceplots

# ======================
# 论文级全局风格
# ======================
plt.style.use(['science', 'no-latex'])
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

def plot_hourly_sentiment(csv_file):
    # ----------------------
    # 1. 数据加载
    # ----------------------
    df = pd.read_csv(csv_file)
    df['hour'] = pd.to_datetime(df['hour'])
    df = df.sort_values('hour')

    # 仅用于可视化的轻微平滑
    df['bullish_smooth'] = df['prob_bullish'].rolling(3, min_periods=1).mean()
    df['bearish_smooth'] = df['prob_bearish'].rolling(3, min_periods=1).mean()

    # ----------------------
    # 2. 创建双 panel
    # ----------------------
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(15, 8),
        sharex=True,
        gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08}
    )

    # ======================
    # Panel A：情绪趋势
    # ======================
    ax1.plot(
        df['hour'], df['bullish_smooth'],
        label='Bullish Sentiment',
        linewidth=2.2
    )

    ax1.plot(
        df['hour'], df['bearish_smooth'],
        label='Bearish Sentiment',
        linewidth=2.2
    )

    ax1.set_ylabel('Sentiment Probability')
    ax1.set_ylim(0, 1)
    ax1.legend(loc='upper left', frameon=False)

    # ---- Shill 异常：vertical cue（论文常用）
    shill_events = df[df['shill_suspect'] > 0]
    for t in shill_events['hour']:
        ax1.axvline(
            t,
            color='goldenrod',
            linestyle='--',
            linewidth=1.2,
            alpha=0.6
        )

    # ======================
    # Panel B：社会共识强度
    # ======================
    ax2.bar(
        df['hour'],
        df['score'],
        width=0.03,
        alpha=0.6
    )

    ax2.set_ylabel('Engagement\n(Score)')
    ax2.set_ylim(0, df['score'].max() * 1.3)

    # ======================
    # 时间轴与排版
    # ======================
    ax2.xaxis.set_major_formatter(DateFormatter('%m-%d %H:%M'))
    plt.xticks(rotation=35, ha='right')

    fig.suptitle(
        'Social Media Sentiment Dynamics and Shill Activity Detection',
        fontsize=16,
        y=0.96
    )

    plt.tight_layout()
    plt.savefig('figure3_sentiment.pdf', bbox_inches='tight')
    plt.savefig('figure3_sentiment.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("已生成论文级图像：sentiment_analysis_plot.png")

if __name__ == "__main__":
    plot_hourly_sentiment('data/reddit_posts_hourly.csv')
