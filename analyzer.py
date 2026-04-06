import pandas as pd
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Initialize the sentiment tool
nltk.download('vader_lexicon', quiet=True)

class EngagementPredictor:
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.data = None

    def process_posts(self, post_data):
        self.data = pd.DataFrame(post_data)
        
        # 1. Sentiment Analysis (Tone)
        self.data['Sentiment'] = self.data['text'].apply(
            lambda x: self.sia.polarity_scores(x)['compound']
        )
        
        # 2. Weighted Viral Scoring (Logic: Shares are more valuable than Likes)
        self.data['Viral_Score'] = (self.data['likes'] * 1) + \
                                   (self.data['comments'] * 2) + \
                                   (self.data['shares'] * 5)
        return self.data

    def get_best_posting_time(self):
        # Grouping by hour to find the peak activity window
        stats = self.data.groupby('hour_posted')['Viral_Score'].mean().reset_index()
        best_row = stats.loc[stats['Viral_Score'].idxmax()]
        
        print(f"\n🚀 PREDICTIVE INSIGHT: Best time to post is {int(best_row['hour_posted'])}:00")
        print(f"📈 Expected Engagement Score: {best_row['Viral_Score']:.2f}")
        return stats

    def show_results(self, stats):
        plt.style.use('ggplot')
        plt.figure(figsize=(10, 5))
        plt.plot(stats['hour_posted'], stats['Viral_Score'], marker='s', color='darkblue')
        plt.title('Predicted Viral Engagement by Hour')
        plt.xlabel('Hour of Day (24hr)')
        plt.ylabel('Engagement Score')
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    # Simulated historical data
    sample_posts = [
        {"text": "Big news coming soon!", "hour_posted": 9, "likes": 200, "comments": 10, "shares": 40},
        {"text": "Our new product launch is live!", "hour_posted": 13, "likes": 1500, "comments": 200, "shares": 500},
        {"text": "Just a coffee break.", "hour_posted": 15, "likes": 50, "comments": 2, "shares": 0},
        {"text": "Check out this amazing deal!", "hour_posted": 13, "likes": 1100, "comments": 180, "shares": 450},
        {"text": "Late night update.", "hour_posted": 22, "likes": 80, "comments": 5, "shares": 2}
    ]

    engine = EngagementPredictor()
    engine.process_posts(sample_posts)
    time_data = engine.get_best_posting_time()
    engine.show_results(time_data)
