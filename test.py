import os
import logging
from datetime import datetime, timedelta
import json
import requests
from dotenv import load_dotenv

# Set up logging
logging.basicConfig(
    level=logging.DEBUG,  # Set to DEBUG for more detailed output
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

def test_twitter_search():
    """Test Twitter API search functionality."""
    # API endpoint
    url = "https://api.twitter.com/2/tweets/search/recent"
    
    # Topics to search for
    topics = [
        "Robinhood Gold Card",
        "Amex Platinum",
        "Chase Sapphire Reserve",
        "US Credit Cards",
        "Crypto rewards card",
        "Gemini credit card",
        "DeFi credit card",
        "CRO Card"
    ]
    
    all_tweets = []
    total_requests = 0
    
    # Make individual requests for each topic
    for topic in topics:
        logger.info(f"\nProcessing topic: {topic}")
        
        # Create query for single topic
        query = f'"{topic}" -is:retweet lang:en' if ' ' in topic else f'{topic} -is:retweet lang:en'
        logger.debug(f"Query: {query}")
        
        # Set up headers
        headers = {
            "Authorization": f"Bearer {os.getenv('TWITTER_ACCESS_TOKEN')}",
            "User-Agent": "CompetitiveIntelBot/1.0"
        }
        
        # Set up parameters
        yesterday = (datetime.utcnow() - timedelta(days=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
        params = {
            'query': query,
            'max_results': 100,
            'tweet.fields': 'created_at,public_metrics,author_id',
            'expansions': 'author_id',
            'user.fields': 'username,name',
            'start_time': yesterday,
            'sort_order': 'relevancy'  # Get most relevant tweets first
        }
        
        try:
            # Make the request
            logger.debug("Making request to Twitter API...")
            response = requests.get(url, headers=headers, params=params)
            total_requests += 1
            
            if response.status_code == 200:
                data = response.json()
                
                if 'data' in data:
                    topic_tweets = data['data']
                    logger.info(f"Retrieved {len(topic_tweets)} tweets for topic: {topic}")
                    
                    # Calculate engagement scores and add topic info
                    for tweet in topic_tweets:
                        metrics = tweet['public_metrics']
                        engagement_score = (
                            metrics.get('like_count', 0) +
                            metrics.get('retweet_count', 0) * 2 +
                            metrics.get('reply_count', 0) * 3 +
                            metrics.get('quote_count', 0) * 2 +
                            metrics.get('bookmark_count', 0)
                        )
                        tweet['engagement_score'] = engagement_score
                        tweet['topic'] = topic
                        all_tweets.append(tweet)
                else:
                    logger.info(f"No tweets found for topic: {topic}")
            else:
                logger.error(f"Error Response for {topic}: {response.text}")
            
            # Print rate limit info after each request
            logger.info("\nRate Limit Information:")
            for header, value in response.headers.items():
                if 'x-rate-limit' in header.lower():
                    logger.info(f"{header}: {value}")
            
        except Exception as e:
            logger.error(f"Error processing topic {topic}: {str(e)}")
    
    # Sort all tweets by engagement score
    sorted_tweets = sorted(all_tweets, key=lambda x: x['engagement_score'], reverse=True)
    
    # Print summary
    logger.info(f"\nSummary:")
    logger.info(f"Total API requests made: {total_requests}")
    logger.info(f"Total unique tweets collected: {len(all_tweets)}")
    
    # Print top 5 tweets by engagement
    logger.info("\nTop 5 tweets by engagement:")
    for i, tweet in enumerate(sorted_tweets[:5], 1):
        logger.info(f"\n{i}. Topic: {tweet['topic']}")
        logger.info(f"Text: {tweet['text']}")
        logger.info(f"Engagement Score: {tweet['engagement_score']}")
        logger.info(f"Metrics: {json.dumps(tweet['public_metrics'], indent=2)}")

if __name__ == "__main__":
    test_twitter_search()