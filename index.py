import os
import logging
from datetime import datetime, timedelta
from typing import List, Dict
import json
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from newsapi import NewsApiClient
import praw
from openai import OpenAI
import time

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('competitive_intel.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
logger.info("Environment variables loaded")

# Initialize API clients
try:
    newsapi = NewsApiClient(api_key=os.getenv('NEWSAPI_KEY'))
    reddit = praw.Reddit(
        client_id=os.getenv('REDDIT_CLIENT_ID'),
        client_secret=os.getenv('REDDIT_CLIENT_SECRET'),
        user_agent='CompetitiveIntelScript/1.0'
    )
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    logger.info("API clients initialized successfully")
except Exception as e:
    logger.error(f"Error initializing API clients: {str(e)}")
    raise

# Configuration
TOPICS_OF_INTEREST = [
    "Robinhood Gold Card",
    "Amex Platinum",
    "Chase Sapphire Reserve",
    "US Credit Cards",
    "Crypto rewards card",
    "Gemini credit card",
    "DeFi credit card",
    "CRO Card"
]

EMAIL_RECIPIENTS = os.getenv('EMAIL_RECIPIENTS', '').split(',')  # Comma-separated list in .env

# Maximum number of parallel threads for processing chunks
MAX_WORKERS = 20  # Adjust based on your OpenAI API rate limits

def fetch_article_content(url: str) -> str:
    """Fetch and extract the main content from a URL."""
    logger.debug(f"Fetching content from URL: {url}")
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text(separator='\n', strip=True)
        
        # Clean up text (remove extra newlines and spaces)
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        truncated_text = text[:5000]  # Limit content length
        logger.debug(f"Successfully fetched and processed content from {url} (length: {len(truncated_text)} chars)")
        return truncated_text
    except Exception as e:
        logger.error(f"Error fetching content from {url}: {str(e)}")
        return ""

def is_credit_card_related(title: str, content: str) -> bool:
    """Check if the content is related to credit cards using GPT-4-mini."""
    try:
        # Prepare a concise version of the content to minimize token usage
        truncated_content = content[:1000]  # Use first 1000 chars for context
        
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": """You are a content filter that determines if text is related to credit cards.
                    Consider content related if it discusses:
                    - Credit card products, features, or benefits
                    - Credit card rewards, points, or cashback
                    - Credit card issuers or payment networks
                    - Credit card applications or approvals
                    - Credit card regulations or policies
                    
                    Respond with ONLY "true" or "false"."""
                },
                {
                    "role": "user",
                    "content": f"Title: {title}\n\nContent: {truncated_content}"
                }
            ]
        )
        
        result = response.choices[0].message.content.strip().lower()
        return result == "true"
        
    except Exception as e:
        logger.error(f"Error in GPT filtering: {str(e)}")
        # If GPT fails, be inclusive rather than exclusive
        return True

def get_news_articles(topic: str) -> List[Dict]:
    """Fetch news articles for a given topic from the last 7 days."""
    logger.info(f"Fetching news articles for topic: {topic}")
    seven_days_ago = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
    
    try:
        articles = newsapi.get_everything(
            q=topic,
            from_param=seven_days_ago,
            language='en',
            sort_by='relevancy'
        )
        logger.debug(f"Found {len(articles.get('articles', []))} articles for topic: {topic}")
        
        enriched_articles = []
        for i, article in enumerate(articles.get('articles', []), 1):
            if article.get('url'):
                logger.debug(f"Processing article {i}/{len(articles.get('articles', []))}: {article.get('title', 'No title')}")
                content = fetch_article_content(article['url'])
                if content and is_credit_card_related(article.get('title', ''), content):
                    article['full_content'] = content
                    enriched_articles.append(article)
                    logger.debug(f"Added relevant article: {article.get('title', 'No title')}")
                else:
                    logger.debug(f"Skipped non-credit-card related article: {article.get('title', 'No title')}")
        
        logger.info(f"Successfully processed {len(enriched_articles)} relevant articles for topic: {topic}")
        return enriched_articles
    except Exception as e:
        logger.error(f"Error fetching news articles for topic {topic}: {str(e)}")
        return []

def get_reddit_posts(topic: str) -> List[Dict]:
    """Fetch Reddit posts for a given topic from the last 7 days."""
    logger.info(f"Fetching Reddit posts for topic: {topic}")
    all_posts = []
    
    try:
        # Use site-wide search instead of per-subreddit search
        logger.debug(f"Performing site-wide search for: {topic}")
        
        # Search across all of Reddit with a limit of 100 posts
        for post in reddit.subreddit('all').search(
            query=topic,
            time_filter='week',
            sort='relevance',
            limit=100  # Limit to 100 posts per topic
        ):
            try:
                # Calculate engagement score
                engagement_score = post.score + len(post.comments.list())
                
                # Check if post is credit card related before adding
                if is_credit_card_related(post.title, post.selftext):
                    all_posts.append({
                        'title': post.title,
                        'url': f'https://reddit.com{post.permalink}',
                        'created_utc': post.created_utc,
                        'score': post.score,
                        'subreddit': post.subreddit.display_name,
                        'engagement_score': engagement_score,
                        'post_obj': post
                    })
                    logger.debug(f"Added relevant post from r/{post.subreddit.display_name}: {post.title} (engagement score: {engagement_score})")
                else:
                    logger.debug(f"Skipped non-credit-card related post from r/{post.subreddit.display_name}: {post.title}")
            except Exception as e:
                logger.error(f"Error processing Reddit post {post.id}: {str(e)}")
        
        # Sort posts by engagement score and take top 10
        top_posts = sorted(all_posts, key=lambda x: x['engagement_score'], reverse=True)[:10]
        logger.debug(f"Selected top {len(top_posts)} posts by engagement from {len(all_posts)} total posts")
        
        # Process the content for top posts
        processed_posts = []
        for post_data in top_posts:
            try:
                post = post_data['post_obj']
                post.comments.replace_more(limit=0)  # Flatten comment tree
                comments_text = "\n".join([comment.body for comment in post.comments.list()[:5]])
                
                processed_post = {
                    'title': post_data['title'],
                    'url': post_data['url'],
                    'created_utc': post_data['created_utc'],
                    'score': post_data['score'],
                    'subreddit': post_data['subreddit'],  # Include subreddit in processed post
                    'engagement_score': post_data['engagement_score'],
                    'full_content': f"Title: {post.title}\nSubreddit: r/{post_data['subreddit']}\nContent: {post.selftext}\nTop Comments:\n{comments_text}"
                }
                processed_posts.append(processed_post)
                logger.debug(f"Processed post content from r/{post_data['subreddit']}: {post.title}")
            except Exception as e:
                logger.error(f"Error processing content for post {post_data['url']}: {str(e)}")
        
        logger.info(f"Successfully processed {len(processed_posts)} Reddit posts for topic: {topic}")
        return processed_posts
    except Exception as e:
        logger.error(f"Error fetching Reddit posts for topic {topic}: {str(e)}")
        return []

def get_twitter_posts(topics):
    """Get relevant Twitter posts for each topic."""
    url = "https://api.twitter.com/2/tweets/search/recent"
    all_tweets = []
    total_requests = 0
    
    # Make individual requests for each topic
    for topic in topics:
        logging.info(f"Processing Twitter topic: {topic}")
        
        # Create query for single topic
        query = f'"{topic}" -is:retweet lang:en' if ' ' in topic else f'{topic} -is:retweet lang:en'
        
        # Set up headers
        headers = {
            "Authorization": f"Bearer {os.getenv('TWITTER_ACCESS_TOKEN')}",
            "User-Agent": "CompetitiveIntelBot/1.0"
        }
        
        # Set up parameters
        seven_days_ago = (datetime.utcnow() - timedelta(days=7)).strftime('%Y-%m-%dT%H:%M:%SZ')
        params = {
            'query': query,
            'max_results': 100,
            'tweet.fields': 'created_at,public_metrics,author_id',
            'expansions': 'author_id',
            'user.fields': 'username,name',
            'start_time': seven_days_ago,
            'sort_order': 'relevancy'  # Get most relevant tweets first
        }
        
        try:
            # Make the request
            response = requests.get(url, headers=headers, params=params)
            total_requests += 1
            
            if response.status_code == 200:
                data = response.json()
                
                if 'data' in data:
                    topic_tweets = data['data']
                    logging.info(f"Retrieved {len(topic_tweets)} tweets for topic: {topic}")
                    
                    # Calculate engagement scores and process tweets
                    for tweet in topic_tweets:
                        metrics = tweet['public_metrics']
                        engagement_score = (
                            metrics.get('like_count', 0) +
                            metrics.get('retweet_count', 0) * 2 +
                            metrics.get('reply_count', 0) * 3 +
                            metrics.get('quote_count', 0) * 2 +
                            metrics.get('bookmark_count', 0)
                        )
                        
                        # Create post object
                        post = {
                            'title': f"Tweet about {topic}",
                            'text': tweet['text'],
                            'url': f"https://twitter.com/i/web/status/{tweet['id']}",
                            'source': 'Twitter',
                            'engagement_score': engagement_score,
                            'topic': topic,
                            'created_at': tweet['created_at']
                        }
                        all_tweets.append(post)
                else:
                    logging.info(f"No tweets found for topic: {topic}")
            else:
                logging.error(f"Error Response for {topic}: {response.text}")
            
            # Log rate limit info
            for header, value in response.headers.items():
                if 'x-rate-limit' in header.lower():
                    logging.info(f"{header}: {value}")
            
        except Exception as e:
            logging.error(f"Error processing Twitter topic {topic}: {str(e)}")
    
    # Sort tweets by engagement score
    sorted_tweets = sorted(all_tweets, key=lambda x: x['engagement_score'], reverse=True)
    
    # Log summary
    logging.info(f"Twitter Summary:")
    logging.info(f"Total API requests made: {total_requests}")
    logging.info(f"Total unique tweets collected: {len(all_tweets)}")
    
    return sorted_tweets

# Add cache for rate limit tracking
cache = {}

def chunk_content(content: Dict[str, List[Dict]], max_items_per_chunk: int = 5) -> List[Dict]:
    """Split content into smaller chunks that won't exceed the context window."""
    chunks = []
    current_chunk = {'news': [], 'reddit': [], 'twitter': []}
    
    # Combine and shuffle all items to get a good mix in each chunk
    all_items = []
    for article in content.get('news', []):
        all_items.append(('news', article))
    for post in content.get('reddit', []):
        all_items.append(('reddit', post))
    for tweet in content.get('twitter', []):
        all_items.append(('twitter', tweet))
    
    # Process items into chunks
    for source_type, item in all_items:
        current_chunk[source_type].append(item)
        
        # Check if current chunk is full
        total_items = len(current_chunk['news']) + len(current_chunk['reddit']) + len(current_chunk['twitter'])
        if total_items >= max_items_per_chunk:
            chunks.append(current_chunk)
            current_chunk = {'news': [], 'reddit': [], 'twitter': []}
    
    # Add the last chunk if it has any items
    if current_chunk['news'] or current_chunk['reddit'] or current_chunk['twitter']:
        chunks.append(current_chunk)
    
    return chunks

def process_chunk(chunk: Dict, chunk_num: int, total_chunks: int) -> Dict:
    """Process a single content chunk and return its summary."""
    try:
        logger.debug(f"Processing chunk {chunk_num}/{total_chunks}")
        content_text = json.dumps(chunk, indent=2)
        
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": """You are a strategic product insights analyst preparing weekly actionable intelligence for a Chief Product Officer at a major US-based crypto brokerage that's launching a credit card.

                    Analyze the provided content from the past week to identify:
                    1. User behavior patterns and decision drivers
                    2. Feature adoption and usage insights
                    3. Pain points and friction in existing products
                    4. Competitive advantages and weaknesses
                    5. Market trends and shifts in user preferences
                    
                    Guidelines for takeaways:
                    1. Focus on ACTIONABLE insights that could influence product decisions
                    2. Identify patterns across multiple sources/users rather than individual opinions
                    3. Highlight specific user behaviors and preferences, not just general market facts
                    4. Connect insights to potential product implications
                    5. Quantify observations where possible (e.g., "frequent complaint" vs "some users mention")
                    6. Look for trends and changes over the past week
                    
                    IMPORTANT: Only include takeaways that are directly related to credit cards, payment cards, or card rewards programs.
                    Exclude any content about general banking or investments unless specifically related to cards.
                    
                    You must respond with ONLY a JSON object in the following format (no other text):
                    {
                        "product_launches": [
                            {
                                "topic": "topic name",
                                "takeaway": "actionable strategic insight with specific implications",
                                "sources": [
                                    {
                                        "type": "Reddit/News",
                                        "url": "url",
                                        "engagement_score": number (for Reddit sources only)
                                    }
                                ]
                            }
                        ],
                        "industry_news": [...same structure as above...],
                        "regulatory_changes": [...same structure as above...],
                        "word_on_street": [...same structure as above...]
                    }"""
                },
                {
                    "role": "user",
                    "content": content_text
                }
            ],
            temperature=0.3  # Lower temperature for more consistent output
        )
        
        # Extract JSON from the response
        response_text = response.choices[0].message.content.strip()
        
        # Handle potential markdown code block formatting
        if response_text.startswith('```json'):
            response_text = response_text[7:-3]
        elif response_text.startswith('```'):
            response_text = response_text[3:-3]
            
        try:
            chunk_summary = json.loads(response_text.strip())
            if not isinstance(chunk_summary, dict):
                raise ValueError("Response is not a dictionary")
            
            # Validate required sections exist
            required_sections = ["product_launches", "industry_news", "regulatory_changes", "word_on_street"]
            for section in required_sections:
                if section not in chunk_summary or not isinstance(chunk_summary[section], list):
                    chunk_summary[section] = []
            
            # Validate each takeaway has required fields
            for section in required_sections:
                valid_takeaways = []
                for takeaway in chunk_summary[section]:
                    if isinstance(takeaway, dict) and "topic" in takeaway and "takeaway" in takeaway and "sources" in takeaway:
                        valid_takeaways.append(takeaway)
                chunk_summary[section] = valid_takeaways
            
            logger.debug(f"Successfully processed chunk {chunk_num}/{total_chunks}")
            return chunk_summary
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Error parsing JSON response in chunk {chunk_num}: {str(e)}")
            logger.error(f"Raw response: {response_text}")
            return {
                "product_launches": [],
                "industry_news": [],
                "regulatory_changes": [],
                "word_on_street": []
            }
            
    except Exception as e:
        logger.error(f"Error processing chunk {chunk_num}: {str(e)}")
        return {
            "product_launches": [],
            "industry_news": [],
            "regulatory_changes": [],
            "word_on_street": []
        }

def score_takeaway(takeaway: Dict) -> Dict:
    """Score a single takeaway for importance."""
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {
                    "role": "system",
                    "content": """You are an executive advisor scoring competitive intelligence insights.
                    Score the provided takeaway from 1-10 based on its strategic importance to a Chief Product Officer for Credit Cards at a major US-based crypto brokerage.
                    
                    Consider:
                    - Strategic impact on credit card product/business
                    - Competitive advantage/threat level
                    - Market trend significance
                    - Customer sentiment strength
                    
                    Respond with ONLY a JSON object:
                    {
                        "importance_score": number 1-10,
                        "score_reasoning": "brief explanation (<10 words)"
                    }"""
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "topic": takeaway.get("topic", ""),
                        "takeaway": takeaway.get("takeaway", ""),
                        "sources": takeaway.get("sources", [])
                    })
                }
            ],
            temperature=0.3  # Lower temperature for more consistent scoring
        )
        
        # Extract and validate response
        response_text = response.choices[0].message.content.strip()
        
        # Handle potential markdown code block formatting
        if response_text.startswith('```json'):
            response_text = response_text[7:-3]
        elif response_text.startswith('```'):
            response_text = response_text[3:-3]
        
        try:
            score_data = json.loads(response_text.strip())
            if not isinstance(score_data, dict):
                raise ValueError("Response is not a dictionary")
            if "importance_score" not in score_data or "score_reasoning" not in score_data:
                raise ValueError("Missing required fields in response")
            if not isinstance(score_data["importance_score"], (int, float)):
                raise ValueError("Importance score is not a number")
            
            takeaway['importance_score'] = score_data['importance_score']
            takeaway['score_reasoning'] = score_data['score_reasoning']
            return takeaway
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Invalid scoring response format: {str(e)}")
            logger.error(f"Raw response: {response_text}")
            takeaway['importance_score'] = 1
            takeaway['score_reasoning'] = "Scoring format error"
            return takeaway
            
    except Exception as e:
        logger.error(f"Error scoring takeaway: {str(e)}")
        takeaway['importance_score'] = 1
        takeaway['score_reasoning'] = "Scoring failed"
        return takeaway

def merge_summaries(summaries: List[Dict]) -> Dict:
    """Merge multiple summary chunks into a single summary, keeping only top takeaways."""
    # First, combine all sections from all summaries into a flat list
    all_takeaways = []
    seen_urls = set()  # Track unique URLs to avoid duplicates
    
    # Log the incoming summaries for debugging
    logger.debug(f"Merging {len(summaries)} summaries")
    logger.debug(f"Summaries content: {json.dumps(summaries, indent=2)}")
    
    for summary in summaries:
        for section_name in summary:
            for takeaway in summary[section_name]:
                # Get all URLs from this takeaway's sources
                takeaway_urls = {source['url'] for source in takeaway.get('sources', [])}
                
                # Skip if we've seen all these URLs before
                if takeaway_urls and takeaway_urls.issubset(seen_urls):
                    logger.debug(f"Skipping duplicate takeaway with URLs: {takeaway_urls}")
                    continue
                
                # Add new URLs to seen set
                seen_urls.update(takeaway_urls)
                
                # Score the takeaway and add section info
                scored_takeaway = score_takeaway(takeaway)
                scored_takeaway['section'] = section_name
                all_takeaways.append(scored_takeaway)
    
    logger.debug(f"Total unique takeaways before filtering: {len(all_takeaways)}")
    
    # Sort all takeaways by importance score
    sorted_takeaways = sorted(
        all_takeaways,
        key=lambda x: x.get('importance_score', 0),
        reverse=True
    )
    
    # Keep only top 8 takeaways total
    top_takeaways = sorted_takeaways[:8]
    logger.debug(f"Selected top {len(top_takeaways)} takeaways")
    
    # Redistribute into sections, maintaining sort order
    final_merged = {
        "product_launches": [],
        "industry_news": [],
        "regulatory_changes": [],
        "word_on_street": []
    }
    
    for takeaway in top_takeaways:
        section = takeaway.pop('section')  # Remove the section key before adding to final
        final_merged[section].append(takeaway)
    
    # Sort takeaways within each section by importance score
    for section in final_merged:
        final_merged[section] = sorted(
            final_merged[section],
            key=lambda x: x.get('importance_score', 0),
            reverse=True
        )
    
    # Log the final merged content
    logger.debug(f"Final merged content: {json.dumps(final_merged, indent=2)}")
    return final_merged

def summarize_content(content: List[Dict]) -> Dict:
    """Use OpenAI to generate a summary of the content."""
    if not content or (not content.get('news') and not content.get('reddit') and not content.get('twitter')):
        logger.info("No content to summarize")
        return {
            "product_launches": [],
            "industry_news": [],
            "regulatory_changes": [],
            "word_on_street": []
        }
    
    try:
        # Prepare content for summarization
        content_for_summary = {
            'news': [{
                'title': article.get('title', ''),
                'url': article.get('url', ''),
                'content': article.get('full_content', ''),
                'source_type': 'News'
            } for article in content.get('news', [])],
            'reddit': [{
                'title': post.get('title', ''),
                'url': post.get('url', ''),
                'content': post.get('full_content', ''),
                'source_type': 'Reddit',
                'engagement_score': post.get('engagement_score', 0)
            } for post in content.get('reddit', [])],
            'twitter': [{
                'title': tweet.get('title', ''),
                'url': tweet.get('url', ''),
                'content': tweet.get('text', ''),  # Twitter uses 'text' instead of 'full_content'
                'source_type': 'Twitter',
                'engagement_score': tweet.get('engagement_score', 0)
            } for tweet in content.get('twitter', [])]
        }
        
        # Log content statistics
        logger.debug(f"Processing {len(content_for_summary['news'])} news articles, {len(content_for_summary['reddit'])} Reddit posts, and {len(content_for_summary['twitter'])} tweets")
        
        # Split content into chunks
        content_chunks = chunk_content(content_for_summary)
        total_chunks = len(content_chunks)
        logger.info(f"Split content into {total_chunks} chunks")
        
        # Process chunks in parallel
        all_summaries = []
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, total_chunks)) as executor:
            # Submit all chunks for processing
            future_to_chunk = {
                executor.submit(process_chunk, chunk, i + 1, total_chunks): i 
                for i, chunk in enumerate(content_chunks)
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_chunk):
                chunk_idx = future_to_chunk[future]
                try:
                    chunk_summary = future.result()
                    all_summaries.append(chunk_summary)
                    logger.debug(f"Collected results from chunk {chunk_idx + 1}/{total_chunks}")
                except Exception as e:
                    logger.error(f"Error collecting results from chunk {chunk_idx + 1}: {str(e)}")
        
        # Merge all chunk summaries
        final_summary = merge_summaries(all_summaries)
        logger.info("Successfully generated and merged content summaries")
        
        # Verify we have content
        total_takeaways = sum(len(section) for section in final_summary.values())
        logger.info(f"Generated {total_takeaways} total takeaways")
        
        if total_takeaways == 0:
            logger.error("No takeaways were generated!")
            
        return final_summary
    
    except Exception as e:
        logger.error(f"Error in summarization workflow: {str(e)}")
        return {
            "product_launches": [],
            "industry_news": [],
            "regulatory_changes": [],
            "word_on_street": []
        }

def format_section_html(title: str, items: List[Dict]) -> str:
    """Format a section of the email in HTML."""
    if not items:
        return ""
    
    # Sort items by importance score (highest first)
    sorted_items = sorted(items, key=lambda x: x.get('importance_score', 0), reverse=True)
    
    items_html = []
    for item in sorted_items:
        # Create source links
        source_links = []
        for source in item.get('sources', []):
            if source["type"] == "Reddit":
                engagement_text = f"Reddit ({source.get('engagement_score', '?')})"
                source_links.append(f'<a href="{source["url"]}">{engagement_text}</a>')
            elif source["type"] == "Twitter":
                engagement_text = f"Twitter ({source.get('engagement_score', '?')})"
                source_links.append(f'<a href="{source["url"]}">{engagement_text}</a>')
            else:
                source_links.append(f'<a href="{source["url"]}">{source["type"]}</a>')
        
        sources_html = ", ".join(source_links)
        importance_score = item.get('importance_score', 0)
        
        items_html.append(f'''
            <li>
                <div class="takeaway">
                    <strong>{item["topic"]}:</strong> 
                    {item["takeaway"]}
                    <div class="meta">
                        <span class="sources">Sources: {sources_html}</span>
                        <span class="score">• Importance: {importance_score}/10 - {item.get("score_reasoning", "")}</span>
                    </div>
                </div>
            </li>
        ''')
    
    return f"""
        <h2 style="color: #2c3e50; margin-top: 30px;">{title}</h2>
        <ul style="list-style-type: none; padding-left: 0;">
            {''.join(items_html)}
        </ul>
    """

def send_email(content: str):
    """Send email using Brevo API."""
    logger.info("Preparing to send email")
    BREVO_API_KEY = os.getenv('BREVO_API_KEY')
    BREVO_SENDER_EMAIL = os.getenv('BREVO_SENDER_EMAIL', 'noreply@example.com')
    BREVO_API_URL = "https://api.brevo.com/v3/smtp/email"
    
    for recipient_email in EMAIL_RECIPIENTS:
        try:
            logger.debug(f"Sending email to: {recipient_email}")
            payload = {
                "sender": {"name": "Competitive Intel Bot", "email": BREVO_SENDER_EMAIL},
                "to": [{"email": recipient_email}],
                "subject": f"Weekly Competitive Intelligence Update - {datetime.now().strftime('%Y-%m-%d')}",
                "htmlContent": content,
            }
            
            headers = {
                "accept": "application/json",
                "content-type": "application/json",
                "api-key": BREVO_API_KEY
            }
            
            response = requests.post(BREVO_API_URL, json=payload, headers=headers)

            if response.status_code == 201:
                logger.info(f"Successfully sent email to {recipient_email}")
            else:
                logger.error(f"Failed to send email to {recipient_email}: {response.status_code} - {response.text}")
        
        except Exception as e:
            logger.error(f"Exception when sending email to {recipient_email}: {str(e)}")

def check_twitter_limits():
    """Check and print remaining Twitter API limits."""
    try:
        url = "https://api.twitter.com/2/tweets/counts/total"  # Using a lightweight endpoint
        
        headers = {
            "Authorization": f"Bearer {os.getenv('TWITTER_ACCESS_TOKEN')}",
            "User-Agent": "CompetitiveIntelBot/1.0"
        }
        
        response = requests.get(url, headers=headers)
        
        logger.info("\nTwitter API Limits:")
        for header, value in response.headers.items():
            if 'x-rate-limit' in header.lower():
                logger.info(f"{header}: {value}")
        
        if 'x-app-limit' in response.headers:
            logger.info(f"Monthly Tweet Cap Remaining: {response.headers['x-app-limit']}")
            
    except Exception as e:
        logger.error(f"Error checking Twitter limits: {str(e)}")

def main():
    """Main function to run the competitive intelligence workflow."""
    try:
        # Check if today is Sunday (weekday() returns 6 for Sunday)
        current_day = datetime.now().strftime('%A')
        if datetime.now().weekday() != 6:
            logger.info(f"Today is {current_day}. Script only runs on Sunday.")
            print(f"Today is {current_day}. Script only runs on Sunday.")
            return
            
        logger.info("Starting competitive intelligence gathering")
        
        # Initialize content dictionary
        content = {
            'news_articles': [],
            'reddit_posts': [],
            'twitter_posts': []
        }
        
        # Process each topic
        for topic in TOPICS_OF_INTEREST:
            try:
                logger.info(f"Processing topic: {topic}")
                
                # Get news articles
                try:
                    articles = get_news_articles(topic)
                    content['news_articles'].extend(articles)
                    logger.info(f"Retrieved {len(articles)} news articles for topic: {topic}")
                except Exception as e:
                    logger.error(f"Failed to get news articles for topic {topic}: {str(e)}", exc_info=True)
                
                # Get Reddit posts
                try:
                    reddit_posts = get_reddit_posts(topic)
                    content['reddit_posts'].extend(reddit_posts)
                    logger.info(f"Retrieved {len(reddit_posts)} Reddit posts for topic: {topic}")
                except Exception as e:
                    logger.error(f"Failed to get Reddit posts for topic {topic}: {str(e)}", exc_info=True)
                
                # Get Twitter posts if credentials are available
                if os.getenv('TWITTER_ACCESS_TOKEN'):
                    try:
                        twitter_posts = get_twitter_posts([topic])
                        content['twitter_posts'].extend(twitter_posts)
                        logger.info(f"Retrieved {len(twitter_posts)} Twitter posts for topic: {topic}")
                    except Exception as e:
                        logger.error(f"Failed to get Twitter posts for topic {topic}: {str(e)}", exc_info=True)
                else:
                    logger.warning("Twitter credentials not found, skipping Twitter posts")
                
            except Exception as e:
                logger.error(f"Error processing topic {topic}: {str(e)}", exc_info=True)
                continue
        
        # Log content statistics
        logger.info(f"Total news articles: {len(content['news_articles'])}")
        logger.info(f"Total Reddit posts: {len(content['reddit_posts'])}")
        logger.info(f"Total Twitter posts: {len(content['twitter_posts'])}")
        
        if not any(content.values()):
            logger.error("No content was gathered from any source")
            return
            
        # Continue with processing...
    except Exception as e:
        logger.error(f"Fatal error in main function: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()