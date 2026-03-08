import os
import logging
from datetime import datetime, timedelta
import json
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from newsapi import NewsApiClient
import praw
from openai import OpenAI
from typing import List, Dict, Any, Tuple
import sib_api_v3_sdk
from sib_api_v3_sdk.rest import ApiException
import concurrent.futures
import time
import tiktoken
import hashlib
from functools import lru_cache
import os.path
import pickle

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('market_research.log'),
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
        user_agent='MarketResearchBot/1.0'
    )
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    logger.info("API clients initialized successfully")
except Exception as e:
    logger.error(f"Error initializing API clients: {str(e)}")
    raise

class MarketResearchAgent:
    def __init__(self):
        self.question = None
        self.sub_questions = []
        self.data = {
            'twitter': [],
            'reddit': [],
            'news': [],
            'google': []
        }
        self.answers = []
        self.tldr = None
        self.follow_ups = []
        self.iteration = 0
        self.max_iterations = 2  # Reduced from 3 to speed up
        self.cache_dir = '.cache'
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_user_question(self) -> str:
        """Get the research question from the user."""
        self.question = input("What is your research question? ")
        return self.question

    def break_down_question(self) -> Dict[str, List[str]]:
        """Break down the main question into sub-questions for each data source."""
        logger.info(f"\n🤔 Breaking down research question: '{self.question}'")
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a market research expert breaking down a research question into targeted sub-questions for different data sources.
                        Create specific sub-questions that will help answer the main question.
                        Return ONLY a JSON object with this exact structure:
                        {
                            "twitter": ["question1", "question2"],
                            "reddit": ["question1", "question2"],
                            "news": ["question1", "question2"],
                            "google": ["question1", "question2"]
                        }"""
                    },
                    {
                        "role": "user",
                        "content": f"Main research question: {self.question}"
                    }
                ]
            )
            
            result = json.loads(response.choices[0].message.content)
            # Validate the response has all required keys
            required_keys = ['twitter', 'reddit', 'news', 'google']
            if not all(key in result for key in required_keys):
                raise ValueError("Missing required keys in response")
            
            logger.info("\n📋 Sub-questions for each source:")
            for source, questions in result.items():
                logger.info(f"\n{source.upper()}:")
                for q in questions:
                    logger.info(f"  - {q}")
                
            self.sub_questions = result
            return result
            
        except Exception as e:
            logger.error(f"Error breaking down question: {str(e)}")
            default_questions = {
                "twitter": ["What do users say about Coinbase Card usage?", "What features do users request?"],
                "reddit": ["Why do people still use Coinbase Card after reward changes?", "What improvements do users want?"],
                "news": ["What are recent Coinbase Card developments?", "How has usage changed since 2022?"],
                "google": ["What are Coinbase Card's current features?", "How does it compare to competitors?"]
            }
            logger.info("\n⚠️ Using default sub-questions:")
            for source, questions in default_questions.items():
                logger.info(f"\n{source.upper()}:")
                for q in questions:
                    logger.info(f"  - {q}")
            return default_questions

    def generate_search_terms(self, question: str, platform: str) -> List[str]:
        """Generate optimized search terms for each platform based on the question."""
        try:
            response = client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {
                        "role": "system",
                        "content": f"""Generate search terms for {platform} based on the research question.
                        
                        Platform-specific guidelines:
                        - Twitter: Use short, common phrases (2-3 words) that users would tweet. Include positive/negative sentiment variations.
                        - Reddit: Use natural language terms people use in posts/comments. Include common abbreviations and variations.
                        - News: Use formal terms and key phrases journalists would use. Include industry terminology.
                        - Google: Use both precise long-tail queries and general terms depending on the information needed.
                        
                        Return ONLY a JSON array of strings, no other text.
                        Example for Twitter: ["Coinbase Card", "CB card review", "Coinbase Card sucks", "love Coinbase Card"]
                        Keep base term "Coinbase Card" in various forms to ensure relevance."""
                    },
                    {
                        "role": "user",
                        "content": f"Generate {platform} search terms for: {question}"
                    }
                ]
            )
            
            search_terms = json.loads(response.choices[0].message.content)
            logger.info(f"\n🔍 Generated search terms for {platform}:")
            for term in search_terms:
                logger.info(f"  - {term}")
            return search_terms
            
        except Exception as e:
            logger.error(f"Error generating search terms for {platform}: {str(e)}")
            # Fallback search terms for each platform
            fallbacks = {
                'twitter': ['Coinbase Card', 'CB card review', 'Coinbase Card experience'],
                'reddit': ['Coinbase Card', 'Coinbase Card review', 'CB card worth it'],
                'news': ['Coinbase Card', 'Coinbase debit card', 'Coinbase Card features'],
                'google': ['Coinbase Card current benefits', 'Coinbase Card vs competitors', 'Is Coinbase Card worth it 2024']
            }
            return fallbacks.get(platform.lower(), ['Coinbase Card'])

    def get_twitter_data(self, questions: List[str]) -> List[Dict]:
        """Gather data from Twitter based on sub-questions."""
        url = "https://api.twitter.com/2/tweets/search/recent"
        all_tweets = []
        
        # Generate optimized search terms
        search_terms = []
        for question in questions:
            search_terms.extend(self.generate_search_terms(question, 'twitter'))
        
        for term in search_terms:
            # Convert to Twitter search query
            query = f'"{term}" -is:retweet lang:en'
            
            headers = {
                "Authorization": f"Bearer {os.getenv('TWITTER_ACCESS_TOKEN')}",
                "User-Agent": "MarketResearchBot/1.0"
            }
            
            params = {
                'query': query,
                'max_results': 100,
                'tweet.fields': 'created_at,public_metrics,author_id',
                'expansions': 'author_id',
                'user.fields': 'username,name',
                'sort_order': 'relevancy'
            }
            
            try:
                response = requests.get(url, headers=headers, params=params)
                if response.status_code == 200:
                    data = response.json()
                    if 'data' in data:
                        logger.info(f"Found {len(data['data'])} tweets for term: {term}")
                        all_tweets.extend(data['data'])
                else:
                    logger.error(f"Twitter API error: {response.status_code} - {response.text}")
            except Exception as e:
                logger.error(f"Error fetching Twitter data: {str(e)}")
        
        return all_tweets

    def get_reddit_data(self, questions: List[str]) -> List[Dict]:
        """Gather data from Reddit based on sub-questions."""
        all_posts = []
        relevant_subreddits = ['CryptoCurrency', 'coinbase', 'CryptoTechnology', 'CreditCards', 'cryptocurrency', 'CryptoMarkets']
        
        # Generate optimized search terms
        search_terms = []
        for question in questions:
            search_terms.extend(self.generate_search_terms(question, 'reddit'))
        
        try:
            # First try searching in specific subreddits
            for subreddit in relevant_subreddits:
                for term in search_terms:
                    try:
                        logger.info(f"Searching r/{subreddit} for: {term}")
                        for post in reddit.subreddit(subreddit).search(
                            query=term,
                            sort='relevance',
                            time_filter='year',
                            limit=10
                        ):
                            if self._is_relevant_post(post):
                                post_data = self._extract_post_data(post)
                                if post_data:
                                    all_posts.append(post_data)
                    except Exception as e:
                        logger.error(f"Error searching r/{subreddit} for {term}: {str(e)}")
            
            # Then try a broader search if we don't have enough results
            if len(all_posts) < 10:
                for term in search_terms:
                    logger.info(f"Broad search for: {term}")
                    for post in reddit.subreddit('all').search(
                        query=term,
                        sort='relevance',
                        time_filter='year',
                        limit=20
                    ):
                        if self._is_relevant_post(post):
                            post_data = self._extract_post_data(post)
                            if post_data:
                                all_posts.append(post_data)
            
            # Deduplicate posts by URL
            seen_urls = set()
            unique_posts = []
            for post in all_posts:
                if post['url'] not in seen_urls:
                    seen_urls.add(post['url'])
                    unique_posts.append(post)
            
            logger.info(f"Found {len(unique_posts)} unique relevant Reddit posts")
            return unique_posts
            
        except Exception as e:
            logger.error(f"Error fetching Reddit data: {str(e)}")
            return []

    def _is_relevant_post(self, post) -> bool:
        """Check if a Reddit post is relevant to Coinbase Card."""
        relevant_terms = ['coinbase card', 'coinbase debit', 'cb card']
        text = (post.title + ' ' + post.selftext).lower()
        return any(term in text for term in relevant_terms)

    def _extract_post_data(self, post) -> Dict:
        """Extract relevant data from a Reddit post."""
        try:
            post.comments.replace_more(limit=0)
            relevant_comments = []
            
            for comment in post.comments.list()[:10]:
                if len(comment.body) > 20 and 'coinbase card' in comment.body.lower():
                    relevant_comments.append({
                        'text': comment.body,
                        'score': comment.score,
                        'created_utc': comment.created_utc
                    })
            
            return {
                'title': post.title,
                'text': post.selftext,
                'url': f'https://reddit.com{post.permalink}',
                'score': post.score,
                'comments': relevant_comments,
                'subreddit': post.subreddit.display_name,
                'created_utc': post.created_utc
            }
        except Exception as e:
            logger.error(f"Error extracting post data: {str(e)}")
            return None

    def get_news_data(self, questions: List[str]) -> List[Dict]:
        """Gather data from news sources based on sub-questions."""
        all_articles = []
        thirty_days_ago = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
        
        # Generate optimized search terms
        search_terms = []
        for question in questions:
            search_terms.extend(self.generate_search_terms(question, 'news'))
        
        for term in search_terms:
            try:
                logger.info(f"Searching news for: {term}")
                articles = newsapi.get_everything(
                    q=term,
                    language='en',
                    sort_by='relevancy',
                    from_param=thirty_days_ago,
                    page_size=20
                )
                
                if articles.get('status') == 'ok':
                    found_articles = articles.get('articles', [])
                    logger.info(f"Found {len(found_articles)} news articles for term: {term}")
                    
                    for article in found_articles:
                        # Fetch and validate content
                        content = self.fetch_article_content(article['url'])
                        if content and any(term.lower() in content.lower() for term in search_terms):
                            article['full_content'] = content
                            all_articles.append(article)
                            
            except Exception as e:
                logger.error(f"Error fetching news data for {term}: {str(e)}")
        
        # Deduplicate articles by URL
        seen_urls = set()
        unique_articles = []
        for article in all_articles:
            if article['url'] not in seen_urls:
                seen_urls.add(article['url'])
                unique_articles.append(article)
        
        logger.info(f"Found {len(unique_articles)} unique relevant news articles")
        return unique_articles

    @lru_cache(maxsize=100)
    def fetch_article_content(self, url: str) -> str:
        """Cached version of article content fetching."""
        cache_key = hashlib.md5(url.encode()).hexdigest()
        cache_file = os.path.join(self.cache_dir, f'article_{cache_key}.pkl')
        
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        
        content = self._fetch_article_content(url)
        
        with open(cache_file, 'wb') as f:
            pickle.dump(content, f)
        
        return content

    def _fetch_article_content(self, url: str) -> str:
        """Internal method for fetching article content."""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=5)  # Reduced timeout
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text content more efficiently
            text = ' '.join(p.get_text() for p in soup.find_all('p'))
            return text[:3000]  # Reduced length for faster processing
            
        except Exception as e:
            logger.error(f"Error fetching content from {url}: {str(e)}")
            return ""

    def get_google_data(self, questions: List[str]) -> List[Dict]:
        """Gather data from Google Search based on sub-questions."""
        search_terms = []
        for question in questions:
            search_terms.extend(self.generate_search_terms(question, 'google'))
        
        return [{"term": term, "results": []} for term in search_terms]

    def chunk_data(self, text: str, max_tokens: int = 4000) -> List[str]:
        """Split text into chunks with smaller max_tokens for faster processing."""
        encoding = tiktoken.encoding_for_model("gpt-4")
        tokens = encoding.encode(text)
        
        # Process in larger chunks for fewer API calls
        chunks = []
        for i in range(0, len(tokens), max_tokens):
            chunk = tokens[i:i + max_tokens]
            chunks.append(encoding.decode(chunk))
        
        return chunks

    def process_chunk_with_retry(self, chunk: str, system_prompt: str, max_retries: int = 2, timeout: int = 60) -> Dict:
        """Process chunks with shorter timeout and fewer retries."""
        chunk_preview = chunk[:100] + "..." if len(chunk) > 100 else chunk
        logger.info(f"\n🔄 Processing chunk: {chunk_preview}")
        
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model="gpt-4",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": chunk}
                    ],
                    timeout=timeout,
                    max_tokens=1000  # Limit response size
                )
                
                # Log the raw response for debugging
                response_text = response.choices[0].message.content
                logger.info(f"Raw GPT response: {response_text[:200]}...")
                
                try:
                    result = json.loads(response_text)
                    if not isinstance(result, dict):
                        raise ValueError("Response is not a dictionary")
                    if not all(k in result for k in ['answers', 'tldr', 'follow_ups']):
                        raise ValueError("Response missing required keys")
                    
                    logger.info(f"✅ Successfully processed chunk (attempt {attempt + 1})")
                    return result
                except json.JSONDecodeError as e:
                    logger.error(f"JSON parsing error: {str(e)}")
                    raise
                
            except Exception as e:
                logger.error(f"Failed attempt {attempt + 1}: {str(e)}")
                if attempt == max_retries - 1:
                    logger.error(f"❌ Failed to process chunk after {max_retries} attempts")
                    # Return a valid but empty result structure on final failure
                    return {
                        "answers": [],
                        "tldr": "Unable to analyze data due to processing error.",
                        "follow_ups": []
                    }
                time.sleep(1)  # Reduced wait time

    def analyze_data(self) -> Dict[str, Any]:
        """Analyze data with optimized chunking and parallel processing."""
        logger.info("\n🧠 Starting data analysis...")
        try:
            if not any(self.data.values()):
                logger.warning("No data collected from any source!")
                return {
                    "answers": [],
                    "tldr": "No relevant data found about Coinbase Card usage or improvements.",
                    "follow_ups": ["Why is there no recent discussion about the Coinbase Card?"]
                }
            
            # Log data statistics
            for source, data in self.data.items():
                logger.info(f"Analyzing {len(data)} items from {source}")
            
            # Prepare data chunks more efficiently
            data_str = json.dumps({
                'question': self.question,
                'sub_questions': self.sub_questions,
                'data': self.data
            }, separators=(',', ':'))  # Compact JSON
            
            chunks = self.chunk_data(data_str)
            logger.info(f"\n📑 Split data into {len(chunks)} chunks for processing")
            
            system_prompt = """You are analyzing data about the Coinbase Card, focusing on current usage patterns and improvement opportunities.
            
            Key requirements:
            1. ONLY analyze content directly related to Coinbase Card
            2. Focus on usage patterns since the 2022 rewards reduction
            3. Keep the TLDR to 2-3 sentences maximum
            4. Identify specific, actionable improvement opportunities
            
            Return ONLY a JSON object with this EXACT structure (no other text):
            {
                "answers": [
                    {
                        "question": "specific aspect analyzed",
                        "response": "clear, concise insight",
                        "source": "reference to source"
                    }
                ],
                "tldr": "2-3 sentence summary of key findings",
                "follow_ups": ["focused follow-up questions"]
            }"""
            
            # Process chunks with increased parallelism
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                future_to_chunk = {
                    executor.submit(self.process_chunk_with_retry, chunk, system_prompt): chunk 
                    for chunk in chunks
                }
                
                results = []
                for future in concurrent.futures.as_completed(future_to_chunk):
                    try:
                        result = future.result()
                        if result:
                            results.append(result)
                    except Exception as e:
                        logger.error(f"Chunk processing failed: {str(e)}")
            
            if not results:
                logger.warning("No valid analysis results generated!")
                return {
                    "answers": [],
                    "tldr": "Analysis failed to generate insights from the collected data.",
                    "follow_ups": ["Why did the analysis fail to generate insights?"]
                }
            
            # Merge results efficiently
            merged_result = {
                'answers': [],
                'tldr': '',
                'follow_ups': set()
            }
            
            for result in results:
                if result.get('answers'):
                    merged_result['answers'].extend(result['answers'])
                if result.get('tldr'):
                    merged_result['tldr'] = result['tldr']  # Take the most recent TLDR
                if result.get('follow_ups'):
                    merged_result['follow_ups'].update(result['follow_ups'])
            
            # Final processing
            merged_result['follow_ups'] = list(merged_result['follow_ups'])
            merged_result['tldr'] = merged_result['tldr'].strip()
            
            # Log final results
            logger.info(f"\nFinal Analysis:")
            logger.info(f"TLDR: {merged_result['tldr']}")
            logger.info(f"Number of findings: {len(merged_result['answers'])}")
            logger.info(f"Number of follow-ups: {len(merged_result['follow_ups'])}")
            
            self.answers = merged_result['answers']
            self.tldr = merged_result['tldr']
            self.follow_ups = list(merged_result['follow_ups'])[:5]
            
            return merged_result
            
        except Exception as e:
            logger.error(f"Error analyzing data: {str(e)}")
            return {
                "answers": [],
                "tldr": "Analysis failed due to technical issues",
                "follow_ups": []
            }

    def format_html_email(self) -> str:
        """Format the research results as an HTML email."""
        findings_html = ""
        for answer in self.answers:
            findings_html += f"""
                <div class="finding">
                    <h3>{answer.get('question', 'Finding')}</h3>
                    <p>{answer.get('response', '')}</p>
                    {f'<p class="source-link">Source: {answer.get("source", "")}</p>' if answer.get('source') else ''}
                </div>
            """

        follow_ups_html = "".join([f"<li>{question}</li>" for question in self.follow_ups])

        return f"""
        <html>
            <head>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        line-height: 1.6;
                        color: #333;
                        max-width: 800px;
                        margin: 0 auto;
                        padding: 20px;
                    }}
                    .tldr {{
                        background-color: #f8f9fa;
                        border-left: 4px solid #007bff;
                        padding: 15px;
                        margin-bottom: 20px;
                    }}
                    .section {{
                        margin-bottom: 30px;
                    }}
                    h2 {{
                        color: #007bff;
                        border-bottom: 2px solid #eee;
                        padding-bottom: 10px;
                    }}
                    .source-link {{
                        color: #6c757d;
                        font-size: 0.9em;
                    }}
                    strong {{
                        color: #495057;
                    }}
                    .finding {{
                        margin-bottom: 20px;
                        padding: 15px;
                        background-color: #fff;
                        border-radius: 5px;
                        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
                    }}
                </style>
            </head>
            <body>
                <h1>Market Research Results</h1>
                <div class="tldr">
                    <h2>TL;DR</h2>
                    <p>{self.tldr}</p>
                </div>
                
                <div class="section">
                    <h2>Detailed Findings</h2>
                    {findings_html}
                </div>
                
                <div class="section">
                    <h2>Follow-up Questions</h2>
                    <ul>
                        {follow_ups_html}
                    </ul>
                </div>
            </body>
        </html>
        """

    def send_email(self, html_content: str):
        """Send the research results via email using Brevo API."""
        try:
            configuration = sib_api_v3_sdk.Configuration()
            configuration.api_key['api-key'] = os.getenv('BREVO_API_KEY')
            
            api_instance = sib_api_v3_sdk.TransactionalEmailsApi(sib_api_v3_sdk.ApiClient(configuration))
            
            sender = {"name": "Market Research Bot", "email": os.getenv('BREVO_SENDER_EMAIL', 'noreply@example.com')}
            to = [{"email": addr.strip()} for addr in os.getenv('EMAIL_RECIPIENTS', '').split(',') if addr.strip()]
            
            send_smtp_email = sib_api_v3_sdk.SendSmtpEmail(
                to=to,
                html_content=html_content,
                sender=sender,
                subject=f"Market Research Results: {self.question}"
            )
            
            api_instance.send_transac_email(send_smtp_email)
            logger.info("Email sent successfully")
            
        except ApiException as e:
            logger.error(f"Error sending email: {str(e)}")

    def gather_all_data(self):
        """Gather data from all sources with increased parallelism."""
        logger.info("\n🔍 Starting data collection from all sources...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:  # Increased workers
            # Split each source's questions into separate tasks for more parallelism
            futures = []
            for source, questions in self.sub_questions.items():
                for question in questions:
                    if source == 'twitter':
                        futures.append((executor.submit(self.get_twitter_data, [question]), source))
                    elif source == 'reddit':
                        futures.append((executor.submit(self.get_reddit_data, [question]), source))
                    elif source == 'news':
                        futures.append((executor.submit(self.get_news_data, [question]), source))
                    elif source == 'google':
                        futures.append((executor.submit(self.get_google_data, [question]), source))
            
            # Process results as they complete
            for future, source in futures:
                try:
                    data = future.result()
                    if data:
                        self.data[source].extend(data)
                    logger.info(f"\n📊 Collected {len(data)} items for {source.upper()}")
                except Exception as e:
                    logger.error(f"Error gathering data from {source}: {str(e)}")

    def run(self):
        """Run the complete market research workflow."""
        logger.info("\n🚀 Starting market research workflow...")
        
        # Get the research question
        self.get_user_question()
        logger.info(f"\n📝 Research question: {self.question}")
        
        while self.iteration < self.max_iterations:
            logger.info(f"\n📍 Starting iteration {self.iteration + 1} of {self.max_iterations}")
            
            # Break down into sub-questions if first iteration
            if self.iteration == 0:
                self.sub_questions = self.break_down_question()
            
            # Gather and analyze data
            self.gather_all_data()
            analysis = self.analyze_data()
            
            # Check if we need another iteration
            if not self.follow_ups or self.iteration == self.max_iterations - 1:
                logger.info("\n✅ Analysis complete")
                break
            
            # Update sub-questions for next iteration
            logger.info("\n🔄 Planning next iteration with follow-up questions...")
            self.sub_questions = {
                "twitter": self.follow_ups[:2],
                "reddit": self.follow_ups[2:4],
                "news": self.follow_ups[4:6],
                "google": self.follow_ups[6:8]
            }
            
            self.iteration += 1
        
        # Format and send results
        logger.info("\n📧 Preparing and sending email report...")
        html_content = self.format_html_email()
        self.send_email(html_content)
        logger.info("\n🎉 Market research workflow completed!")

if __name__ == "__main__":
    agent = MarketResearchAgent()
    agent.run() 