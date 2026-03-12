# ════════════════════════════════════════════════════════════════════
# IMPORTS & CONFIG
# ════════════════════════════════════════════════════════════════════
import os
import re
import json
import requests
import xml.etree.ElementTree as ET
import resend
from datetime import date
from google import genai
from google.genai import types

GEMINI_API_KEY  = os.environ["GEMINI_API_KEY"]
RESEND_API_KEY  = os.environ["RESEND_API_KEY"]
TO_EMAIL        = os.environ["TO_EMAIL"]          # your inbox
FROM_EMAIL      = "onboarding@resend.dev"         # works on free tier, no setup needed

resend.api_key  = RESEND_API_KEY

RSS_FEEDS = {
    "world":      "http://feeds.bbci.co.uk/news/world/rss.xml",
    "technology": "http://feeds.bbci.co.uk/news/technology/rss.xml",
    "business":   "http://feeds.bbci.co.uk/news/business/rss.xml",
    "science":    "http://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "health":     "http://feeds.bbci.co.uk/news/health/rss.xml",
    "us_news":    "https://feeds.npr.org/1001/rss.xml",
    "tech_verge": "https://www.theverge.com/rss/index.xml",
}


# ════════════════════════════════════════════════════════════════════
# TOOLS
# ════════════════════════════════════════════════════════════════════
def search_news(category: str = "world") -> str:
    """
    Fetch the latest news headlines from a category using live RSS feeds.
    Returns up to 10 articles with title, URL, and summary.
    Available categories: world, technology, business, science, health, us_news, tech_verge

    Args:
        category: The news category to fetch. Choose from: world, technology,
                  business, science, health, us_news, tech_verge
    """
    feed_url = RSS_FEEDS.get(category, RSS_FEEDS["world"])
    try:
        headers = {"User-Agent": "Mozilla/5.0 (NewsAgent/1.0)"}
        resp = requests.get(feed_url, headers=headers, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        namespace = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        items = root.findall(f".//{namespace}item") or root.findall(f".//{namespace}entry")

        if not items:
            return f"No articles found in {category} feed"

        lines = []
        for i, item in enumerate(items[:10], 1):
            def get(tag):
                el = item.find(f"{namespace}{tag}") or item.find(tag)
                return el.text.strip() if el is not None and el.text else "N/A"

            title   = get("title")
            link    = get("link")
            summary = get("description") or get("summary")
            summary = re.sub(r"<[^>]+>", " ", summary)
            summary = re.sub(r"\s+", " ", summary).strip()[:200]

            lines.append(
                f"{i}. {title}\n"
                f"   URL: {link}\n"
                f"   Summary: {summary}\n"
            )
        return f"[{category.upper()} NEWS]\n" + "\n".join(lines)

    except Exception as e:
        return f"Error fetching {category} feed: {e}"


def fetch_article(url: str) -> str:
    """
    Fetch the full content of a news article by URL.
    Use this when you need more detail beyond the headline and description.

    Args:
        url: The full URL of the article to fetch
    """
    try:
        headers = {"User-Agent": "Mozilla/5.0 (NewsAgent/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:2000] + "..." if len(text) > 2000 else text
    except Exception as e:
        return f"Could not fetch article: {e}"


# ════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ════════════════════════════════════════════════════════════════════
today_str = date.today().strftime("%A, %B %d, %Y")

SYSTEM_PROMPT = f"""You are a professional news research agent. Today's date is {today_str}.

Search across at least 4 categories (world, technology, business, and one more),
then return the 10 most important stories as a JSON array in this exact structure:

{{
  "stories": [
    {{
      "rank": 1,
      "category": "WORLD",
      "headline": "Headline text here",
      "what_happened": "2-3 sentence factual summary.",
      "why_it_matters": "1 sentence on significance.",
      "source": "BBC News",
      "url": "https://..."
    }}
  ],
  "total_sources_searched": 4
}}

Return ONLY the JSON. No markdown, no preamble, no explanation outside the JSON."""


# ════════════════════════════════════════════════════════════════════
# AGENT LOOP
# ════════════════════════════════════════════════════════════════════
def run_agent() -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[search_news, fetch_article],
    )

    chat = client.chats.create(model="gemini-2.5-flash", config=config)
    response = chat.send_message(
        "Research and compile today's top 10 most important news stories "
        "across multiple categories."
    )

    step = 0
    while True:
        step += 1
        print(f"[Step {step}] Processing...")

        tool_calls = [
            part for candidate in response.candidates
            for part in candidate.content.parts
            if part.function_call is not None
        ]

        if not tool_calls:
            raw = response.text.strip()
            raw = re.sub(r"^```json\s*", "", raw)
            raw = re.sub(r"```$", "", raw).strip()
            return json.loads(raw)

        tool_response_parts = []
        for part in tool_calls:
            fn = part.function_call
            print(f"  → {fn.name}({json.dumps(dict(fn.args))})")

            if fn.name == "search_news":
                result = search_news(**fn.args)
            elif fn.name == "fetch_article":
                result = fetch_article(**fn.args)
            else:
                result = f"Unknown tool: {fn.name}"

            print(f"  ← {result[:100].replace(chr(10), ' ')}...")
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn.name,
                    response={"result": result}
                )
            )

        response = chat.send_message(tool_response_parts)


# ════════════════════════════════════════════════════════════════════
# FORMAT HTML EMAIL
# ════════════════════════════════════════════════════════════════════
def format_html_email(data: dict) -> tuple[str, str]:
    stories   = data["stories"]
    n_sources = data.get("total_sources_searched", "multiple")
    subject   = f"Your Morning Briefing — {today_str}"

    colours = {
        "WORLD":      "#534AB7",
        "TECHNOLOGY": "#0F6E56",
        "BUSINESS":   "#854F0B",
        "SCIENCE":    "#185FA5",
        "HEALTH":     "#993556",
        "US_NEWS":    "#993C1D",
    }

    story_blocks = ""
    for story in stories:
        cat   = story.get("category", "NEWS").upper()
        color = colours.get(cat, "#555")

        headline       = story.get("headline", story.get("title", "No headline"))
        what_happened  = story.get("what_happened", story.get("summary", story.get("description", "")))
        why_it_matters = story.get("why_it_matters", story.get("significance", story.get("importance", "")))
        source         = story.get("source", "Unknown")
        url            = story.get("url", story.get("link", "#"))

        story_blocks += f"""
        <div style="margin-bottom:28px; padding-bottom:28px;
                    border-bottom:1px solid #eee;">
          <div style="margin-bottom:8px;">
            <span style="background:{color}; color:#fff; font-size:11px;
                         font-weight:600; padding:3px 10px; border-radius:12px;">
              {cat}
            </span>
          </div>
          <h2 style="margin:8px 0 10px; font-size:18px; font-weight:600;
                     color:#1a1a1a; line-height:1.4;">
            <a href="{url}" style="color:#1a1a1a; text-decoration:none;">
              {headline}
            </a>
          </h2>
          <p style="margin:0 0 6px; color:#333; font-size:15px;
                    line-height:1.6;">{what_happened}</p>
          <p style="margin:0; color:#666; font-size:14px;
                    font-style:italic;">{why_it_matters}</p>
          <p style="margin:8px 0 0; font-size:13px; color:#999;">
            Source: {source} &nbsp;·&nbsp;
            <a href="{url}" style="color:#534AB7;">Read more</a>
          </p>
        </div>
        """

    html = f"""
    <html><body style="margin:0; padding:0; background:#f5f5f5;
                       font-family:-apple-system, BlinkMacSystemFont, sans-serif;">
      <div style="max-width:620px; margin:32px auto; background:#fff;
                  border-radius:12px; overflow:hidden;">

        <div style="background:#1a1a1a; padding:28px 36px;">
          <p style="margin:0; color:#aaa; font-size:13px;">{today_str}</p>
          <h1 style="margin:6px 0 0; color:#fff; font-size:24px;
                     font-weight:700;">Morning Briefing</h1>
          <p style="margin:6px 0 0; color:#888; font-size:13px;">
            Top 10 stories · {n_sources} sources searched</p>
        </div>

        <div style="padding:32px 36px;">
          {story_blocks}
        </div>

        <div style="background:#f9f9f9; padding:20px 36px;
                    border-top:1px solid #eee;">
          <p style="margin:0; color:#aaa; font-size:12px;">
            Generated automatically by your News Agent · {today_str}
          </p>
        </div>

      </div>
    </body></html>
    """

    return subject, html


# ════════════════════════════════════════════════════════════════════
# SEND EMAIL via Resend
# ════════════════════════════════════════════════════════════════════
def send_email(subject: str, html_body: str):
    print(f"[Email] Sending via Resend to {TO_EMAIL}...")
    params = {
        "from":    FROM_EMAIL,
        "to":      [TO_EMAIL],
        "subject": subject,
        "html":    html_body,
    }
    response = resend.Emails.send(params)
    print(f"[Email] Sent! ID: {response['id']}")


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    print(f"\n{'='*60}")
    print(f"  NEWS WORKFLOW — {today_str}")
    print(f"{'='*60}\n")

    print("[Stage 1/3] Researching news...")
    briefing_data = run_agent()
    print(f"[Stage 1/3] Found {len(briefing_data['stories'])} stories\n")

    print("[Stage 2/3] Formatting email...")
    subject, html = format_html_email(briefing_data)

    print("[Stage 3/3] Sending email...")
    send_email(subject, html)

    print(f"\n[Done] Briefing delivered to {TO_EMAIL}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print("ERROR:", e)
        traceback.print_exc()
        raise

