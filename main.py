import os
from dotenv import load_dotenv
from openai import OpenAI
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool
import sys

# Load environment variables from .env file
load_dotenv()

# Check if API keys are set
openai_key = os.getenv("OPENAI_API_KEY")
serper_key = os.getenv("SERPER_API_KEY")

if not openai_key:
    print("❌ Error: OPENAI_API_KEY not found in .env file")
    sys.exit(1)

if not serper_key:
    print("❌ Error: SERPER_API_KEY not found in .env file")
    sys.exit(1)

# ========================
# 1. Setup OpenAI
# ========================
try:
    client = OpenAI(api_key=openai_key)
    # Test the API key with a simple request
    test_response = client.models.list()
    print("✅ OpenAI API key is valid")
except Exception as e:
    print(f"❌ OpenAI API Error: {str(e)}")
    print("Please check your OpenAI API key and billing status at: https://platform.openai.com/usage")
    sys.exit(1)

# ========================
# 2. Initialize LLM & Tools
# ========================
gemini_llm = LLM(
    model="gpt-4o-mini",  
    api_key=openai_key
)

# Serper API key is automatically loaded from .env file
search_tool = SerperDevTool()

# ========================
# 3. Define Agents
# ========================
researcher = Agent(
  role='Market Researcher',
  goal='Find and analyze the latest trends in the AI industry',
  backstory="""You are an expert market researcher. You are skilled at
  finding the most relevant and up-to-date information on any given
  topic, and you are known for your ability to synthesize complex
  information into clear and concise summaries.""",
  verbose=True,
  allow_delegation=False,
  tools=[search_tool],
  llm=gemini_llm
)

writer = Agent(
  role='Content Writer',
  goal='Write a compelling and engaging blog post about the latest AI trends',
  backstory="""You are a renowned content writer, known for your ability
  to create engaging and informative content. You have a knack for
  turning complex topics into easy-to-understand articles that
  resonate with a wide audience.""",
  verbose=True,
  allow_delegation=True,
  llm=gemini_llm
)

# ========================
# 4. Define Tasks
# ========================
research_task = Task(
  description="""Research the latest trends in the AI industry.
  Your research should focus on the most significant advancements,
  emerging technologies, and key players. The final output should be a
  detailed report with your findings.""",
  expected_output='A comprehensive report summarizing the latest AI trends.',
  agent=researcher
)

write_task = Task(
  description="""Write a blog post based on the research findings.
  The blog post should be engaging, informative, and accessible to a
  non-technical audience. It should highlight the key trends and their
  potential impact on the future.""",
  expected_output='A 500-word blog post on the latest AI trends.',
  agent=writer
)

# ========================
# 5. Run Crew
# ========================
try:
    print("🚀 Starting CrewAI execution...")
    marketing_crew = Crew(
      agents=[researcher, writer],
      tasks=[research_task, write_task],
      process=Process.sequential,
      verbose=True
    )

    result = marketing_crew.kickoff()
    blog_content = result.raw   # <--- THIS is the text we want to summarize
    print("✅ CrewAI execution completed successfully!")

except Exception as e:
    print(f"❌ CrewAI execution failed: {str(e)}")
    if "quota" in str(e).lower() or "rate" in str(e).lower():
        print("\n💡 This appears to be a quota/billing issue with your OpenAI API.")
        print("Solutions:")
        print("1. Check your OpenAI billing at: https://platform.openai.com/usage")
        print("2. Add billing information if you haven't already")
        print("3. Wait if you've hit rate limits")
        print("4. Try using a different API key")
        
        # Create a sample blog content for demonstration
        print("\n📝 Using sample content for demonstration...")
        blog_content = """
# The Latest AI Trends Shaping 2025

Artificial Intelligence continues to evolve at a rapid pace, with several key trends emerging in 2025:

## 1. Generative AI Mainstream Adoption
Generative AI has moved from experimental to essential, with businesses across industries integrating AI-powered content creation, code generation, and design tools into their daily operations.

## 2. AI Safety and Regulation
Governments worldwide are implementing comprehensive AI regulations, focusing on transparency, accountability, and ethical use of AI systems.

## 3. Multimodal AI Systems
The latest AI models can seamlessly process text, images, audio, and video, enabling more natural human-computer interactions.

## 4. Edge AI Computing
AI processing is moving closer to data sources, reducing latency and improving privacy through on-device AI capabilities.

## 5. AI in Scientific Discovery
AI is accelerating breakthroughs in drug discovery, materials science, and climate modeling, with several major discoveries attributed to AI assistance.

## Key Players
- OpenAI continues to lead with GPT models
- Google's Gemini family of models
- Anthropic's Claude series
- Meta's open-source Llama models
- Microsoft's Copilot integration across products

The AI landscape in 2025 is characterized by increased accessibility, safety focus, and real-world applications that are transforming industries and daily life.
"""
    else:
        print("Please check your internet connection and API keys.")
        sys.exit(1)

# ========================
# 6. Summarize Blog Content with ChatGPT
# ========================
def summarize_with_chatgpt(text, lines=35):
    """Summarize the given text into ~30-40 lines using ChatGPT."""
    prompt = f"""
    Summarize the following blog post into around {lines} clear lines.
    - Each line should be a separate bullet point.
    - Keep it concise, factual, and easy to understand.
    - Avoid redundancy.

    Blog post:
    {text}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful summarizer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ Summarization failed: {str(e)}")
        # Return a simple fallback summary
        lines_list = text.split('\n')
        # Take key lines and create a basic summary
        summary_lines = [line.strip() for line in lines_list if line.strip() and not line.startswith('#')]
        return '\n'.join(f"• {line}" for line in summary_lines[:lines] if len(line) > 20)

# Generate summary
print("📝 Generating summary...")
summary = summarize_with_chatgpt(blog_content, lines=35)

# ========================
# 7. Save Outputs
# ========================
try:
    with open("blog_post.md", "w", encoding="utf-8") as f:
        f.write(blog_content)
    print("✅ Blog post saved to blog_post.md")

    with open("blog_post_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    print("✅ Summary saved to blog_post_summary.txt")

    print(f"\n📊 Summary ({len(summary.split('•'))} points):")
    print("=" * 50)
    print(summary)
    print("=" * 50)

except Exception as e:
    print(f"❌ Error saving files: {str(e)}")

print("\n🎉 Script execution completed!")
