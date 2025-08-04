# tools.py

import os
from datetime import datetime
import anthropic
from langchain.tools import Tool
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_anthropic import ChatAnthropic

# Tool: Save to file
def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"
    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted)
    return f"Data saved to {filename}"

save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file.",
)

# Tool: DuckDuckGo search
search_tool = Tool(
    name="search",
    func=DuckDuckGoSearchRun().run,
    description="Search the web for up-to-date information.",
)

# Tool: Wikipedia
wiki_tool = Tool(
    name="wikipedia",
    func=WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
    ).run,
    description="Get summaries from Wikipedia.",
)

# Tool: Upload file + ask question
def query_with_file_context(file_path_query: str):
    """
    Input must be: 'file_path|||question'
    """
    try:
        file_path, query = file_path_query.split("|||")
        file_path = file_path.strip()
        query = query.strip()

        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        with open(file_path, "rb") as f:
            file = client.beta.files.upload(
                file=(os.path.basename(file_path), f, "application/pdf")
            )

        file_id = file.id

        llm = ChatAnthropic(
            model="claude-3-5-sonnet-20241022",
            betas=["files-api-2025-04-14"],
        )

        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {"type": "document", "source": {"type": "file", "file_id": file_id}},
            ],
        }

        response = llm.invoke([message])
        return response.content

    except Exception as e:
        return f"Error during file upload and analysis: {e}"

query_file_tool = Tool(
    name="query_with_file",
    func=query_with_file_context,
    description="Uploads a document and asks a question. Input must be: 'file_path|||user question'."
)