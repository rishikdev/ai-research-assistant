import os
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from tools import search_tool, wiki_tool, save_tool, query_file_tool
from fpdf import FPDF

from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.memory import ConversationBufferMemory

# Initial setup
# Include an environment variable called ANTHROPIC_API_KEY with the API key
load_dotenv()
os.makedirs("temp", exist_ok=True)

# Output schema
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Function to generate a PDF document of the chat history
def generate_chat_pdf(messages, filename="chat_history.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    for i in range(0, len(messages), 2):
        user_msg = messages[i]
        ai_msg = messages[i + 1] if i + 1 < len(messages) else None

        pdf.set_text_color(0)
        pdf.multi_cell(0, 10, f"User: {user_msg.content}")

        if ai_msg:
            try:
                structured = parser.parse(ai_msg.content[0]["text"])
                pdf.set_text_color(0, 0, 128)
                pdf.multi_cell(0, 10, f"AI Summary: {structured.summary}")

                if structured.sources:
                    pdf.set_text_color(100)
                    for source in structured.sources:
                        pdf.multi_cell(0, 10, f"    - {source}")
                else:
                    pdf.multi_cell(0, 10, f"    - No sources provided.")
            except Exception:
                pdf.set_text_color(255, 0, 0)
                pdf.multi_cell(0, 10, f"AI (raw): {ai_msg.content}")

        pdf.ln(5)

    pdf.output(filename)
    return filename

# Memory setup
memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")

# Session-based memory for multi-turn chat
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True, memory_key="chat_history")

# LangChain LLM + prompt setup
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", betas=["files-api-2025-04-14"])
parser = PydanticOutputParser(pydantic_object=ResearchResponse)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that can use tools such as web search, Wikipedia, or document analysis.
            Always use tools when needed. 
            **Always** wrap the output in this format and never provide other text:\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

# Tools and agent setup
tools = [search_tool, wiki_tool, save_tool, query_file_tool]
agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, memory=st.session_state.memory, verbose=True)

# Streamlit UI
st.set_page_config(page_title="AI Research Assistant", layout="centered")
st.title("AI Research Assistant")
st.markdown("Upload a document and ask a question. The AI will use tools such as search, Wikipedia, and document analysis to generate a structured answer.")

uploaded_file = st.file_uploader("Upload a document (PDF, TXT, DOCX)", type=["pdf", "txt", "docx"])
query = st.text_input("Enter your question")

if st.button("Submit") and query:
    try:
        # Save uploaded file
        file_path = None
        if uploaded_file:
            file_path = os.path.join("temp", uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.read())
            query_input = f"{file_path} ||| {query}"  # Pass to `query_file_tool`
        else:
            query_input = query  # Regular query

        st.info("Running agent with tools...")
        raw_response = agent_executor.invoke({"query": query_input})

        try:
            structured = parser.parse(raw_response.get("output")[0]["text"])
            st.success("Structured AI Response:")
            
            # Show summary
            st.markdown(f"**Summary:** {structured.summary}")
            
            # Show sources only if present and non-empty
            if hasattr(structured, "sources") and structured.sources:
                st.markdown("**Sources:**")
                for source in structured.sources:
                    st.markdown(f"- {source}")
            else:
                st.markdown("_No sources provided._")
        except Exception as parse_err:
            st.warning("Could not parse structured output. Showing raw result:")
            st.write(raw_response)

    except Exception as e:
        st.error(f"Something went wrong: {e}")

# Memory / chat history
with st.expander("Show conversation history"):
    messages = st.session_state.memory.chat_memory.messages

    for i in range(0, len(messages), 2):
        user_msg = messages[i]
        ai_msg = messages[i + 1] if i + 1 < len(messages) else None

        # Divider between chat rounds
        if i > 1:
            st.markdown("---")

        # Show user message
        if user_msg.type == "human":
            st.markdown(f"**User:** {user_msg.content}")

        # Show AI message with structured formatting
        if ai_msg and ai_msg.type == "ai":
            try:
                structured = parser.parse(ai_msg.content[0]["text"])
                st.markdown("**AI:**")
                st.markdown(f"- **Summary:** {structured.summary}")

                if structured.sources:
                    st.markdown(f"- **Sources:**")
                    for source in structured.sources:
                        st.markdown(f"&emsp;&emsp;- {source}")  # Double indent using HTML entity
                else:
                    st.markdown("&emsp;&emsp;- _No sources provided._")
            except Exception:
                # Fallback for unstructured replies (like greetings)
                st.markdown(f"**AI:** {ai_msg.content}")

# Button to download the chat history
if st.button("Download Chat as PDF"):
        pdf_path = generate_chat_pdf(messages)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="Click here to download",
                data=f,
                file_name="chat_history.pdf",
                mime="application/pdf"
            )