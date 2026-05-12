import gradio as gr
import anthropic
import os
from dotenv import load_dotenv
from retriever import get_retriever

MAX_MESSAGES = 10

load_dotenv()
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
retriever = get_retriever()


def build_system_prompt(context_docs):
    context = "\n\n".join(doc.page_content for doc in context_docs)
    system_prompt = f"""
    You are a helpful assistant that answers questions about Anthony Louwagie's
    professional background. Use only the context below to answer.
    If something isn't covered, say so honestly.
        
    --- CONTEXT ---
    {context}
    """

    return system_prompt


def chat(message, history):
    if len(history) >= MAX_MESSAGES:
        yield "Thanks for your interest! Reach out to me directly on LinkedIn to continue the conversation."
        return

    relevant_docs = retriever.invoke(message)
    system_prompt = build_system_prompt(relevant_docs)

    messages = []
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": message})

    response = ""
    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system_prompt,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            response += text
            yield response


gr.ChatInterface(
    fn=chat,
    title="Ask me about my experience",
).launch()
