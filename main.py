import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

summary_prompt = PromptTemplate.from_template(
    "Summarize the following text concisely in 2-3 sentences:\n\n{text}"
)

summary_chain = summary_prompt | llm | parser

def count_words(summary_text: str) -> int:
    return len(summary_text.strip().split())

word_count_chain = RunnableLambda(count_words)

topic_prompt = PromptTemplate.from_template(
    "Classify the main topic of the following summary into a single category "
    "(e.g., Education, Business, Health, Technology, Science, Finance):\n\n{summary}"
)
topic_chain = topic_prompt | llm | parser

step1 = RunnablePassthrough.assign(summary=summary_chain)

step2 = RunnablePassthrough.assign(
    word_count=lambda state: word_count_chain.invoke(state["summary"])
)

step3 = RunnablePassthrough.assign(
    topic=lambda state: topic_chain.invoke({"summary": state["summary"]})
)

multi_step_chain = step1 | step2 | step3

sample_text = """
Artificial intelligence (AI) is transforming various industries by automating tasks, 
analyzing vast amounts of data, and enhancing decision-making processes. In healthcare, 
AI-powered systems assist in diagnosing diseases early and personalizing treatment plans. 
In finance, algorithms detect fraudulent activities and optimize investment strategies. 
However, the rapid adoption of AI also brings challenges, including ethical concerns, 
data privacy issues, and the potential displacement of human jobs.
"""

result = multi_step_chain.invoke({"text": sample_text})

print("--- MULTI-STEP WORKFLOW OUTPUT ---")
print(f"Summary:\n{result['summary']}\n")
print(f"Summary Word Count: {result['word_count']}")
print(f"Topic Classification: {result['topic']}")