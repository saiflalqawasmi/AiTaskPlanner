import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# --- Agent 1: Summarizes a file ---
def summarize_file_agent(file_path: str) -> str:
    """Reads a text file and generates a concise summary."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    prompt = PromptTemplate.from_template(
        "Summarize the following text concisely in 2-3 sentences:\n\n{text}"
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"text": content})

# --- Agent 2: Counts specific word occurrences ---
def count_word_agent(file_path: str, target_word: str) -> int:
    """Reads a text file and counts exact, case-insensitive occurrences of target_word."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    words = content.lower().split()
    target = target_word.lower().strip()
    
    # Strip punctuation from words for an accurate count
    clean_words = [w.strip(".,!?:;\"'()[]{}") for w in words]
    return clean_words.count(target)

if __name__ == "__main__":
    # Setup dummy text file for testing
    sample_file = "sample.txt"
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write("""Artificial intelligence (AI) is transforming various industries by automating tasks, 
analyzing vast amounts of data, and enhancing decision-making processes. In healthcare, 
AI-powered systems assist in diagnosing diseases early and personalizing treatment plans. 
In finance, algorithms detect fraudulent activities and optimize investment strategies.""")

    summary = summarize_file_agent(sample_file)
    word_count = count_word_agent(sample_file, target_word="AI")

    print("=== Task 1 Execution ===")
    print(f"Summary:\n{summary}\n")
    print(f"Count of word 'AI': {word_count}")

    # Clean up test file
    if os.path.exists(sample_file):
        os.remove(sample_file)