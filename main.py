"""LangSmith tutorial examples for tracing, tools, datasets, and evaluation.

Run an example with:
    uv run python main.py --example <name>

The sentiment-evaluation example runs by default.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = "openrouter/free"


# 1. Tracing a function and an OpenAI-compatible chat request
def run_tracing_example() -> None:
    """Trace a word-count tool and a chat response in LangSmith."""
    from openai import OpenAI
    from langsmith import traceable
    from langsmith.wrappers import wrap_openai

    client = wrap_openai(
        OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=OPENROUTER_BASE_URL,
        )
    )

    @traceable(run_type="tool", name="Count Words")
    def count_words(text: str) -> int:
        """Return the number of whitespace-separated words."""
        return len(text.split())

    @traceable(name="ChatBot")
    def chat_bot(text: str) -> str:
        word_count = count_words(text)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Please respond to the user's "
                        "request only based on the given context."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Is this text long? It has {word_count} words.",
                },
            ],
        )
        return response.choices[0].message.content

    sample_text = (
        "This is a sample text to demonstrate the LangSmith tracing capabilities. "
        "It should be long enough to test the word counting functionality."
    )
    print(chat_bot(sample_text))


# 2. Giving a LangChain agent a local Python tool
def run_local_tool_example() -> None:
    """Let an agent call a Python function to look up a favorite color."""
    from langchain.agents import create_agent
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=MODEL_NAME,
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )

    def get_favorite_color(name: str) -> str:
        """Look up a person's favorite color by name."""
        favorite_colors = {
            "sahasra": "light pink",
            "rohit": "red",
            "raghu": "blue",
            "pavani": "pink",
            "sai": "purpule",
            "neeha": "green",
            "lokesh": "burgandy",
            "shreya": "yellow",
            "santhosh": "orange",
        }
        return favorite_colors.get(name.strip().lower(), "Color not found")

    agent = create_agent(model=model, tools=[get_favorite_color])
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "What is rohit's favorite color?"}]}
    )
    print(response["messages"][-1].content)


# 3. Connecting an agent to a local MCP server over standard input/output
async def run_mcp_tool_example() -> None:
    """Call the favorite-color tool provided by mcp_server.py."""
    from langchain.agents import create_agent
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(
        model=MODEL_NAME,
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=OPENROUTER_BASE_URL,
    )
    server_path = Path(__file__).with_name("mcp_server.py")
    client = MultiServerMCPClient(
        {
            "color": {
                "command": sys.executable,
                "args": [str(server_path)],
                "transport": "stdio",
            }
        }
    )

    agent = create_agent(model=model, tools=await client.get_tools())
    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What is rohit's favorite color?"}]}
    )
    print(response["messages"][-1].content)


# 4. Creating a reusable LangSmith dataset for evaluation
def create_sentiment_dataset() -> None:
    """Create the sentiment dataset and add only examples not already present."""
    from langsmith import Client

    client = Client()
    dataset_name = "sentiment_analysis"
    examples = [
        {
            "inputs": {"text": "The staff were friendly and helpful."},
            "outputs": {"label": "positive"},
        },
        {
            "inputs": {"text": "The package arrived damaged and late."},
            "outputs": {"label": "negative"},
        },
        {
            "inputs": {"text": "Setup was simple, and everything worked perfectly."},
            "outputs": {"label": "positive"},
        },
        {
            "inputs": {"text": "The instructions were confusing and incomplete."},
            "outputs": {"label": "negative"},
        },
        {
            "inputs": {"text": "Good value for the price; I would buy it again."},
            "outputs": {"label": "positive"},
        },
        {
            "inputs": {"text": "It stopped working after only two days."},
            "outputs": {"label": "negative"},
        },
    ]

    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(dataset_name=dataset_name)

    existing_examples = {
        (
            json.dumps(example.inputs, sort_keys=True),
            json.dumps(example.outputs, sort_keys=True),
        )
        for example in client.list_examples(dataset_id=dataset.id)
    }
    new_examples = [
        example
        for example in examples
        if (
            json.dumps(example["inputs"], sort_keys=True),
            json.dumps(example["outputs"], sort_keys=True),
        )
        not in existing_examples
    ]

    if new_examples:
        client.create_examples(dataset_id=dataset.id, examples=new_examples)

    print(
        f"Added {len(new_examples)} examples to LangSmith dataset "
        f"'{dataset_name}' ({len(examples) - len(new_examples)} already present)."
    )


# 5. Evaluating model output against dataset reference labels
def run_sentiment_evaluation() -> None:
    """Run sentiment classification over the LangSmith dataset."""
    from langsmith import Client
    from langsmith.wrappers import wrap_openai
    from openai import OpenAI

    openai_client = wrap_openai(
        OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=OPENROUTER_BASE_URL,
        )
    )

    def classify_sentiment(inputs: dict[str, str]) -> dict[str, str]:
        response = openai_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a sentiment analysis assistant. Classify the "
                        "sentiment of the user's input as 'positive' or 'negative'."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Classify the sentiment of the following text: "
                        f"{inputs['text']}"
                    ),
                },
            ],
        )
        return {"label": response.choices[0].message.content.strip().lower()}

    def exact_match(
        outputs: dict[str, str], reference_outputs: dict[str, str]
    ) -> dict[str, bool]:
        return {"score": outputs["label"] == reference_outputs["label"]}

    Client().evaluate(
        classify_sentiment,
        data="sentiment_analysis",
        evaluators=[exact_match],
        experiment_prefix="sentiment-evals",
    )


EXAMPLES = {
    "tracing": run_tracing_example,
    "local-tool": run_local_tool_example,
    "mcp-tool": lambda: asyncio.run(run_mcp_tool_example()),
    "create-dataset": create_sentiment_dataset,
    "sentiment-evaluation": run_sentiment_evaluation,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--example",
        choices=EXAMPLES,
        default="sentiment-evaluation",
        help="Tutorial example to run (default: sentiment-evaluation)",
    )
    args = parser.parse_args()
    EXAMPLES[args.example]()


if __name__ == "__main__":
    main()
