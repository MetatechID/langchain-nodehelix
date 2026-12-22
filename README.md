# langchain-nodehelix

[LangChain](https://docs.langchain.com) chat model for DeepSeek, GLM and Seed through [NodeHelix](https://nodehelix.io/?utm_source=pypi&utm_medium=package). NodeHelix by Metatech is an OpenAI-compatible AI API, paid per use with no subscription.

Step-by-step guide: [Use DeepSeek in LangChain](https://nodehelix.io/lp/langchain-deepseek?utm_source=pypi&utm_medium=package).

## Setup

```bash
pip install langchain-nodehelix
```

1. [Create a NodeHelix account](https://nodehelix.io/register?utm_source=pypi&utm_medium=package) and add balance.
2. Open AI Studio in the dashboard and create an API key. It starts with `nh_sk_`.
3. Set it as `NODEHELIX_API_KEY`.

## Chat

```python
from langchain_nodehelix import ChatNodeHelix

llm = ChatNodeHelix(model="deepseek-v4.1-flash")
llm.invoke("Write a haiku about Jakarta.").text
```

Stream the answer:

```python
for chunk in llm.stream("Count from 1 to 10."):
    print(chunk.text, end="")
```

An answer stops at 4,096 tokens unless you set `max_tokens`. The highest limit is 32,768.

## Tools

```python
from langchain_core.tools import tool

@tool
def weather(city: str) -> str:
    """Get the weather in a city."""
    return "31C, rain"

llm.bind_tools([weather]).invoke("What is the weather in Jakarta?").tool_calls
```

## Structured output

```python
from pydantic import BaseModel

class Place(BaseModel):
    city: str
    country: str

llm.with_structured_output(Place).invoke("What is the capital of Indonesia?")
```

## Reasoning

For models that can reason, set the depth with `reasoning_effort`. When the model returns its reasoning, it is in `additional_kwargs["reasoning_content"]`.

```python
ChatNodeHelix(model="deepseek-v4-pro", reasoning_effort="high")
```

## Models

See the [live model list](https://nodehelix.io/api/v1/models) and [current prices](https://nodehelix.io/pricing?utm_source=pypi&utm_medium=package). The list also has image and video models, which do not work with this class.

## Help

[Documentation](https://nodehelix.io/docs?utm_source=pypi&utm_medium=package) · [support@nodehelix.io](mailto:support@nodehelix.io)

## License

[MIT](LICENSE)
