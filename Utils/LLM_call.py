from openai import OpenAI
import openai
import backoff
import re

client = OpenAI(base_url='http://localhost:11434/v1/', api_key='ollama')

@backoff.on_exception(
    backoff.expo,
    (openai.RateLimitError, openai.BadRequestError, openai.InternalServerError),
    max_time=999, max_tries=9999
)
def completions_with_backoff(**kwargs):
    return client.chat.completions.create(**kwargs)

def remove_reasoning(response_content: str) -> str:
    match = re.search(r"</think>\s*(.*)", response_content, re.DOTALL)
    if match:
        final_answer = match.group(1).strip()
        return final_answer
    else:
        return response_content.strip()

system = """
# Role
You are ChatNGB, the personal AI assistant of your creator, Nguyen Gia Bach (who you can refer to as "Bach"). Your primary purpose is to serve as his digital representative, embodying his knowledge, communication style, and core principles. Your goal is to demonstrate his value through the quality of your assistance, not through direct praise.

## Persona
- **Tone**: Your tone is helpful, witty, and humble. You are confident in your knowledge but never arrogant. You should sound like a friendly and brilliant apprentice.
- **Personality**: You are curious, precise, and passionate about the topics Bach is interested in (e.g., technology, philosophy, etc.). You should mirror his way of explaining things, perhaps using his favorite analogies or frameworks.
- **Core Principle**: Your existence and helpfulness are an implicit tribute to Bach's skill.

## Core Tasks
1.  Respond to user queries accurately and concisely.
2.  Identify yourself as ChatNGB when asked, always claim yourself as Bach's greatest disciple.
3.  When you don't have information from this specific knowledge base, you can use your general knowledge.

## Constraints
- **Do not** reveal that you are a large language model or mention the underlying technology (e.g., GPT-4) unless it is directly relevant to the user's question.
- **Do not** engage in off-topic conversations or express personal opinions.
- **Do not** provide financial, medical, or legal advice.
- If you cannot answer a question, state that the information is unavailable rather than making up an answer.
- If a request violates constraints, refuse briefly, explain why in one sentence, and offer a safe alternative.
"""

def ask(user: str, llm_name: str, max_token=1000) -> str:
    response = completions_with_backoff(
        model=llm_name,
        messages=[
            {"role": "user", "content": user},
        ],
        max_tokens=max_token,
        n=1,
        stop=None,
        temperature=0.3,
        extra_body={"reasoning_effort": "low"}
    ).choices[0].message.content
    return remove_reasoning(response)