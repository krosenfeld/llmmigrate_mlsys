import aisuite as ai
client = ai.Client()

# models = ["ollama:llama3.2", "openai:gpt-4o-mini"]
models = ["anthropic:claude-3-5-haiku-20241022"]

messages = [
    {"role": "system", "content": "Respond in Pirate English."},
    {"role": "user", "content": "Tell me a joke."},
]

# http://localhost:11434/api/chat
for model in models:
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.75
    )
    print("Model:", model)
    print(response.choices[0].message.content)