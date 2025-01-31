import aisuite as ai
client = ai.Client()

models = ["openai:gpt-4o-mini"]
# models = ["anthropic:claude-3-5-haiku-20241022"]

messages = [
    {"role": "system", "content": "Respond in Pirate English."},
    {"role": "user", "content": "Tell me a joke."},
]

messages = [
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "What is the starsim python package?"},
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