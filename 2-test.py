from llm import chat

question = input("回答这个问题，你是谁？")
answer1 = chat(question)
print("LLM的回答:", answer1)