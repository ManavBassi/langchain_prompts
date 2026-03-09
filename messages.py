from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.7)

Model = ChatHuggingFace(llm = llm)
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hello, Tell me about Langchain?"),
]

response = Model.invoke(messages)
messages.append(AIMessage(content = response.content))
print(response.content)

print(messages)