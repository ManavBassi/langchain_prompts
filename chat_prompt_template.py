from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ('system', 'You are a helpful {domain} expert'),
    ('human',' explian in simple 10 words about {topic}')
]
)

prompt = chat_template.invoke({
    'domain':'AI',
    'topic':'LLM'
})

print(prompt)