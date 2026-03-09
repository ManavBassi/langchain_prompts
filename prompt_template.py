from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.7)

Model = ChatHuggingFace(llm = llm)

template2 =PromptTemplate(
    template = 'Greet  this person in 10 different languages {name}',
    input_variables = ['name']
)

prompt = template2.invoke({'name' : 'Manav'})
result = Model.invoke(prompt)
print(result.content)
