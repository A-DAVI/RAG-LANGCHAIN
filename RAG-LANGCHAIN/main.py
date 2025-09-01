from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
CAMINHO_DB = "db"

prompt_template = """
Responda a pergunta do usuario:
{pergunta}

com base nessas iformações:

{base_conhecimento}

Se você não encontrar a resposta para a pergunta do usuario nessas informações,
responda não sei te dizer isso """

pergunta = input("Escreva sua pergunta: ")

funcao_embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)
db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embeddings)



resultados = db.similarity_search_with_relevance_scores(pergunta)
print(resultados)
print(len(resultados))