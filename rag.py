import os
from dotenv import load_dotenv
from google import genai
from question_vector import load_index, retrieve_relevant_chunks

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("API key not found in .env file")

client = genai.Client(api_key=api_key)

def ask_gemini(question, context):
    prompt = f"Answer the question based only on the following context:\n\n{context}\n\nQuestion: {question}"
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

if __name__ == "__main__":
    index,chunks = load_index()
    print("✅ Document vectors loaded. Ready for Q&A!\n")

    while True:
        q = input("Ask a question (or type 'exit'): ").strip()
        if q.lower() == "exit":
            break
        relevant = retrieve_relevant_chunks(q, index, chunks)
        context = "\n\n".join(relevant)
        answer = ask_gemini(q, context)
        print("\n🧩 Answer:\n", answer, "\n")

