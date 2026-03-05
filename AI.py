import os #Alot of this first section is pasted in. This is because It has to be pretty exact because it's based on outside software and not built in python functions.
import sys
import time
import string
sys.stderr = open(os.devnull, 'w')
from llama_cpp import Llama
from sentence_transformers import SentenceTransformer
import chromadb
model_path = "./Mistral"
llm_client = Llama(
    model_path="./Mistral/mistral-7b-v0.1.Q4_0.gguf",
    n_ctx=2048,
    verbose=False,
    n_gpu_layers=35)
sys.stderr = sys.__stderr__
embedder = SentenceTransformer("all-MiniLM-L6-v2")
rag_client = chromadb.PersistentClient(path="./rag_db")

collection = rag_client.get_or_create_collection("my_knowledge")

if collection.count() == 0:
    docs = [
        "I am a helpful AI assistant created to answer questions and have conversations.",
        "I can help with various tasks like answering questions, providing information, and having friendly conversations.",
        "My purpose is to be helpful, harmless, and honest in all interactions."]
    embeddings = embedder.encode(docs)
    for i, emb in enumerate(embeddings):
        collection.add(documents=[docs[i]], embeddings=[emb.tolist()], ids=[str(i)])

def load_document(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        chunks = [chunk.strip() for chunk in content.split('\n\n') if chunk.strip()]
        if not chunks:
            print(f"⚠ No content found in {file_path}")
            return 0
        embeddings = embedder.encode(chunks)
        existing_ids = len(collection.get()['ids'])
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            collection.add(
                documents=[chunk],
                embeddings=[emb.tolist()],
                ids=[f"doc_{existing_ids}_{i}"])
        print(f"✓ Loaded {len(chunks)} chunks from {file_path}")
        return len(chunks)
    except FileNotFoundError:
        print(f"✗ File not found: {file_path}")
        return 0
    except Exception as e:
        print(f"✗ Error loading {file_path}: {e}")
        return 0
def load_folder(folder_path):
    try:
        files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
        total = 0
        for filename in files:
            file_path = os.path.join(folder_path, filename)
            total += load_document(file_path)
        return total
    except FileNotFoundError:
        print(f"✗ Folder not found: {folder_path}")
        return 0
if os.path.exists("./documents"):
    print("Loading documents from ./documents folder...")
    load_folder("./documents")
    print()

questions = []
answers = []

with open("./documents/history_questions.txt", "r") as f:
    questions = [q.strip() for q in f.readlines() if q.strip()]

with open("./documents/history_answers.txt", "r") as f:
    answers = [a.strip() for a in f.readlines() if a.strip()]
History = []
Active = True
learned_count = collection.count()
print("Commands: 'load [filepath]', 'load folder [folderpath]', 'remember this', 'exit'\n")

while Active:
    UserInput = input("You: ")
    if UserInput.lower() in ["exit", "bye", "quit"]:
        print("Goodbye!")
        break
    if UserInput.lower().startswith('load folder '):
        folder_path = UserInput[12:].strip()
        load_folder(folder_path)
        continue
    if UserInput.lower().startswith('load '):
        file_path = UserInput[5:].strip()
        load_document(file_path)
        continue
    if any(keyword in UserInput.lower() for keyword in
           ['remember this', 'save this', 'remember that', 'save that', 'learn this']):
        if len(History) > 0:
            last_exchange = f"User asked: {History[-1]['User']}. Answer: {History[-1]['Bot']}"
            embedding = embedder.encode([last_exchange])[0]
            collection.add(
                documents=[last_exchange],
                embeddings=[embedding.tolist()],
                ids=[f"learned_{learned_count}"])
            learned_count += 1
            print("✓ Saved to knowledge base!")
        continue
    if "question" in UserInput.lower():
        last_word = UserInput.split()[-1].strip(string.punctuation)
        if last_word.isdigit():
            num = int(last_word) - 1
            if 0 <= num < len(questions):
                Answer = questions[num]
                print("Bot:", Answer)
                continue

    if "answer" in UserInput.lower():
        last_word = UserInput.split()[-1].strip(string.punctuation)
        if last_word.isdigit():
            num = int(last_word) - 1
            if 0 <= num < len(answers):
                Answer = answers[num]
                print("Bot:", Answer)
                continue
    query_emb = embedder.encode([UserInput])
    results = collection.query(
        query_embeddings=query_emb.tolist(),
        n_results=1)
    if 'documents' in results and results['documents'] and results['documents'][0]:
        Context = results['documents'][0][0]
    else:
        Context = "No relevant context found."
    conversation = ""
    for entry in History[-5:]:
        conversation += f"User: {entry['User']}\nAssistant: {entry['Bot']}\n"

    prompt = f"""You are a helpful assistant. If the context below is relevant to the question, use it. Otherwise, just have a normal conversation. You also are a capable flash card bot, who can read text files and provide the question when asked, and the answer when asked.
    
Context: {Context}

{conversation}User: {UserInput}
Assistant:"""

    print("Bot: ", end="", flush=True)

    start = time.time()
    Answer = ""

    for chunk in llm_client(
            prompt,
            max_tokens=100,
            temperature=0.7,
            echo=False,
            stream=True,
            stop=["\n", "User:", "Assistant:"]):
        text = chunk["choices"][0]["text"]
        Answer += text
        print(text, end="", flush=True)

    print()
    elapsed = time.time() - start
    print(f"(Generated in {elapsed:.2f} seconds)")

    Answer = Answer.strip()
    History.append({"User": UserInput, "Bot": Answer})
