import os
import ollama
import chromadb

from pypdf import PdfReader
def load_pdfs(folder_path):
    documents = []
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            path = os.path.join(folder_path,filename)
            reader = PdfReader(path)
            
            text = ""
            for page in reader.pages:
                text += page.extract_text()+ "\n"
            documents.append({
                "filename": filename,
                "text": text
            })
            print(f"Loaded: {filename} ({len(reader.pages)} pages)")
        
    return documents

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk= text[start:end]
        chunks.append(chunk)
        start+= chunk_size - overlap
    return chunks

def extract_course_code(filename):
    import re
    match = re.search(r'[A-Z]{2,3}\d{4}', filename.upper())
    return match.group(0) if match else "UNKNOWN"

def chunk_documents(documents):
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc["text"])
        course_code = extract_course_code(doc["filename"])
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "id": f"{doc['filename']}_chunk_{i}",
                "text": chunk,
                "source": doc["filename"],
                "course_code": course_code
            })
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks
def build_vector_store(chunks):
    client = chromadb.Client()
    collection =  client.create_collection("syllabi")
    text = []
    ids = []
    metadatas = []
    
    for i, chunk in enumerate(chunks):
        print(f"Embedding chunk {i+1}/{len(chunks)}...", end="\r")
        response = ollama.embed(
            model="nomic-embed-text",
            input=chunk["text"]
        )
        
        collection.add(
            ids=[chunk["id"]],
            embeddings=[response["embeddings"][0]],
            documents=[chunk["text"]],
            metadatas=[{"source": chunk["source"], "course_code": chunk["course_code"]}]
        )
    print(f"\nDone. {collection.count()} chunks stored in vector DB.")
    return collection

def retrieve(question, collection, n_results=5, source_filter=None):
    response = ollama.embed(
        model="nomic-embed-text",
        input=question
    )
    
    results = collection.query(
        query_embeddings=[response["embeddings"][0]],
        n_results=n_results,
        where=source_filter
    )
    
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    
    return chunks, sources

def ask(question, collection, source_filter=None):
    import re
    match = re.search(r'[A-Z]{2,3}\d{4}', question.upper())
    course_filter= {"course_code": match.group(0)} if match else None
    chunks, sources = retrieve(question, collection, n_results=5, source_filter=course_filter)
    context= "\n\n".join(chunks)
    
    prompt = f"""You are a helpful university assistant. Answer the question using only the context provided. Be direct and specific.

Context:
{context}

Question: {question}

Give a clear, direct answer based only on the context above. Do not add commentary."""
    response = ollama.chat(
        model="llama3",
        messages=[{"role": "user", "content": prompt}]
    )
    print("\n===ANSWER===")
    print(response["message"]["content"])
    print(f"\nSources: {set(sources)}")    
    

#test
docs =  load_pdfs("syllabi")
chunks =  chunk_documents(docs)
collection = build_vector_store(chunks)
print("\nReady! Ask questions about your syllabi (type 'quit' to exit)\n")

while True:
    question = input("Question: ").strip()
    if question.lower() == "quit":
        break
    if question:
        ask(question, collection)
        print()