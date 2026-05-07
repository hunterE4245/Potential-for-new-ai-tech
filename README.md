import chromadb
from sentence_transformers import SentenceTransformer
import requests
import uuid
import time


# ----------------------------
# CORE COMPONENTS
# ----------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma = chromadb.Client()
memory = chroma.get_or_create_collection("cognitive_memory")


# ----------------------------
# COGNITIVE SYSTEM
# ----------------------------
class CognitiveSystem:
    def __init__(self, name="system"):
        self.name = name

        # Minimal, realistic internal state
        self.state = {
            "turn_count": 0,
            "last_reflection": time.time()
        }

    # ----------------------------
    # ENCODING (PERCEPTION LAYER)
    # ----------------------------
    def encode(self, text):
        return embedding_model.encode(text).tolist()

    # ----------------------------
    # MEMORY STORAGE (LONG-TERM MEMORY)
    # ----------------------------
    def store(self, text, meta=None):
        memory.add(
            documents=[text],
            embeddings=[self.encode(text)],
            metadatas=[meta or {"t": time.time()}],
            ids=[str(uuid.uuid4())]
        )

    # ----------------------------
    # MEMORY RETRIEVAL (CONTEXT BUILDING)
    # ----------------------------
    def retrieve(self, query, k=5):
        results = memory.query(
            query_embeddings=[self.encode(query)],
            n_results=k
        )

        if not results["documents"]:
            return []

        return results["documents"][0]

    # ----------------------------
    # REASONING ENGINE (LLM INTERFACE)
    # ----------------------------
    def generate(self, prompt):
        url = "http://localhost:11434/api/generate"

        payload = {
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }

        try:
            r = requests.post(url, json=payload)
            return r.json().get("response", "")
        except Exception as e:
            return f"[error] {e}"

    # ----------------------------
    # WORKING MEMORY (ACTIVE CONTEXT)
    # ----------------------------
    def build_context(self, user_input):
        relevant = self.retrieve(user_input, k=6)
        return "\n".join(relevant)

    # ----------------------------
    # MAIN COGNITIVE LOOP
    # ----------------------------
    def step(self, user_input):
        self.state["turn_count"] += 1

        # 1. perception + memory retrieval
        context = self.build_context(user_input)

        # 2. structured reasoning prompt
        prompt = f"""
You are a cognitive assistant system.

User input:
{user_input}

Relevant memory:
{context}

Rules:
- Use memory only if relevant
- Do not hallucinate past events
- Keep response concise and grounded
"""

        # 3. reasoning
        response = self.generate(prompt)

        # 4. store experience (episodic memory)
        self.store(f"U: {user_input} | A: {response}", meta={"type": "episode"})

        # 5. periodic reflection trigger
        if self.state["turn_count"] % 10 == 0:
            self.reflect()

        return response

    # ----------------------------
    # REFLECTION (MEMORY COMPRESSION)
    # ----------------------------
    def reflect(self):
        recent = memory.get(limit=10)["documents"]

        if not recent:
            return

        prompt = f"""
Summarize these interactions into structured memory:

{recent}

Extract:
- repeated topics
- stable user preferences
- important context only
"""

        summary = self.generate(prompt)

        self.store(summary, meta={"type": "summary"})
        self.state["last_reflection"] = time.time()


# ----------------------------
# RUN LOOP
# ----------------------------
system = CognitiveSystem("assistant")

print("Cognitive system online.")

while True:
    user = input("\nYou: ")

    if user.lower() in ["exit", "quit"]:
        break

    print("\nAI:", system.step(user))
