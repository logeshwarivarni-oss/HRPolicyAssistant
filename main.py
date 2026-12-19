
import os
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq


# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")



if not GROQ_API_KEY:
    raise ValueError("Groq API key not found in .env file")

client_groq = Groq(api_key=GROQ_API_KEY)


# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Read HR policy PDF
PDF_FILE = "policy_5pages.pdf"

if not os.path.exists(PDF_FILE):
    raise FileNotFoundError("policy_5pages.pdf not found")

pdf = PdfReader(PDF_FILE)

print("Total PDF Pages:", len(pdf.pages))


# Create ChromaDB
client = chromadb.Client()

collection = client.get_or_create_collection(
    name="hr_policy"
)


# Extract and split PDF text
documents = []
metadatas = []
ids = []

chunk_size = 1000
overlap = 150

for page_number, page in enumerate(pdf.pages, start=1):

    text = page.extract_text() or ""

    for start in range(0, len(text), chunk_size - overlap):

        chunk = text[start:start + chunk_size]

        if chunk.strip():
            documents.append(chunk)
            metadatas.append({"page": page_number})
            ids.append(f"chunk_{len(ids)}")


if not documents:
    raise ValueError("No text could be extracted from the PDF.")


# Generate embeddings
embeddings = model.encode(documents).tolist()


# Store in ChromaDB
if collection.count() == 0:

    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )


print("PDF processing completed!")
print("Total chunks:", len(documents))
print("Stored in ChromaDB:", collection.count())


# Agent 1 - Retrieve policy information
def retrieve_policy(query):

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(5, collection.count())
    )

    print("\nRetrieved Policy Information:")

    for i in range(len(results["documents"][0])):

        print("\nChunk:", i + 1)
        print("Page:", results["metadatas"][0][i]["page"])
        print(results["documents"][0][i])

    return results


# Agent 1 - Generate answer
def generate_answer(query, results):

    context = ""

    for i in range(len(results["documents"][0])):

        page = results["metadatas"][0][i]["page"]
        content = results["documents"][0][i]

        context += f"\nPDF Page {page}:\n{content}\n"

    prompt = f"""
You are an HR Policy Assistant.

Answer the employee question using ONLY the provided HR policy.

Question:
{query}

Policy:
{context}

Instructions:
1. Give a clear and simple answer.
2. Include only information supported by the policy.
3. Mention PDF page numbers and section numbers when available.
4. Do not confuse section numbers with page numbers.
5. If information is missing, clearly say:
"The information is not available in the provided HR policy."
6. Do not add assumptions.
"""

    response = client_groq.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=2000
    )

    answer = response.choices[0].message.content

    if not answer or not answer.strip():
        return "No answer generated. Please try again."

    return answer


# Agent 2 - Verify answer
def verify_answer(query, answer, results):

    context = ""

    for i in range(len(results["documents"][0])):

        page = results["metadatas"][0][i]["page"]
        content = results["documents"][0][i]

        context += f"\nPDF Page {page}:\n{content}\n"

    prompt = f"""
You are a strict HR Policy Verification Agent.

Verify Agent 1's answer using ONLY the provided policy.

Instructions:
1. Check every factual statement.
2. Check whether page citations are correct.
3. Check whether section citations are correct when provided.
4. Identify unsupported information.
5. Never use outside knowledge.
6. If all claims and citations are supported, return exactly PASS.
7. If corrections are needed, return REVISE followed by a short explanation.
8. If the requested information is missing and Agent 1 correctly says so, return PASS.

Return ONLY:
PASS

OR

REVISE: followed by the corrections needed.

POLICY:
{context}

QUESTION:
{query}

AGENT 1 ANSWER:
{answer}
"""

    response = client_groq.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=1500
    )

    result = response.choices[0].message.content

    if not result or not result.strip():
        return "EMPTY RESPONSE - Please retry verification."

    return result.strip()


# Agent 1 - Revise answer
def revise_answer(query, results, old_answer, feedback):

    context = ""

    for i in range(len(results["documents"][0])):

        page = results["metadatas"][0][i]["page"]
        content = results["documents"][0][i]

        context += f"\nPDF Page {page}:\n{content}\n"

    prompt = f"""
You are an HR Policy Answering Agent.

Correct your previous answer using Agent 2 feedback.

Instructions:
1. Use ONLY the provided policy information.
2. Include correct PDF page and section citations when available.
3. Do not add unsupported information.
4. If information is unavailable, clearly mention it.
5. Correct only the issues identified by Agent 2.

POLICY:
{context}

QUESTION:
{query}

PREVIOUS ANSWER:
{old_answer}

AGENT 2 FEEDBACK:
{feedback}

Provide the corrected final answer.
"""

    response = client_groq.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=1500
    )

    revised_answer = response.choices[0].message.content

    if not revised_answer or not revised_answer.strip():
        return old_answer

    return revised_answer


# Multi-Agent Workflow
def run_hr_assistant(question):

    print("\n" + "=" * 60)
    print("EMPLOYEE QUESTION:", question)
    print("=" * 60)

    # Retrieve policy information
    retrieved_data = retrieve_policy(question)

    # Agent 1 generates answer
    final_answer = generate_answer(question, retrieved_data)

    print("\nAGENT 1 - INITIAL ANSWER:")
    print(final_answer)

    verified = False

    # Agent 2 verifies and Agent 1 revises
    for attempt in range(2):

        verification = verify_answer(
            question,
            final_answer,
            retrieved_data
        )

        print("\nAGENT 2 - VERIFICATION:")
        print(verification)

        if verification.strip().upper() == "PASS":

            verified = True
            print("\nAnswer verified successfully!")
            break

        if attempt == 1:

            print("\nMaximum revision attempts reached.")
            break

        print("\nAGENT 1 - REVISING ANSWER")

        final_answer = revise_answer(
            question,
            retrieved_data,
            final_answer,
            verification
        )

        print("\nREVISED ANSWER:")
        print(final_answer)

    print("\nFINAL ANSWER:")
    print(final_answer)

    if verified:
        print("\nVERIFICATION STATUS: PASS")
    else:
        print("\nVERIFICATION STATUS: NOT VERIFIED")


# Test Questions
test_questions = [
    "How many earned leaves are provided to non-teaching employees?",
    "What are the rules for casual leave?",
    "What is the laptop reimbursement amount provided to employees?"
]


# Run all three tests
for question in test_questions:

    run_hr_assistant(question)


print("\nALL THREE TESTS COMPLETED!")
