from rag import add_document_to_rag, retrieve_from_rag

thread_id = "rag_test_001"

file_path = "uploads/sample.pdf"

# Upload document
result = add_document_to_rag(
    file_path=file_path,
    thread_id=thread_id
)

print("UPLOAD RESULT:")
print(result)

# Retrieve document
response = retrieve_from_rag(
    query="What are the main topics discussed in this document?",
    thread_id=thread_id,
    k=4
)

print("\nRETRIEVAL RESULT:")
print(response)